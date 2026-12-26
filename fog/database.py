
import sqlite3
import json
from datetime import datetime, timezone

DB_PATH = "airquality.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_column(conn, table_name, column_name, column_def):
    existing = {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    }
    if column_name not in existing:
        conn.execute(
            f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_def}"
        )


def init_db():
    with get_connection() as conn:
        conn.execute("PRAGMA journal_mode=WAL")

        conn.execute("""
            CREATE TABLE IF NOT EXISTS raw_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                payload TEXT NOT NULL,
                qos INTEGER,
                received_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS measurements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                classroom_id TEXT,
                temperature REAL,
                humidity REAL,
                light INTEGER,
                potentiometer INTEGER,
                timestamp_ms INTEGER,
                received_at TEXT NOT NULL,
                payload TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS fog_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                measurement_id INTEGER NOT NULL UNIQUE,
                classroom_id TEXT,
                classification TEXT NOT NULL,
                co2_simulated REAL,
                model_name TEXT NOT NULL,
                inference_time_ms REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (measurement_id)
                    REFERENCES measurements(id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS classifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                classroom_id TEXT,
                classification TEXT,
                alert INTEGER,
                received_at TEXT NOT NULL,
                payload TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                classroom_id TEXT,
                classification TEXT,
                alert INTEGER,
                received_at TEXT NOT NULL,
                payload TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS cloud_sync (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                measurement_id INTEGER UNIQUE NOT NULL,
                sync_status TEXT NOT NULL DEFAULT 'PENDING',
                attempts INTEGER DEFAULT 0,
                last_attempt TEXT,
                cloud_measurement_id INTEGER,
                FOREIGN KEY (measurement_id)
                    REFERENCES measurements(id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS cloud_event_sync (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                source_event_id INTEGER NOT NULL,
                sync_status TEXT NOT NULL DEFAULT 'PENDING',
                attempts INTEGER DEFAULT 0,
                last_attempt TEXT,
                UNIQUE(event_type, source_event_id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS cloud_prediction_sync (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                measurement_id INTEGER NOT NULL UNIQUE,
                sync_status TEXT NOT NULL DEFAULT 'PENDING',
                attempts INTEGER DEFAULT 0,
                last_attempt TEXT,
                cloud_prediction_id INTEGER,
                FOREIGN KEY (measurement_id)
                    REFERENCES fog_predictions(measurement_id)
            )
        """)

        # Backward-compatible schema migrations for existing databases
        _ensure_column(conn, "measurements", "sample_id", "TEXT")
        _ensure_column(conn, "fog_predictions", "sample_id", "TEXT")
        _ensure_column(conn, "classifications", "sample_id", "TEXT")
        _ensure_column(conn, "classifications", "measurement_id", "INTEGER")
        _ensure_column(conn, "classifications", "timestamp_ms", "INTEGER")
        _ensure_column(conn, "classifications", "inference_time_ms", "REAL")
        _ensure_column(conn, "alerts", "sample_id", "TEXT")
        _ensure_column(conn, "alerts", "measurement_id", "INTEGER")
        _ensure_column(conn, "alerts", "timestamp_ms", "INTEGER")
        _ensure_column(conn, "alerts", "inference_time_ms", "REAL")

        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_measurements_classroom_sample
            ON measurements(classroom_id, sample_id)
            WHERE sample_id IS NOT NULL
        """)
        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_classifications_classroom_sample
            ON classifications(classroom_id, sample_id)
            WHERE sample_id IS NOT NULL
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_classifications_measurement_id
            ON classifications(measurement_id)
        """)
        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_alerts_classroom_sample
            ON alerts(classroom_id, sample_id)
            WHERE sample_id IS NOT NULL
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_alerts_measurement_id
            ON alerts(measurement_id)
        """)
    print("[DATABASE] SQLite initialized successfully")


def insert_message(topic, payload, qos=0):
    measurement_id = None
    received_at = datetime.now(timezone.utc).isoformat()
    classroom_id = topic.split("/")[1] if len(topic.split("/")) > 1 else "unknown"

    with get_connection() as conn:
        event_id = None
        event_type = None
        conn.execute("""
            INSERT INTO raw_messages (topic, payload, qos, received_at)
            VALUES (?, ?, ?, ?)
        """, (topic, payload, qos, received_at))

        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            print("[DATABASE] Invalid JSON payload:", payload)
            return

        sample_id = data.get("sample_id")
        if sample_id is not None:
            sample_id = str(sample_id).strip() or None

        if topic.endswith("/measurements"):
            cursor = conn.execute("""
                INSERT OR IGNORE INTO measurements (
                    classroom_id, temperature, humidity,
                    light, potentiometer, timestamp_ms,
                    sample_id, received_at, payload
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                classroom_id,
                data.get("temperature"),
                data.get("humidity"),
                data.get("light"),
                data.get("potentiometer"),
                data.get("timestamp_ms"),
                sample_id,
                received_at,
                payload
            ))

            if cursor.rowcount == 1:
                measurement_id = cursor.lastrowid
                if sample_id is not None:
                    # Backfill if /class or /alert arrived before /measurements
                    conn.execute("""
                        UPDATE classifications
                        SET measurement_id = ?
                        WHERE classroom_id = ?
                          AND sample_id = ?
                          AND measurement_id IS NULL
                    """, (measurement_id, classroom_id, sample_id))
                    conn.execute("""
                        UPDATE alerts
                        SET measurement_id = ?
                        WHERE classroom_id = ?
                          AND sample_id = ?
                          AND measurement_id IS NULL
                    """, (measurement_id, classroom_id, sample_id))

        elif topic.endswith("/class"):
            linked_measurement_id = None
            if sample_id is not None:
                match = conn.execute("""
                    SELECT id FROM measurements
                    WHERE classroom_id = ? AND sample_id = ?
                    ORDER BY id DESC
                    LIMIT 1
                """, (classroom_id, sample_id)).fetchone()
                if match is not None:
                    linked_measurement_id = match["id"]

            cursor = conn.execute("""
                INSERT OR IGNORE INTO classifications (
                    classroom_id, classification, alert,
                    sample_id, measurement_id, timestamp_ms,
                    inference_time_ms, received_at, payload
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                classroom_id,
                data.get("classification"),
                int(bool(data.get("alert", False))),
                sample_id,
                linked_measurement_id,
                data.get("timestamp_ms"),
                data.get("inference_time_ms"),
                received_at,
                payload
            ))
            if cursor.rowcount == 1:
                event_id = cursor.lastrowid
                event_type = "classification"
        elif topic.endswith("/alert"):
            linked_measurement_id = None
            if sample_id is not None:
                match = conn.execute("""
                    SELECT id FROM measurements
                    WHERE classroom_id = ? AND sample_id = ?
                    ORDER BY id DESC
                    LIMIT 1
                """, (classroom_id, sample_id)).fetchone()
                if match is not None:
                    linked_measurement_id = match["id"]

            cursor = conn.execute("""
                INSERT OR IGNORE INTO alerts (
                    classroom_id, classification, alert,
                    sample_id, measurement_id, timestamp_ms,
                    inference_time_ms, received_at, payload
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                classroom_id,
                data.get("classification"),
                int(bool(data.get("alert", False))),
                sample_id,
                linked_measurement_id,
                data.get("timestamp_ms"),
                data.get("inference_time_ms"),
                received_at,
                payload
            ))
            if cursor.rowcount == 1:
                event_id = cursor.lastrowid
                event_type = "alert"

    print(f"[DATABASE] Saved message from {topic}")
    if event_id is not None:
        return {
            "event_type": event_type,
            "event_id": event_id
        }

    return measurement_id


def insert_fog_prediction(
    measurement_id,
    classroom_id,
    classification,
    co2_simulated,
    model_name,
    inference_time_ms,
    sample_id=None
):
    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:
        if sample_id is None:
            row = conn.execute(
                "SELECT sample_id FROM measurements WHERE id = ?",
                (measurement_id,)
            ).fetchone()
            if row is not None:
                sample_id = row["sample_id"]

        cursor = conn.execute("""
            INSERT OR IGNORE INTO fog_predictions (
                measurement_id,
                sample_id,
                classroom_id,
                classification,
                co2_simulated,
                model_name,
                inference_time_ms,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            measurement_id,
            sample_id,
            classroom_id,
            classification,
            co2_simulated,
            model_name,
            inference_time_ms,
            created_at
        ))

        if cursor.rowcount == 1:
            print(
                f"[FOG ML] Prediction saved for measurement "
                f"#{measurement_id}: {classification}"
            )
            return True

        print(
            f"[FOG ML] Prediction already exists for "
            f"measurement #{measurement_id}"
        )
        return False


def queue_fog_prediction(measurement_id):
    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT OR IGNORE INTO cloud_prediction_sync (
                measurement_id,
                sync_status,
                attempts
            )
            VALUES (?, 'PENDING', 0)
        """, (measurement_id,))

        if cursor.rowcount == 1:
            print(
                f"[CLOUD SYNC] Fog prediction "
                f"#{measurement_id} queued"
            )
            return True

        return False
