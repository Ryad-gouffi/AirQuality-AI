
import sqlite3

DB_PATH = "cloud.db"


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
            CREATE TABLE IF NOT EXISTS measurements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_measurement_id INTEGER UNIQUE NOT NULL,
                classroom_id TEXT NOT NULL,
                temperature REAL,
                humidity REAL,
                light REAL,
                potentiometer REAL,
                quality_status TEXT NOT NULL,
                issues TEXT,
                timestamp_ms INTEGER,
                received_at TEXT,
                processed_at TEXT,
                cloud_received_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS cloud_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                measurement_id INTEGER NOT NULL UNIQUE,
                source_measurement_id INTEGER NOT NULL,
                classroom_id TEXT NOT NULL,
                classification TEXT NOT NULL,
                co2_simulated REAL,
                model_name TEXT NOT NULL,
                inference_time_ms REAL NOT NULL,
                cloud_predicted_at TEXT NOT NULL,
                FOREIGN KEY (measurement_id)
                    REFERENCES measurements(id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS fog_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_measurement_id INTEGER NOT NULL UNIQUE,
                classroom_id TEXT NOT NULL,
                classification TEXT NOT NULL,
                co2_simulated REAL,
                model_name TEXT NOT NULL,
                inference_time_ms REAL NOT NULL,
                fog_predicted_at TEXT NOT NULL,
                cloud_received_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS classifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_event_id INTEGER NOT NULL,
                classroom_id TEXT NOT NULL,
                classification TEXT,
                alert INTEGER,
                received_at TEXT,
                cloud_received_at TEXT NOT NULL,
                UNIQUE(source_event_id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_event_id INTEGER NOT NULL,
                classroom_id TEXT NOT NULL,
                classification TEXT,
                alert INTEGER,
                received_at TEXT,
                cloud_received_at TEXT NOT NULL,
                UNIQUE(source_event_id)
            )
        """)

        # Backward-compatible migrations for existing cloud.db
        _ensure_column(conn, "measurements", "sample_id", "TEXT")
        _ensure_column(conn, "cloud_predictions", "sample_id", "TEXT")
        _ensure_column(conn, "fog_predictions", "sample_id", "TEXT")
        _ensure_column(conn, "classifications", "sample_id", "TEXT")
        _ensure_column(conn, "classifications", "source_measurement_id", "INTEGER")
        _ensure_column(conn, "classifications", "timestamp_ms", "INTEGER")
        _ensure_column(conn, "classifications", "inference_time_ms", "REAL")
        _ensure_column(conn, "alerts", "sample_id", "TEXT")
        _ensure_column(conn, "alerts", "source_measurement_id", "INTEGER")
        _ensure_column(conn, "alerts", "timestamp_ms", "INTEGER")
        _ensure_column(conn, "alerts", "inference_time_ms", "REAL")

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_cloud_measurements_sample
            ON measurements(classroom_id, sample_id)
            WHERE sample_id IS NOT NULL
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_cloud_classifications_meas
            ON classifications(source_measurement_id)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_cloud_classifications_sample
            ON classifications(classroom_id, sample_id)
            WHERE sample_id IS NOT NULL
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_cloud_alerts_meas
            ON alerts(source_measurement_id)
        """)

    print("[CLOUD DATABASE] Initialized successfully")
