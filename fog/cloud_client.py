
import sqlite3
import time
import requests
import json
from datetime import datetime, timezone


CLOUD_EVENTS_URL = "http://127.0.0.1:8000/api/v1/events"

DB_PATH = "airquality.db"
CLOUD_API_URL = "http://127.0.0.1:8000/api/v1/measurements"

REQUEST_TIMEOUT = 5
RETRY_INTERVAL = 10

CLOUD_FOG_PREDICTIONS_URL = (
    "http://127.0.0.1:8000/api/v1/fog-predictions"
)


def queue_measurement(measurement_id):
    """Add a processed measurement to the cloud sync queue."""

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT OR IGNORE INTO cloud_sync (
                measurement_id,
                sync_status,
                attempts
            )
            VALUES (?, 'PENDING', 0)
        """, (measurement_id,))

    print(f"[CLOUD SYNC] Measurement {measurement_id} queued")


def sync_pending():
    """Send all pending or failed measurements to Cloud."""

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT
                m.id AS measurement_id,
                m.sample_id,
                m.classroom_id,
                m.timestamp_ms,
                m.received_at,
                p.temperature,
                p.humidity,
                p.light,
                p.potentiometer,
                p.quality_status,
                p.issues,
                p.processed_at,
                s.attempts
            FROM cloud_sync s
            JOIN measurements m
                ON m.id = s.measurement_id
            JOIN processed_measurements p
                ON p.measurement_id = m.id
            WHERE s.sync_status IN ('PENDING', 'FAILED')
            ORDER BY s.id
        """).fetchall()

    for row in rows:
        measurement = {
            "source_measurement_id": row["measurement_id"],
            "sample_id": row["sample_id"],
            "classroom_id": row["classroom_id"],
            "temperature": row["temperature"],
            "humidity": row["humidity"],
            "light": row["light"],
            "potentiometer": row["potentiometer"],
            "quality_status": row["quality_status"],
            "issues": __import__("json").loads(row["issues"] or "[]"),
            "timestamp_ms": row["timestamp_ms"],
            "received_at": row["received_at"],
            "processed_at": row["processed_at"]
        }

        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("""
                UPDATE cloud_sync
                SET attempts = attempts + 1,
                    last_attempt = CURRENT_TIMESTAMP
                WHERE measurement_id = ?
            """, (row["measurement_id"],))

        try:
            response = requests.post(
                CLOUD_API_URL,
                json=measurement,
                timeout=REQUEST_TIMEOUT
            )
            response.raise_for_status()

            result = response.json()

            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("""
                    UPDATE cloud_sync
                    SET sync_status = 'SENT',
                        cloud_measurement_id = ?
                    WHERE measurement_id = ?
                """, (
                    result.get("cloud_measurement_id"),
                    row["measurement_id"]
                ))

            print(
                f"[CLOUD SYNC] Measurement "
                f"{row['measurement_id']} sent successfully"
            )

        except (requests.RequestException, ValueError) as error:
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("""
                    UPDATE cloud_sync
                    SET sync_status = 'FAILED'
                    WHERE measurement_id = ?
                """, (row["measurement_id"],))

            print(
                f"[CLOUD SYNC] Measurement "
                f"{row['measurement_id']} failed: {error}"
            )


def sync_worker():
    print("[CLOUD SYNC] Background worker started")

    while True:
        try:
            sync_pending()
            sync_pending_events()
            sync_pending_fog_predictions()

        except Exception as error:
            print("[CLOUD SYNC] Worker error:", error)

        time.sleep(RETRY_INTERVAL)


def queue_unsynced_measurements():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT OR IGNORE INTO cloud_sync (
                measurement_id,
                sync_status,
                attempts
            )
            SELECT p.measurement_id, 'PENDING', 0
            FROM processed_measurements p
        """)

    print("[CLOUD SYNC] Unsynced measurements recovered")


def queue_event(event_type, event_id):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT OR IGNORE INTO cloud_event_sync (
                event_type, source_event_id, sync_status
            )
            VALUES (?, ?, 'PENDING')
        """, (event_type, event_id))

    print(f"[CLOUD SYNC] {event_type} {event_id} queued")


def sync_pending_events():
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row

        pending = conn.execute("""
            SELECT *
            FROM cloud_event_sync
            WHERE sync_status IN ('PENDING', 'FAILED')
            ORDER BY id
        """).fetchall()

    for event in pending:
        event_type = event["event_type"]
        event_id = event["source_event_id"]

        table = (
            "classifications"
            if event_type == "classification"
            else "alerts"
        )

        with sqlite3.connect(DB_PATH) as conn:
            conn.row_factory = sqlite3.Row

            row = conn.execute(
                f"SELECT * FROM {table} WHERE id = ?",
                (event_id,)
            ).fetchone()

            if row is None:
                continue

            resolved_measurement_id = row["measurement_id"]
            if resolved_measurement_id is None and row["sample_id"] is not None:
                match = conn.execute("""
                    SELECT id FROM measurements
                    WHERE classroom_id = ? AND sample_id = ?
                    ORDER BY id DESC
                    LIMIT 1
                """, (row["classroom_id"], row["sample_id"])).fetchone()
                if match is not None:
                    resolved_measurement_id = match["id"]
                    conn.execute(
                        f"UPDATE {table} SET measurement_id = ? WHERE id = ?",
                        (resolved_measurement_id, event_id)
                    )

            payload = {
                "event_type": event_type,
                "source_event_id": event_id,
                "source_measurement_id": resolved_measurement_id,
                "sample_id": row["sample_id"],
                "classroom_id": row["classroom_id"],
                "classification": row["classification"],
                "alert": bool(row["alert"]),
                "timestamp_ms": row["timestamp_ms"],
                "inference_time_ms": row["inference_time_ms"],
                "received_at": row["received_at"]
            }

            conn.execute("""
                UPDATE cloud_event_sync
                SET attempts = attempts + 1,
                    last_attempt = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (event["id"],))

        try:
            response = requests.post(
                CLOUD_EVENTS_URL,
                json=payload,
                timeout=REQUEST_TIMEOUT
            )
            response.raise_for_status()

            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("""
                    UPDATE cloud_event_sync
                    SET sync_status = 'SENT'
                    WHERE id = ?
                """, (event["id"],))

            print(
                f"[CLOUD SYNC] {event_type} {event_id} sent successfully"
            )

        except requests.RequestException as error:
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("""
                    UPDATE cloud_event_sync
                    SET sync_status = 'FAILED'
                    WHERE id = ?
                """, (event["id"],))

            print(
                f"[CLOUD SYNC] {event_type} {event_id} failed: {error}"
            )


def queue_unsynced_events():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT OR IGNORE INTO cloud_event_sync (
                event_type, source_event_id, sync_status
            )
            SELECT 'classification', id, 'PENDING'
            FROM classifications
        """)

        conn.execute("""
            INSERT OR IGNORE INTO cloud_event_sync (
                event_type, source_event_id, sync_status
            )
            SELECT 'alert', id, 'PENDING'
            FROM alerts
        """)


def sync_pending_fog_predictions():
    """Send pending Fog ML predictions to Cloud."""

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT
                q.id AS queue_id,
                q.measurement_id,
                q.attempts,
                COALESCE(p.sample_id, m.sample_id) AS sample_id,
                p.classroom_id,
                p.classification,
                p.co2_simulated,
                p.model_name,
                p.inference_time_ms,
                p.created_at
            FROM cloud_prediction_sync q
            JOIN fog_predictions p
                ON p.measurement_id = q.measurement_id
            LEFT JOIN measurements m
                ON m.id = p.measurement_id
            WHERE q.sync_status IN ('PENDING', 'FAILED')
            ORDER BY q.id
        """).fetchall()

    for row in rows:

        payload = {
            "source_measurement_id": row["measurement_id"],
            "sample_id": row["sample_id"],
            "classroom_id": row["classroom_id"],
            "classification": row["classification"],
            "co2_simulated": row["co2_simulated"],
            "model_name": row["model_name"],
            "inference_time_ms": row["inference_time_ms"],
            "fog_predicted_at": row["created_at"]
        }

        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("""
                UPDATE cloud_prediction_sync
                SET attempts = attempts + 1,
                    last_attempt = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (row["queue_id"],))

        try:
            response = requests.post(
                CLOUD_FOG_PREDICTIONS_URL,
                json=payload,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()
            result = response.json()

            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("""
                    UPDATE cloud_prediction_sync
                    SET sync_status = 'SENT',
                        cloud_prediction_id = ?
                    WHERE id = ?
                """, (
                    result.get("cloud_fog_prediction_id"),
                    row["queue_id"]
                ))

            print(
                f"[CLOUD SYNC] Fog prediction "
                f"#{row['measurement_id']} sent successfully"
            )

        except (requests.RequestException, ValueError) as error:

            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("""
                    UPDATE cloud_prediction_sync
                    SET sync_status = 'FAILED'
                    WHERE id = ?
                """, (row["queue_id"],))

            print(
                f"[CLOUD SYNC] Fog prediction "
                f"#{row['measurement_id']} failed: {error}"
            )


def queue_unsynced_fog_predictions():
    """Recover Fog predictions that are not yet queued."""

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT OR IGNORE INTO cloud_prediction_sync (
                measurement_id,
                sync_status,
                attempts
            )
            SELECT measurement_id, 'PENDING', 0
            FROM fog_predictions
        """)

    print("[CLOUD SYNC] Unsynced Fog predictions recovered")
