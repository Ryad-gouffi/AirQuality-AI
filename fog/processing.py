
import sqlite3
import json
from datetime import datetime, timezone

DB_PATH = "airquality.db"

RANGES = {
    "temperature": (-40, 80),
    "humidity": (0, 100),
    "light": (0, 4095),
    "potentiometer": (0, 4095),
}


def validate_value(name, value):
    if value is None:
        return None, f"{name}: missing"

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None, f"{name}: not numeric"

    minimum, maximum = RANGES[name]

    if not minimum <= value <= maximum:
        return None, f"{name}: outside sensor range"

    return value, None


def init_processing_table(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS processed_measurements (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            measurement_id INTEGER UNIQUE NOT NULL,
            temperature REAL,
            humidity REAL,
            light REAL,
            potentiometer REAL,
            quality_status TEXT NOT NULL,
            issues TEXT,
            processed_at TEXT NOT NULL,
            FOREIGN KEY (measurement_id)
                REFERENCES measurements(id)
        )
    """)


def process_measurement(measurement_id):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    init_processing_table(conn)

    row = conn.execute("""
        SELECT *
        FROM measurements
        WHERE id = ?
    """, (measurement_id,)).fetchone()

    if row is None:
        conn.close()
        print(f"[PROCESSING] Measurement {measurement_id} not found")
        return

    # Prevent duplicate processing
    existing = conn.execute("""
        SELECT id FROM processed_measurements
        WHERE measurement_id = ?
    """, (measurement_id,)).fetchone()

    if existing:
        conn.close()
        print(f"[PROCESSING] Measurement {measurement_id} already processed")
        return

    values = {}
    issues = []

    for field in RANGES:
        cleaned_value, error = validate_value(field, row[field])
        values[field] = cleaned_value

        if error:
            issues.append(error)

    status = "VALID" if not issues else "CHECK_REQUIRED"

    conn.execute("""
        INSERT INTO processed_measurements (
            measurement_id,
            temperature,
            humidity,
            light,
            potentiometer,
            quality_status,
            issues,
            processed_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        measurement_id,
        values["temperature"],
        values["humidity"],
        values["light"],
        values["potentiometer"],
        status,
        json.dumps(issues),
        datetime.now(timezone.utc).isoformat()
    ))

    conn.commit()
    conn.close()

    print(
        f"[PROCESSING] Measurement {measurement_id}: {status}"
    )


def process_measurements():
    """Process all measurements that have not been processed yet."""

    conn = sqlite3.connect(DB_PATH)
    init_processing_table(conn)

    rows = conn.execute("""
        SELECT m.id
        FROM measurements m
        LEFT JOIN processed_measurements p
            ON m.id = p.measurement_id
        WHERE p.measurement_id IS NULL
        ORDER BY m.id
    """).fetchall()

    pending_ids = [row[0] for row in rows]
    conn.close()

    for measurement_id in pending_ids:
        process_measurement(measurement_id)

    print(
        f"[PROCESSING] Processed {len(pending_ids)} pending measurements"
    )


def show_analytics():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    print("\n========== FOG ANALYTICS ==========")

    stats = conn.execute("""
        SELECT
            COUNT(*) AS total,
            AVG(temperature) AS avg_temperature,
            AVG(humidity) AS avg_humidity,
            AVG(light) AS avg_light,
            AVG(potentiometer) AS avg_potentiometer
        FROM processed_measurements
        WHERE quality_status = 'VALID'
    """).fetchone()

    print("Valid measurements:", stats["total"])

    if stats["total"]:
        print(f"Average temperature: {stats['avg_temperature']:.2f}")
        print(f"Average humidity: {stats['avg_humidity']:.2f}")
        print(f"Average light: {stats['avg_light']:.2f}")
        print(f"Average potentiometer: {stats['avg_potentiometer']:.2f}")

    quality = conn.execute("""
        SELECT quality_status, COUNT(*) AS count
        FROM processed_measurements
        GROUP BY quality_status
    """).fetchall()

    print("\nData quality report:")

    for item in quality:
        print(f"{item['quality_status']}: {item['count']}")

    conn.close()


def get_valid_measurement(measurement_id):
    """Return validated sensor values only for VALID measurements."""

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    row = conn.execute("""
        SELECT
            temperature,
            humidity,
            light,
            potentiometer,
            quality_status
        FROM processed_measurements
        WHERE measurement_id = ?
    """, (measurement_id,)).fetchone()

    conn.close()

    if row is None:
        print(f"[FOG ML] No processed data for measurement #{measurement_id}")
        return None

    if row["quality_status"] != "VALID":
        print(
            f"[FOG ML] Measurement #{measurement_id} skipped: "
            f"{row['quality_status']}"
        )
        return None

    return {
        "temperature": row["temperature"],
        "humidity": row["humidity"],
        "light": row["light"],
        "potentiometer": row["potentiometer"]
    }


if __name__ == "__main__":
    process_measurements()
    show_analytics()
