
import sqlite3

conn = sqlite3.connect("airquality.db")
cursor = conn.cursor()

tables = [
    "raw_messages",
    "measurements",
    "classifications",
    "alerts"
]

print("\n========== DATABASE REPORT ==========")

for table in tables:
    cursor.execute(f"SELECT COUNT(*) FROM {table}")
    count = cursor.fetchone()[0]
    print(f"{table}: {count} records")

print("\n========== LATEST MEASUREMENTS ==========")

cursor.execute("""
    SELECT temperature, humidity, light,
           potentiometer, timestamp_ms, received_at
    FROM measurements
    ORDER BY id DESC
    LIMIT 5
""")

for row in cursor.fetchall():
    print(row)

print("\n========== LATEST CLASSIFICATIONS ==========")

cursor.execute("""
    SELECT classification, alert, received_at
    FROM classifications
    ORDER BY id DESC
    LIMIT 5
""")

for row in cursor.fetchall():
    print(row)

conn.close()
