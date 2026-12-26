
import sqlite3

conn = sqlite3.connect("airquality.db")
conn.row_factory = sqlite3.Row

rows = conn.execute("""
    SELECT
        measurement_id,
        sync_status,
        attempts,
        cloud_measurement_id,
        last_attempt
    FROM cloud_sync
    ORDER BY id DESC
    LIMIT 10
""").fetchall()

print("\n========== CLOUD SYNC REPORT ==========")

for row in rows:
    print(dict(row))

conn.close()
