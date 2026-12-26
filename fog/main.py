
import threading

from database import init_db
from processing import process_measurements, show_analytics
from mqtt_subscriber import start_subscriber
from model_inference import FogModelInference

from cloud_client import (
    sync_worker,
    sync_pending,
    sync_pending_events,
    queue_unsynced_measurements,
    queue_unsynced_events,
    queue_unsynced_fog_predictions
)


def main():
    print("================================")
    print("   AirQuality - Fog Layer")
    print("================================")

    # 1. Initialize database
    init_db()

    # 2. Load Fog ML model once
    fog_model = FogModelInference()

    # 3. Process previously received measurements
    process_measurements()

    # 4. Recover pending Cloud synchronization
    queue_unsynced_measurements()
    queue_unsynced_events()
    queue_unsynced_fog_predictions()
    sync_pending_events()
    sync_pending()

    # 5. Start automatic Cloud synchronization
    worker = threading.Thread(
        target=sync_worker,
        daemon=True
    )
    worker.start()

    # 6. Display Fog analytics
    show_analytics()

    # 7. Start MQTT subscriber with Fog ML model
    start_subscriber(fog_model)


if __name__ == "__main__":
    main()
