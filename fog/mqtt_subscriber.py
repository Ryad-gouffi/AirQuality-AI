
import paho.mqtt.client as mqtt

from database import (
    insert_message,
    insert_fog_prediction,
    queue_fog_prediction
)
from processing import process_measurement, get_valid_measurement
from cloud_client import queue_measurement, queue_event


MQTT_BROKER = "127.0.0.1"
MQTT_PORT = 1883
MQTT_TOPIC = "airquality/classroom_01/#"


def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print("[MQTT] Connected to Mosquitto")
        client.subscribe(MQTT_TOPIC, qos=1)
        print(f"[MQTT] Subscribed to {MQTT_TOPIC}")
    else:
        print(f"[MQTT] Connection failed: {reason_code}")


def on_message(client, userdata, message):
    try:
        payload = message.payload.decode("utf-8")

        print("\n[MQTT] Message received")
        print("Topic:", message.topic)
        print("Payload:", payload)

        result = insert_message(
            topic=message.topic,
            payload=payload,
            qos=message.qos
        )

        if message.topic.endswith("/measurements") and result:
            measurement_id = result

            # Validate and process measurement
            process_measurement(measurement_id)

            # Independent Fog ML inference
            valid_data = get_valid_measurement(measurement_id)

            if valid_data is not None:
                try:
                    fog_model = userdata["fog_model"]

                    prediction = fog_model.predict(valid_data)

                    saved = insert_fog_prediction(
                        measurement_id=measurement_id,
                        classroom_id=message.topic.split("/")[1],
                        classification=prediction["classification"],
                        co2_simulated=prediction["co2_simulated"],
                        model_name=prediction["model_name"],
                        inference_time_ms=prediction["inference_time_ms"]
                    )

                    if saved:
                        queue_fog_prediction(measurement_id)

                    print(
                        f"[FOG ML] Measurement #{measurement_id} "
                        f"-> {prediction['classification']} "
                        f"({prediction['inference_time_ms']} ms)"
                    )

                except Exception as error:
                    print("[FOG ML] Inference error:", error)

            # Preserve existing Cloud synchronization
            queue_measurement(measurement_id)

        elif isinstance(result, dict):
            queue_event(
                result["event_type"],
                result["event_id"]
            )

    except Exception as error:
        print("[MQTT] Message processing error:", error)


def start_subscriber(fog_model):
    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id="airquality_fog_01",
        protocol=mqtt.MQTTv311
    )

    client.user_data_set({
        "fog_model": fog_model
    })

    client.on_connect = on_connect
    client.on_message = on_message

    client.reconnect_delay_set(min_delay=1, max_delay=30)

    print("[MQTT] Starting Fog Subscriber...")

    client.connect(
        MQTT_BROKER,
        MQTT_PORT,
        keepalive=60
    )

    client.loop_forever()
