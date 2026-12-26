
from pathlib import Path
import time
import pandas as pd
import joblib
import numpy as np


class FogModelInference:
    MODEL_NAME = "DecisionTreeClassifier"

    # Sensor limits used by the Fog processing layer
    LIMITS = {
        "temperature": (-40.0, 80.0),
        "humidity": (0.0, 100.0),
        "light": (0.0, 4095.0),
        "potentiometer": (0.0, 4095.0),
    }

    def __init__(self):
        base_dir = Path(__file__).resolve().parent
        model_dir = base_dir / "models"

        self.model = joblib.load(model_dir / "decision_tree.pkl")
        self.scaler = joblib.load(model_dir / "scaler.pkl")
        self.encoder = joblib.load(model_dir / "label_encoder.pkl")

        if self.model.n_features_in_ != 4:
            raise ValueError("Decision Tree must accept exactly 4 features.")

        if self.scaler.n_features_in_ != 4:
            raise ValueError("Scaler must accept exactly 4 features.")

        if list(self.encoder.classes_) != ["BON", "MAUVAIS", "MOYEN"]:
            raise ValueError("Unexpected class order in LabelEncoder.")

        print("[FOG ML] Decision Tree loaded successfully.")
        print("[FOG ML] Classes:", self.encoder.classes_)

    @staticmethod
    def simulate_co2(potentiometer):
        return 252.0 + (potentiometer / 4095.0) * 2262.0

    def predict(self, measurement):
        """
        Input:
            temperature, humidity, light, potentiometer

        Returns:
            Independent Fog prediction and inference metadata.
        """

        values = {}

        for name, (minimum, maximum) in self.LIMITS.items():
            value = measurement.get(name)

            if value is None or isinstance(value, bool):
                raise ValueError(f"Missing or invalid sensor value: {name}")

            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"Non-numeric sensor value: {name}")

            if not np.isfinite(value):
                raise ValueError(f"Non-finite sensor value: {name}")

            if not minimum <= value <= maximum:
                raise ValueError(f"{name} outside valid range: {value}")

            values[name] = value

        co2 = self.simulate_co2(values["potentiometer"])

        # Keep the same feature order used during training:
        # Temperature, Humidity, Light, CO2
        raw_features = pd.DataFrame([{
            "Temperature": values["temperature"],
            "Humidity": values["humidity"],
            "Light": values["light"],
            "CO2": co2
        }])

        start = time.perf_counter()

        scaled_features = self.scaler.transform(raw_features)
        prediction = self.model.predict(scaled_features)

        elapsed_ms = (time.perf_counter() - start) * 1000

        classification = self.encoder.inverse_transform(
            prediction.astype(int)
        )[0]

        return {
            "classification": str(classification),
            "co2_simulated": round(float(co2), 2),
            "model_name": self.MODEL_NAME,
            "inference_time_ms": round(elapsed_ms, 6),
        }


# Standalone test
if __name__ == "__main__":
    fog_model = FogModelInference()

    test_measurement = {
        "temperature": 22.5,
        "humidity": 51.6,
        "light": 590,
        "potentiometer": 1000
    }

    result = fog_model.predict(test_measurement)

    print("\n========== FOG LIVE INFERENCE TEST ==========")
    for key, value in result.items():
        print(f"{key}: {value}")

    print("\n[OK] Fog inference engine is operational.")
