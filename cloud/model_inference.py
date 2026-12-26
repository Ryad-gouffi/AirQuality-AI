
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd


class CloudModelInference:

    MODEL_NAME = "RandomForestClassifier"

    LIMITS = {
        "temperature": (-40.0, 80.0),
        "humidity": (0.0, 100.0),
        "light": (0.0, 4095.0),
        "potentiometer": (0.0, 4095.0),
    }

    def __init__(self):
        base_dir = Path(__file__).resolve().parent
        model_dir = base_dir / "models"

        self.model = joblib.load(
            model_dir / "random_forest.pkl"
        )

        self.scaler = joblib.load(
            model_dir / "scaler.pkl"
        )

        self.encoder = joblib.load(
            model_dir / "label_encoder.pkl"
        )

        if self.model.n_features_in_ != 4:
            raise ValueError(
                "Random Forest must have exactly 4 input features"
            )

        expected_classes = ["BON", "MAUVAIS", "MOYEN"]
        actual_classes = list(self.encoder.classes_)

        if actual_classes != expected_classes:
            raise ValueError(
                f"Unexpected classes: {actual_classes}"
            )

        print("[CLOUD ML] Random Forest loaded successfully.")
        print("[CLOUD ML] Classes:", actual_classes)

    @staticmethod
    def simulate_co2(potentiometer):
        return 252.0 + (
            potentiometer / 4095.0
        ) * 2262.0

    def predict(self, measurement):

        values = {}

        for field, (minimum, maximum) in self.LIMITS.items():
            value = measurement.get(field)

            if value is None:
                raise ValueError(f"{field} is missing")

            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{field} is not numeric")

            if not np.isfinite(value):
                raise ValueError(f"{field} is not finite")

            if not minimum <= value <= maximum:
                raise ValueError(f"{field} outside valid range")

            values[field] = value

        co2 = self.simulate_co2(
            values["potentiometer"]
        )

        raw_features = pd.DataFrame([{
            "Temperature": values["temperature"],
            "Humidity": values["humidity"],
            "Light": values["light"],
            "CO2": co2
        }], columns=[
            "Temperature",
            "Humidity",
            "Light",
            "CO2"
        ])

        start = time.perf_counter()

        scaled_features = self.scaler.transform(
            raw_features
        )

        prediction = self.model.predict(
            scaled_features
        )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        classification = self.encoder.inverse_transform(
            prediction.astype(int)
        )[0]

        return {
            "classification": str(classification),
            "co2_simulated": round(co2, 2),
            "model_name": self.MODEL_NAME,
            "inference_time_ms": round(elapsed_ms, 6)
        }


if __name__ == "__main__":

    model = CloudModelInference()

    sample = {
        "temperature": 22.5,
        "humidity": 51.6,
        "light": 590,
        "potentiometer": 1000
    }

    result = model.predict(sample)

    print("\n========== CLOUD LIVE INFERENCE TEST ==========")

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\n[OK] Cloud inference engine is operational.")
