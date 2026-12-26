
import json
import numpy as np

with open("export/airquality_mlp_int8.json", "r") as f:
    model = json.load(f)

data = np.load("processed/train.npz")
X = data["X"]

print("\n========== FEATURE ORDER ==========")
for i, feature in enumerate(model["features"]):
    print(f"{i}: {feature}")

print("\n========== SCALER PARAMETERS ==========")
for i, feature in enumerate(model["features"]):
    print(f"\n{feature}")
    print("Mean:", model["scaler_mean"][i])
    print("Scale:", model["scaler_scale"][i])

print("\n========== PROCESSED INPUT RANGES ==========")
for i, feature in enumerate(model["features"]):
    print(f"\n{feature}")
    print("Min:", float(X[:, i].min()))
    print("Max:", float(X[:, i].max()))
