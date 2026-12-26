
import json
import numpy as np

# Load exported model
with open("export/airquality_mlp.json", "r") as f:
    model = json.load(f)

print("\n========== MODEL STRUCTURE ==========")
print("Architecture:", model["architecture"])

for i, (weights, biases) in enumerate(
    zip(model["weights"], model["biases"])
):
    W = np.array(weights)
    b = np.array(biases)

    print(f"\nLayer {i + 1}:")
    print("Weights shape:", W.shape)
    print("Biases shape:", b.shape)

print("\n========== DATASET STRUCTURE ==========")

for filename in [
    "processed/train.npz",
    "processed/val.npz",
    "processed/test.npz"
]:
    data = np.load(filename)

    print(f"\n{filename}")

    for key in data.files:
        print(f"{key}: {data[key].shape}, dtype={data[key].dtype}")
