
import numpy as np
import joblib
import json

from pathlib import Path
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "export"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load tuned model
model = joblib.load(MODEL_DIR / "tuned_mlp.pkl")
metadata = joblib.load(DATA_DIR / "metadata.pkl")
scaler = joblib.load(DATA_DIR / "scaler.pkl")

# Load validation data
val = np.load(DATA_DIR / "val.npz")
X_val = val["X"]
y_val = val["y"]

# Extract weights and biases
weights = [
    layer.astype(np.float32).tolist()
    for layer in model.coefs_
]

biases = [
    layer.astype(np.float32).tolist()
    for layer in model.intercepts_
]

# Export model configuration
model_data = {
    "model_name": "AirQuality_MLP",
    "architecture": (
        [int(model.n_features_in_)]
        + list(model.hidden_layer_sizes)
        + [int(model.n_outputs_)]
    ),

    "activation": model.activation,
    "output_activation": model.out_activation_,
    "classes": metadata["classes"],
    "features": metadata["features"],
    "weights": weights,
    "biases": biases,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist()
}

output_path = OUTPUT_DIR / "airquality_mlp.json"

with open(output_path, "w") as file:
    json.dump(model_data, file, indent=2)

# Verify exported weights with NumPy


def predict_numpy(X):

    X = np.asarray(X, dtype=np.float32)

    # Use the actual activation selected during training
    activation = model.activation

    for i in range(len(weights)):
        W = np.asarray(weights[i], dtype=np.float32)
        b = np.asarray(biases[i], dtype=np.float32)

        X = X @ W + b

        # Hidden layer activation
        if i < len(weights) - 1:

            if activation == "relu":
                X = np.maximum(X, 0)

            elif activation == "tanh":
                X = np.tanh(X)

            elif activation == "logistic":
                X = 1.0 / (1.0 + np.exp(-X))

            elif activation == "identity":
                pass

            else:
                raise ValueError(
                    f"Unsupported activation: {activation}"
                )

    # Apply the actual output activation
    if model.out_activation_ == "softmax":
        X = X - np.max(X, axis=1, keepdims=True)
        exp_values = np.exp(X)
        X = exp_values / np.sum(
            exp_values, axis=1, keepdims=True
        )

    elif model.out_activation_ == "logistic":
        X = 1.0 / (1.0 + np.exp(-X))

    else:
        raise ValueError(
            f"Unsupported output activation: {model.out_activation_}"
        )

    return np.argmax(X, axis=1)


# Compare exported model with sklearn
sklearn_predictions = model.predict(X_val)
numpy_predictions = predict_numpy(X_val)

agreement = np.mean(
    sklearn_predictions == numpy_predictions
)
print("Hidden activation:", model.activation)
print("Output activation:", model.out_activation_)
print("Hidden layers:", model.hidden_layer_sizes)
print("\n========== MODEL EXPORT ==========")
print("Architecture:", model_data["architecture"])
print("Classes:", model_data["classes"])
print("Weights exported:", len(weights))
print("Biases exported:", len(biases))

print("\n========== NUMPY VERIFICATION ==========")
print("Scikit-learn accuracy:",
      accuracy_score(y_val, sklearn_predictions))

print("NumPy accuracy:",
      accuracy_score(y_val, numpy_predictions))

print(f"Prediction agreement: {agreement * 100:.2f}%")

if agreement != 1.0:
    raise RuntimeError(
        "Exported model predictions do not match Scikit-learn!"
    )

print("\nMLP export and verification successful!")
print("Output:", output_path)
