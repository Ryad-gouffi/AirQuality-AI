
import json
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score

# ==================================================
# 1. LOAD FLOAT32 MODEL
# ==================================================

MODEL_PATH = Path("export/airquality_mlp.json")
OUTPUT_PATH = Path("export/airquality_mlp_int8.json")

with open(MODEL_PATH, "r") as f:
    model = json.load(f)

weights = [
    np.asarray(w, dtype=np.float32)
    for w in model["weights"]
]

biases = [
    np.asarray(b, dtype=np.float32)
    for b in model["biases"]
]

activation = model["activation"]

print("\n========== INT8 QUANTIZATION ==========")
print("Architecture:", model["architecture"])
print("Activation:", activation)

# ==================================================
# 2. LOAD DATASETS
# ==================================================

train = np.load("processed/train.npz")
val = np.load("processed/val.npz")
test = np.load("processed/test.npz")

X_train = train["X"].astype(np.float32)
X_val = val["X"].astype(np.float32)
X_test = test["X"].astype(np.float32)

y_train = train["y"]
y_val = val["y"]
y_test = test["y"]

# ==================================================
# 3. FLOAT32 INFERENCE
# ==================================================


def float_forward(X):
    X = np.asarray(X, dtype=np.float32)

    for i in range(len(weights)):
        X = X @ weights[i] + biases[i]

        if i < len(weights) - 1:
            if activation == "tanh":
                X = np.tanh(X)
            elif activation == "relu":
                X = np.maximum(X, 0)
            else:
                raise ValueError(
                    f"Unsupported activation: {activation}"
                )

    return X


def float_predict(X):
    return np.argmax(float_forward(X), axis=1)


# ==================================================
# 4. CALIBRATION USING TRAIN ONLY
# ==================================================

print("\n========== ACTIVATION CALIBRATION ==========")

# Input activation range
input_max = float(np.max(np.abs(X_train)))
input_scale = max(input_max / 127.0, 1e-12)

# Collect hidden-layer activation ranges
activation_scales = []
X = X_train.copy()

for i in range(len(weights) - 1):
    X = X @ weights[i] + biases[i]

    if activation == "tanh":
        X = np.tanh(X)
    elif activation == "relu":
        X = np.maximum(X, 0)

    max_value = float(np.max(np.abs(X)))
    scale = max(max_value / 127.0, 1e-12)

    activation_scales.append(scale)

    print(
        f"Hidden layer {i + 1}: "
        f"max_abs={max_value:.6f}, "
        f"INT8 scale={scale:.8f}"
    )

print(f"Input scale: {input_scale:.8f}")

# ==================================================
# 5. QUANTIZE WEIGHTS AND BIASES
# ==================================================

quantized_weights = []
quantized_biases = []
weight_scales = []

layer_input_scales = [
    input_scale
] + activation_scales

for i, (W, b) in enumerate(zip(weights, biases)):

    # Per-output-channel symmetric weight quantization
    max_per_channel = np.max(np.abs(W), axis=0)

    scales = np.maximum(
        max_per_channel / 127.0,
        1e-12
    )

    W_q = np.clip(
        np.round(W / scales[np.newaxis, :]),
        -127,
        127
    ).astype(np.int8)

    # INT32 bias quantization
    bias_scale = layer_input_scales[i] * scales

    b_q = np.round(
        b / bias_scale
    ).astype(np.int32)

    quantized_weights.append(W_q)
    quantized_biases.append(b_q)
    weight_scales.append(scales)

    print(f"\nLayer {i + 1}")
    print("Weights:", W.shape)
    print("Quantized weights:", W_q.shape)
    print("Biases:", b.shape)
    print("Weight scale range:",
          float(scales.min()),
          float(scales.max()))

# ==================================================
# 6. QUANTIZED INFERENCE SIMULATION
# ==================================================


def quantize_activation(X, scale):
    return np.clip(
        np.round(X / scale),
        -127,
        127
    ).astype(np.int8)


def int8_forward(X):
    X_q = quantize_activation(X, input_scale)

    for i in range(len(quantized_weights)):

        W_q = quantized_weights[i]
        b_q = quantized_biases[i]
        w_scale = weight_scales[i]

        # Integer accumulation
        accumulator = (
            X_q.astype(np.int32) @ W_q.astype(np.int32)
        )

        accumulator = accumulator + b_q

        # Dequantize accumulator
        output = (
            accumulator.astype(np.float32)
            * layer_input_scales[i]
            * w_scale[np.newaxis, :]
        )

        # Hidden activation
        if i < len(quantized_weights) - 1:

            if activation == "tanh":
                output = np.tanh(output)
            elif activation == "relu":
                output = np.maximum(output, 0)

            # Requantize hidden activation to INT8
            X_q = quantize_activation(
                output,
                activation_scales[i]
            )

    # Final output: logits
    return output


def int8_predict(X):
    return np.argmax(int8_forward(X), axis=1)


# ==================================================
# 7. EVALUATION
# ==================================================

print("\n========== QUANTIZATION EVALUATION ==========")

datasets = [
    ("TRAIN", X_train, y_train),
    ("VALIDATION", X_val, y_val),
    ("TEST", X_test, y_test),
]

for name, X, y in datasets:

    pred_float = float_predict(X)
    pred_int8 = int8_predict(X)

    float_acc = accuracy_score(y, pred_float)
    int8_acc = accuracy_score(y, pred_int8)

    agreement = np.mean(
        pred_float == pred_int8
    )

    float_f1 = f1_score(
        y, pred_float, average="macro"
    )

    int8_f1 = f1_score(
        y, pred_int8, average="macro"
    )

    print(f"\n{name}")
    print(f"Float32 Accuracy: {float_acc:.4f}")
    print(f"INT8 Accuracy:    {int8_acc:.4f}")
    print(f"Float32 F1:       {float_f1:.4f}")
    print(f"INT8 F1:          {int8_f1:.4f}")
    print(f"Prediction agreement: {agreement * 100:.2f}%")

# ==================================================
# 8. SAVE INT8 MODEL
# ==================================================

int8_model = {
    "model_name": model["model_name"] + "_INT8",
    "architecture": model["architecture"],
    "activation": model["activation"],
    "output_activation": model["output_activation"],
    "classes": model["classes"],
    "features": model["features"],

    "weights_int8": [
        w.tolist() for w in quantized_weights
    ],

    "biases_int32": [
        b.tolist() for b in quantized_biases
    ],

    "weight_scales": [
        s.tolist() for s in weight_scales
    ],

    "input_scale": input_scale,
    "activation_scales": activation_scales,

    "scaler_mean": model["scaler_mean"],
    "scaler_scale": model["scaler_scale"],

    "quantization": {
        "method": "Symmetric INT8 Per-Channel",
        "bias_dtype": "INT32",
        "calibration_dataset": "Train",
        "activation_quantization": "INT8",
    }
}

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(OUTPUT_PATH, "w") as f:
    json.dump(int8_model, f, indent=2)

# ==================================================
# 9. MODEL SIZE COMPARISON
# ==================================================

float_parameters = (
    sum(w.size for w in weights)
    + sum(b.size for b in biases)
)

float_bytes = float_parameters * 4

int8_weight_bytes = sum(
    w.size for w in quantized_weights
)

int32_bias_bytes = sum(
    b.size * 4 for b in quantized_biases
)

scale_bytes = sum(
    s.size * 4 for s in weight_scales
)

scale_bytes += (
    len(activation_scales) + 1
) * 4

int8_bytes = (
    int8_weight_bytes
    + int32_bias_bytes
    + scale_bytes
)

print("\n========== MODEL SIZE ==========")
print(f"Float32 parameters: {float_bytes} bytes")
print(f"INT8 weights:       {int8_weight_bytes} bytes")
print(f"INT32 biases:       {int32_bias_bytes} bytes")
print(f"Quantization scales:{scale_bytes:>8} bytes")
print(f"INT8 total:         {int8_bytes} bytes")

print(
    "Storage reduction: "
    f"{(1 - int8_bytes / float_bytes) * 100:.2f}%"
)

print("\n========== EXPORT ==========")
print("INT8 model saved to:", OUTPUT_PATH)
print("Quantization completed successfully!")
