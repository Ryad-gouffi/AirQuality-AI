
import json
import numpy as np
from pathlib import Path

with open("export/airquality_mlp_int8.json") as f:
    model = json.load(f)

data = np.load("processed/test.npz")
X = data["X"].astype(np.float32)

weights = [
    np.array(w, dtype=np.int8)
    for w in model["weights_int8"]
]
biases = [
    np.array(b, dtype=np.int32)
    for b in model["biases_int32"]
]
weight_scales = [
    np.array(s, dtype=np.float32)
    for s in model["weight_scales"]
]

input_scale = model["input_scale"]
activation_scales = model["activation_scales"]


def quantize(x, scale):
    return np.clip(
        np.round(x / scale), -127, 127
    ).astype(np.int8)


def predict_int8(x):
    xq = quantize(x, input_scale)

    layer_input_scales = [
        input_scale
    ] + activation_scales

    for i in range(3):
        acc = (
            xq.astype(np.int32)
            @ weights[i].astype(np.int32)
        )
        acc += biases[i]

        output = (
            acc.astype(np.float32)
            * layer_input_scales[i]
            * weight_scales[i][None, :]
        )

        if i < 2:
            output = np.tanh(output)
            xq = quantize(output, activation_scales[i])

    return int(np.argmax(output))


count = 20
samples = X[:count]

predictions = [
    predict_int8(x) for x in samples
]

output = Path("export/c_model/aq_test_vectors.h")

with open(output, "w") as f:
    f.write("#ifndef AQ_TEST_VECTORS_H\n")
    f.write("#define AQ_TEST_VECTORS_H\n\n")
    f.write("#define AQ_TEST_COUNT 20\n\n")

    f.write("static const float aq_test_inputs[20][4] = {\n")

    for x in samples:
        values = ", ".join(f"{v:.9g}f" for v in x)
        f.write(f"    {{{values}}},\n")

    f.write("};\n\n")

    f.write("static const int aq_expected[20] = {\n")
    f.write("    " + ", ".join(map(str, predictions)))
    f.write("\n};\n\n")

    f.write("#endif\n")

print("========== TEST VECTOR EXPORT ==========")
print("Samples:", count)
print("Expected predictions:", predictions)
print("Output:", output)
