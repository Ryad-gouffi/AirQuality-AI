
import json
from pathlib import Path
import numpy as np

INPUT_PATH = Path("export/airquality_mlp_int8.json")
OUTPUT_DIR = Path("export/c_model")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(INPUT_PATH, "r") as f:
    model = json.load(f)


def format_array(name, values, c_type):
    values = np.asarray(values).flatten()

    if c_type == "int8_t":
        content = ", ".join(str(int(x)) for x in values)
    elif c_type == "int32_t":
        content = ", ".join(str(int(x)) for x in values)
    else:
        content = ", ".join(f"{float(x):.10g}f" for x in values)

    return f"const {c_type} {name}[{len(values)}] = {{{content}}};\n"


# ==================================================
# HEADER
# ==================================================

header = """#ifndef AIRQUALITY_MODEL_H
#define AIRQUALITY_MODEL_H

#include <stdint.h>

#define AQ_INPUT_SIZE 4
#define AQ_HIDDEN1_SIZE 32
#define AQ_HIDDEN2_SIZE 16
#define AQ_OUTPUT_SIZE 3

"""

source = '#include "airquality_model.h"\n\n'

# ==================================================
# WEIGHTS, BIASES AND SCALES
# ==================================================

for i in range(3):

    W = np.array(model["weights_int8"][i], dtype=np.int8)
    B = np.array(model["biases_int32"][i], dtype=np.int32)
    S = np.array(model["weight_scales"][i], dtype=np.float32)

    weight_size = W.size
    bias_size = B.size

    header += f"extern const int8_t aq_weights_{i}[{weight_size}];\n"
    header += f"extern const int32_t aq_biases_{i}[{bias_size}];\n"
    header += f"extern const float aq_weight_scales_{i}[{bias_size}];\n"

    source += format_array(f"aq_weights_{i}", W, "int8_t")
    source += format_array(f"aq_biases_{i}", B, "int32_t")
    source += format_array(f"aq_weight_scales_{i}", S, "float")
    source += "\n"

# ==================================================
# PREPROCESSING PARAMETERS
# ==================================================

header += """
extern const float aq_scaler_mean[4];
extern const float aq_scaler_scale[4];

extern const float aq_input_scale[1];
extern const float aq_activation_scales[2];

#endif
"""

source += format_array(
    "aq_scaler_mean",
    model["scaler_mean"],
    "float"
)

source += format_array(
    "aq_scaler_scale",
    model["scaler_scale"],
    "float"
)

source += format_array(
    "aq_activation_scales",
    model["activation_scales"],
    "float"
)

source += format_array(
    "aq_input_scale",
    [model["input_scale"]],
    "float"
)

# ==================================================
# SAVE FILES
# ==================================================

with open(OUTPUT_DIR / "airquality_model.h", "w") as f:
    f.write(header)

with open(OUTPUT_DIR / "airquality_model.c", "w") as f:
    f.write(source)

print("\n========== C MODEL EXPORT ==========")
print("Architecture:", model["architecture"])
print("Activation:", model["activation"])
print("Output activation:", model["output_activation"])

print("\nGenerated files:")
print(OUTPUT_DIR / "airquality_model.h")
print(OUTPUT_DIR / "airquality_model.c")

print("\nC model export successful!")
