
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "processed"

OUTPUT_DIR.mkdir(exist_ok=True)

FEATURES = ["Temperature", "Humidity", "Light", "CO2"]
TARGET = "label"

# Load datasets
train_df = pd.read_csv(BASE_DIR / "train.csv")
val_df = pd.read_csv(BASE_DIR / "val.csv")
test_df = pd.read_csv(BASE_DIR / "test.csv")

datasets = {
    "train": train_df,
    "val": val_df,
    "test": test_df
}

# Validate input data
for name, df in datasets.items():
    if df[FEATURES].isnull().any().any():
        raise ValueError(f"{name} contains missing features")

    if not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError(f"{name} contains non-finite values")

# Encode labels
label_encoder = LabelEncoder()

label_encoder.fit(train_df[TARGET])

for name, df in datasets.items():
    unknown_labels = set(df[TARGET]) - set(label_encoder.classes_)

    if unknown_labels:
        raise ValueError(f"Unknown labels in {name}: {unknown_labels}")

    df[TARGET] = label_encoder.transform(df[TARGET])

# Fit scaler on TRAIN only
scaler = StandardScaler()

X_train = scaler.fit_transform(train_df[FEATURES])
X_val = scaler.transform(val_df[FEATURES])
X_test = scaler.transform(test_df[FEATURES])

# Convert to float32 for ML / TinyML
X_train = X_train.astype(np.float32)
X_val = X_val.astype(np.float32)
X_test = X_test.astype(np.float32)

y_train = train_df[TARGET].to_numpy(dtype=np.int32)
y_val = val_df[TARGET].to_numpy(dtype=np.int32)
y_test = test_df[TARGET].to_numpy(dtype=np.int32)

# Save processed datasets
for name, X, y in [
    ("train", X_train, y_train),
    ("val", X_val, y_val),
    ("test", X_test, y_test)
]:
    output_df = pd.DataFrame(X, columns=FEATURES)
    output_df[TARGET] = y

    output_df.to_csv(
        OUTPUT_DIR / f"{name}_processed.csv",
        index=False
    )

    np.savez(
        OUTPUT_DIR / f"{name}.npz",
        X=X,
        y=y
    )

# Save preprocessing objects
joblib.dump(scaler, OUTPUT_DIR / "scaler.pkl")
joblib.dump(label_encoder, OUTPUT_DIR / "label_encoder.pkl")

# Save metadata
metadata = {
    "features": FEATURES,
    "classes": label_encoder.classes_.tolist(),
    "class_mapping": {
        str(label): int(index)
        for index, label in enumerate(label_encoder.classes_)
    },
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist()
}

joblib.dump(metadata, OUTPUT_DIR / "metadata.pkl")

print("\n========== PREPROCESSING RESULTS ==========")

print("Class mapping:")
for index, label in enumerate(label_encoder.classes_):
    print(f"{label} = {index}")

print("\nFeature means (TRAIN):")
print(scaler.mean_)

print("\nFeature scales (TRAIN):")
print(scaler.scale_)

print("\nProcessed dataset shapes:")
print("X_train:", X_train.shape)
print("X_val:  ", X_val.shape)
print("X_test: ", X_test.shape)

print("\nTrain scaled means (approximately zero):")
print(X_train.mean(axis=0).round(4))

print("\nTrain scaled std (approximately one):")
print(X_train.std(axis=0).round(4))

print("\nPreprocessing completed successfully!")
