
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# Dataset paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "data.csv"

# Expected columns
FEATURES = ["Temperature", "Humidity", "Light", "CO2"]
TARGET = "label"

# Load dataset
df = pd.read_csv(DATASET_PATH)

print("========== DATASET INFORMATION ==========")
print(f"Total rows: {len(df)}")
print(f"Columns: {list(df.columns)}")

# Validate columns
expected_columns = FEATURES + [TARGET]

if list(df.columns) != expected_columns:
    raise ValueError(
        f"Expected columns: {expected_columns}\n"
        f"Found columns: {list(df.columns)}"
    )

# Check missing values
if df.isnull().any().any():
    raise ValueError("Dataset contains missing values!")

# Validate labels
allowed_labels = {"BON", "MOYEN", "MAUVAIS"}

if not set(df[TARGET].unique()).issubset(allowed_labels):
    raise ValueError("Dataset contains unknown labels!")

# Display original class distribution
print("\nOriginal class distribution:")
print(df[TARGET].value_counts())

# Split 70% training, 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df[TARGET]
)

# Split temporary data into 15% validation, 15% test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df[TARGET]
)

# Save datasets
train_df.to_csv(BASE_DIR / "train.csv", index=False)
val_df.to_csv(BASE_DIR / "val.csv", index=False)
test_df.to_csv(BASE_DIR / "test.csv", index=False)

# Display results
print("\n========== SPLIT RESULTS ==========")

for name, dataset in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:
    print(f"\n{name}")
    print(f"Rows: {len(dataset)}")
    print(dataset[TARGET].value_counts())
    print("Class percentages:")
    print((dataset[TARGET].value_counts(normalize=True) * 100).round(2))

print("\nDataset splitting completed successfully!")
