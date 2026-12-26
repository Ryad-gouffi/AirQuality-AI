
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "train.csv"
DATA_PATH = BASE_DIR / "data.csv"

FEATURES = ["Temperature", "Humidity", "Light", "CO2"]
TARGET = "label"

LABEL_ORDER = ["BON", "MOYEN", "MAUVAIS"]

# Load datasets
df = pd.read_csv(DATA_PATH)
train_df = pd.read_csv(TRAIN_PATH)

# Convert features to numeric
for column in FEATURES:
    df[column] = pd.to_numeric(df[column], errors="raise")
    train_df[column] = pd.to_numeric(train_df[column], errors="raise")

print("\n========== DATA QUALITY ==========")

print(f"Total rows: {len(df)}")
print(f"Duplicate rows: {df.duplicated().sum()}")
print(f"Missing values:\n{df.isnull().sum()}")

print("\n========== STATISTICAL ANALYSIS ==========")
print(df[FEATURES].describe().round(2))

print("\n========== CLASS DISTRIBUTION ==========")
print(df[TARGET].value_counts())

print("\n========== FEATURES BY CLASS ==========")
print(
    train_df.groupby(TARGET)[FEATURES]
    .mean()
    .round(2)
)

# Create output directory
OUTPUT_DIR = BASE_DIR / "eda"
OUTPUT_DIR.mkdir(exist_ok=True)

# 1. Class distribution
plt.figure(figsize=(8, 5))
train_df[TARGET].value_counts().reindex(LABEL_ORDER).plot(
    kind="bar",
    rot=0
)
plt.title("Training Dataset - Class Distribution")
plt.xlabel("Air Quality Class")
plt.ylabel("Number of Samples")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "class_distribution.png")
plt.close()

# 2. Feature distributions by class
for feature in FEATURES:
    plt.figure(figsize=(8, 5))

    for label in LABEL_ORDER:
        values = train_df.loc[
            train_df[TARGET] == label, feature
        ]
        plt.hist(
            values,
            bins=20,
            alpha=0.45,
            label=label
        )

    plt.title(f"{feature} Distribution by Class")
    plt.xlabel(feature)
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{feature}_distribution.png")
    plt.close()

# 3. Boxplots
for feature in FEATURES:
    plt.figure(figsize=(8, 5))

    train_df.boxplot(
        column=feature,
        by=TARGET,
        grid=False
    )

    plt.title(f"{feature} by Air Quality Class")
    plt.suptitle("")
    plt.xlabel("Class")
    plt.ylabel(feature)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{feature}_boxplot.png")
    plt.close()

# 4. Correlation matrix
correlation = train_df[FEATURES].corr()

print("\n========== FEATURE CORRELATION ==========")
print(correlation.round(2))

plt.figure(figsize=(7, 6))
plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")

plt.xticks(range(len(FEATURES)), FEATURES, rotation=45)
plt.yticks(range(len(FEATURES)), FEATURES)

for i in range(len(FEATURES)):
    for j in range(len(FEATURES)):
        plt.text(
            j, i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "correlation_matrix.png")
plt.close()

print("\nEDA completed successfully!")
print(f"Charts saved in: {OUTPUT_DIR}")
