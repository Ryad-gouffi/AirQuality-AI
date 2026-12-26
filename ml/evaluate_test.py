
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

FEATURES = ["Temperature", "Humidity", "Light", "CO2"]

# Load test dataset
test = np.load(DATA_DIR / "test.npz")

X_test = test["X"]
y_test = test["y"]

# Load selected model and class names
model = joblib.load(MODEL_DIR / "best_model.pkl")
metadata = joblib.load(DATA_DIR / "metadata.pkl")

class_names = metadata["classes"]

# Final predictions
predictions = model.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test, predictions, average="macro", zero_division=0
)
recall = recall_score(
    y_test, predictions, average="macro", zero_division=0
)
f1 = f1_score(
    y_test, predictions, average="macro", zero_division=0
)

print("\n========== FINAL TEST RESULTS ==========")
print(f"Test samples: {len(y_test)}")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    y_test,
    predictions,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=np.arange(len(class_names))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", values_format="d")
plt.title("Random Forest - Final Test")
plt.tight_layout()
plt.savefig(REPORT_DIR / "final_test_confusion_matrix.png")
plt.close()

# Save test predictions
results = pd.DataFrame({
    "Actual": [class_names[i] for i in y_test],
    "Predicted": [class_names[i] for i in predictions],
    "Correct": y_test == predictions
})

results.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)

# Duplicate and overlap audit
train_df = pd.read_csv(BASE_DIR / "train.csv")
val_df = pd.read_csv(BASE_DIR / "val.csv")
test_df = pd.read_csv(BASE_DIR / "test.csv")

print("\n========== DATASET OVERLAP AUDIT ==========")

for name, df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:
    print(f"{name} exact duplicate rows: {df.duplicated().sum()}")


def count_feature_overlap(df1, df2):
    merged = df1[FEATURES].merge(
        df2[FEATURES].drop_duplicates(),
        on=FEATURES,
        how="inner"
    )
    return len(merged)


print(
    "Train/Validation shared feature rows:",
    count_feature_overlap(train_df, val_df)
)

print(
    "Train/Test shared feature rows:",
    count_feature_overlap(train_df, test_df)
)

print(
    "Validation/Test shared feature rows:",
    count_feature_overlap(val_df, test_df)
)

print("\nFinal test evaluation completed!")
