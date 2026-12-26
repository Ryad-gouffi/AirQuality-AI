
import numpy as np
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =====================================
# PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# =====================================
# LOAD DATA
# =====================================

train = np.load(DATA_DIR / "train.npz")
val = np.load(DATA_DIR / "val.npz")

X_train, y_train = train["X"], train["y"]
X_val, y_val = val["X"], val["y"]

metadata = joblib.load(DATA_DIR / "metadata.pkl")

class_names = metadata["classes"]

print("========== DATA ==========")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Classes:", class_names)

# =====================================
# DEFINE MODELS
# =====================================

models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=6,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "MLP Neural Network": MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        solver="adam",
        alpha=0.001,
        learning_rate_init=0.001,
        max_iter=2000,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=42
    )
}

# =====================================
# TRAIN AND EVALUATE
# =====================================

results = []

trained_models = {}

for name, model in models.items():

    print("\n" + "=" * 50)
    print("TRAINING:", name)
    print("=" * 50)

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    precision = precision_score(
        y_val, predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_val, predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_val, predictions,
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

    trained_models[name] = model

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_val,
            predictions,
            labels=np.arange(len(class_names)),
            target_names=class_names,
            zero_division=0
        )
    )

    # Save each trained model
    filename = name.lower().replace(" ", "_")
    joblib.dump(model, MODEL_DIR / f"{filename}.pkl")

# =====================================
# COMPARE MODELS
# =====================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1_Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

# =====================================
# SELECT BEST MODEL USING VALIDATION
# =====================================

best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]

best_filename = best_name.lower().replace(" ", "_")

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.pkl"
)

# =====================================
# BEST MODEL CONFUSION MATRIX
# =====================================

best_predictions = best_model.predict(X_val)

cm = confusion_matrix(
    y_val,
    best_predictions,
    labels=np.arange(len(class_names))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", values_format="d")

plt.title(f"Best Model: {best_name}")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "best_model_confusion_matrix.png"
)

plt.close()

# =====================================
# SAVE BEST MODEL INFORMATION
# =====================================

best_info = {
    "best_model": best_name,
    "selection_metric": "Validation Macro F1 Score",
    "validation_accuracy": float(
        results_df.iloc[0]["Accuracy"]
    ),
    "validation_f1": float(
        results_df.iloc[0]["F1_Score"]
    ),
    "classes": class_names,
    "features": metadata["features"]
}

with open(
    REPORT_DIR / "best_model_info.json",
    "w"
) as file:
    json.dump(best_info, file, indent=4)

print("\n========== BEST MODEL ==========")
print("Selected:", best_name)
print(f"Validation F1: {best_info['validation_f1']:.4f}")
print("Saved: models/best_model.pkl")

print("\nTraining and evaluation completed!")
