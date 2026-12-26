
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"

test = np.load(DATA_DIR / "test.npz")
X_test, y_test = test["X"], test["y"]

metadata = joblib.load(DATA_DIR / "metadata.pkl")
classes = metadata["classes"]

models = {
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "MLP": "mlp_neural_network.pkl"
}

results = []

for name, filename in models.items():

    model = joblib.load(MODEL_DIR / filename)
    predictions = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        )
    })

    print(f"\n========== {name} ==========")

    print(classification_report(
        y_test,
        predictions,
        labels=np.arange(len(classes)),
        target_names=classes,
        zero_division=0
    ))

results_df = pd.DataFrame(results)

print("\n========== FINAL MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    BASE_DIR / "reports" / "deployment_comparison.csv",
    index=False
)
