
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

train = np.load(DATA_DIR / "train.npz")
val = np.load(DATA_DIR / "val.npz")

X_train, y_train = train["X"], train["y"]
X_val, y_val = val["X"], val["y"]

metadata = joblib.load(DATA_DIR / "metadata.pkl")
classes = metadata["classes"]

# Candidate MLP configurations
mlp = MLPClassifier(
    solver="adam",
    max_iter=3000,
    early_stopping=True,
    n_iter_no_change=40,
    random_state=42
)

param_grid = {
    "hidden_layer_sizes": [
        (8,),
        (16,),
        (32,),
        (8, 4),
        (16, 8),
        (32, 16)
    ],
    "activation": ["relu", "tanh"],
    "alpha": [0.0001, 0.001, 0.01],
    "learning_rate_init": [0.001, 0.005]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    estimator=mlp,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    refit=True
)

print("========== MLP HYPERPARAMETER TUNING ==========")

search.fit(X_train, y_train)

print("\nBest parameters:")
print(search.best_params_)

print(f"\nBest CV Macro F1: {search.best_score_:.4f}")

# Evaluate selected model on validation
best_model = search.best_estimator_
predictions = best_model.predict(X_val)

accuracy = accuracy_score(y_val, predictions)
f1 = f1_score(
    y_val,
    predictions,
    average="macro",
    zero_division=0
)

print("\n========== VALIDATION RESULTS ==========")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_val,
    predictions,
    labels=np.arange(len(classes)),
    target_names=classes,
    zero_division=0
))

# Save tuned model
joblib.dump(
    best_model,
    MODEL_DIR / "tuned_mlp.pkl"
)

# Save tuning results
results = pd.DataFrame(search.cv_results_)

results = results.sort_values(
    by="mean_test_score",
    ascending=False
)

results.to_csv(
    REPORT_DIR / "mlp_tuning_results.csv",
    index=False
)

print("\nTuned MLP saved successfully!")
