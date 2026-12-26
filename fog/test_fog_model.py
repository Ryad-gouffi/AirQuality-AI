
from pathlib import Path
import time
import joblib
import numpy as np

from sklearn.metrics import accuracy_score, f1_score, classification_report

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
TEST_FILE = BASE_DIR.parent / "ml" / "processed" / "test.npz"

# Load Fog model and preprocessing artifacts
model = joblib.load(MODEL_DIR / "decision_tree.pkl")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")
encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")

# Load normalized test data
data = np.load(TEST_FILE)
X_test = data["X"]
y_test = data["y"]

print("========== FOG MODEL TEST ==========")
print("Model:", type(model).__name__)
print("Samples:", len(X_test))
print("Features:", X_test.shape[1])
print("Classes:", encoder.classes_)

# Measure prediction execution time
start = time.perf_counter()
y_pred = model.predict(X_test)
elapsed_ms = (time.perf_counter() - start) * 1000

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average="weighted")

print("\n========== RESULTS ==========")
print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Weighted F1: {f1:.4f} ({f1 * 100:.2f}%)")
print(f"Total inference time: {elapsed_ms:.4f} ms")
print(f"Average per sample: {elapsed_ms / len(X_test):.6f} ms")

print("\n========== CLASSIFICATION REPORT ==========")
print(
    classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_,
        zero_division=0
    )
)

print("\n========== SAMPLE PREDICTIONS ==========")
for i in range(min(10, len(X_test))):
    actual = encoder.inverse_transform([int(y_test[i])])[0]
    predicted = encoder.inverse_transform([int(y_pred[i])])[0]
    print(f"{i + 1:02d}. Actual: {actual:<8} | Predicted: {predicted}")

print("\n[OK] Fog Decision Tree test completed.")
