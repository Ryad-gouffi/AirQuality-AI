
import pandas as pd

df = pd.read_csv("data.csv")

print("\n========== RAW DATASET RANGES ==========")

for feature in [
    "Temperature",
    "Humidity",
    "Light",
    "CO2"
]:
    print(f"\n{feature}")
    print("Minimum:", df[feature].min())
    print("Maximum:", df[feature].max())
    print("Mean:", df[feature].mean())

print("\n========== DATASET LABELS ==========")
print(df["label"].value_counts())
