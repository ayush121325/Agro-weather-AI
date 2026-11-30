
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "features_train.csv")

# Separate temporal training and validation records
training = df[
    (df["Crop"] == "Coconut") &
    (df["Crop_Year"] <= 2014)
]

validation = df[
    (df["Crop"] == "Coconut") &
    (df["Crop_Year"] >= 2015)
]

print("\nCOCONUT DATA DISTRIBUTION")

print("Training records:", len(training))
print("Validation records:", len(validation))

print("\nTRAINING DATA BY STATE")

print(
    training.groupby("State").agg(
        Records=("Yield", "count"),
        Average_Yield=("Yield", "mean"),
        Minimum_Yield=("Yield", "min"),
        Maximum_Yield=("Yield", "max")
    ).round(2).to_string()
)

print("\nVALIDATION DATA BY STATE")

print(
    validation.groupby("State").agg(
        Records=("Yield", "count"),
        Average_Yield=("Yield", "mean"),
        Minimum_Yield=("Yield", "min"),
        Maximum_Yield=("Yield", "max")
    ).round(2).to_string()
)

print("\nTRAINING DATA BY YEAR")

print(
    training.groupby("Crop_Year")["Yield"]
    .agg(["count", "mean"])
    .round(2).to_string()
)
