
import pandas as pd
import numpy as np

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]

errors = pd.read_csv(
    ROOT / "models" / "validation_errors.csv"
)

coconut = errors[errors["Crop"] == "Coconut"].copy()

# Calculate signed and percentage errors
coconut["Signed_Error"] = (
    coconut["Predicted_Yield"] - coconut["Actual_Yield"]
)

coconut["Percentage_Error"] = (
    coconut["Signed_Error"].abs()
    / coconut["Actual_Yield"].clip(lower=1)
) * 100

print("\nCOCONUT ERROR ANALYSIS")
print("Number of records:", len(coconut))
print("Average actual yield:", coconut["Actual_Yield"].mean())
print("Average predicted yield:", coconut["Predicted_Yield"].mean())
print("Average signed error:", coconut["Signed_Error"].mean())
print("Average percentage error:", coconut["Percentage_Error"].mean())

print("\nCOCONUT ERRORS BY STATE")

print(
    coconut.groupby("State").agg(
        Records=("Absolute_Error", "size"),
        MAE=("Absolute_Error", "mean"),
        Actual_Yield=("Actual_Yield", "mean"),
        Predicted_Yield=("Predicted_Yield", "mean")
    ).round(2).to_string()
)

print("\nALL COCONUT VALIDATION RECORDS")

print(
    coconut[
        [
            "State",
            "Crop_Year",
            "Actual_Yield",
            "Predicted_Yield",
            "Absolute_Error"
        ]
    ].to_string(index=False)
)
