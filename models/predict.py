
import joblib
import pandas as pd
from pathlib import Path

# Locate the saved model
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "agrisense_model.joblib"

# Load model bundle
artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
FEATURE_COLS = artifact["feature_cols"]


def predict_yield(input_data):
    """
    Predict crop yield from input features.

    input_data can be a dictionary or a pandas DataFrame.
    """

    # Convert dictionary into DataFrame
    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])

    # Check required features
    missing = [
        col for col in FEATURE_COLS
        if col not in input_data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    # Keep exactly the training feature columns and order
    input_data = input_data[FEATURE_COLS]

    # Generate prediction
    prediction = model.predict(input_data)

    return max(0.0, float(prediction[0]))


if __name__ == "__main__":

    # Test using an existing training row
    data_path = ROOT / "data" / "features_train.csv"

    df = pd.read_csv(data_path)

    sample = df.iloc[0][FEATURE_COLS].to_dict()

    result = predict_yield(sample)

    print("Prediction test successful!")
    print("Predicted crop yield:", result)
