
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "features_train.csv"
MODEL_PATH = ROOT / "models" / "agrisense_model.joblib"


# 1. Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# 2. Separate target and features
TARGET = "Yield"

X = df.drop(columns=["Yield", "Production"])
y = df[TARGET]


# 3. Identify categorical and numerical columns
categorical_cols = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_cols = X.select_dtypes(
    include=["number"]
).columns.tolist()


# 4. Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numerical_cols),
    ("cat", categorical_transformer, categorical_cols)
])


# 5. Create Random Forest model
rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=25,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)


# 6. Complete ML pipeline
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", rf)
])


# 7. Temporal validation
# Hold out 2015-2017 to evaluate future-year performance

train_mask = df["Crop_Year"] <= 2014
valid_mask = df["Crop_Year"] >= 2015

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_valid = X.loc[valid_mask]
y_valid = y.loc[valid_mask]

print("Training rows:", len(X_train))
print("Validation rows:", len(X_valid))


# 8. Train and evaluate
pipeline.fit(X_train, y_train)

predictions = np.maximum(
    pipeline.predict(X_valid), 0
)


# Investigate individual prediction errors

errors = np.abs(y_valid.to_numpy() - predictions)

print("\nERROR ANALYSIS")
print("Median absolute error:", np.median(errors))
print("90th percentile error:", np.percentile(errors, 90))
print("95th percentile error:", np.percentile(errors, 95))
print("Maximum error:", np.max(errors))

# Identify records with the largest errors
error_report = X_valid[
    ["Crop", "State", "Crop_Year"]
].copy()

error_report["Actual_Yield"] = y_valid
error_report["Predicted_Yield"] = predictions
error_report["Absolute_Error"] = errors

error_report = error_report.sort_values(
    "Absolute_Error",
    ascending=False
)

print("\nTOP 10 LARGEST PREDICTION ERRORS")
print(error_report.head(10).to_string(index=False))

# Save error report
error_report.to_csv(
    ROOT / "models" / "validation_errors.csv",
    index=False
)


mae = mean_absolute_error(y_valid, predictions)
rmse = np.sqrt(mean_squared_error(y_valid, predictions))
r2 = r2_score(y_valid, predictions)

print("\nVALIDATION RESULTS")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


# 9. Train final model using all training data
pipeline.fit(X, y)


# 10. Save model
artifact = {
    "model": pipeline,
    "feature_cols": X.columns.tolist(),
    "target": TARGET,
    "validation_metrics": {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }
}

joblib.dump(artifact, MODEL_PATH)

print("\nModel saved successfully!")
print("Location:", MODEL_PATH)
