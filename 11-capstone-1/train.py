"""
Train the final CPK / fuel economy model.

Pipeline (reproduces notebook.ipynb):
  1. Load raw EPA dataset (data/fuel_economy.csv)
  2. Filter to gasoline vehicles, no EV/PHEV, year <= 2026
  3. Drop leakage / derived / high-missing / constant columns
  4. Save clean table to data/modeling_table.csv
  5. 60/20/20 train/val/test split
  6. DictVectorizer + XGBRegressor (tuned on validation in notebook)
  7. Evaluate on validation and test
  8. Save models/dv.joblib, models/xgb_model.joblib, models/metadata.json
"""

import json
import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import xgboost as xgb


RAW_PATH = "data/fuel_economy.csv"
CLEAN_PATH = "data/modeling_table.csv"
MODELS_DIR = "models"
TARGET = "comb08"

# Columns to drop (leakage, derived, high-missing, identifiers)
DROP_COLS = [
    "id", "model", "baseModel",
    "city08", "highway08", "cityA08", "highwayA08", "combA08",
    "cityE", "highwayE", "combE",
    "co2", "co2A", "co2TailpipeGpm",
    "fuelCost08", "fuelCostA08",
    "ghgScore", "ghgScoreA", "feScore", "youSaveSpend",
    "barrels08", "barrelsA08",
    "UCity", "UHighway",
    "annual_gallons", "cost_per_mile", "co2_per_mile_g",
    "mpg_band", "cost_band", "co2_band", "range_band",
    "phevCity", "phevHwy", "phevComb",
    "range", "rangeCity", "rangeHwy", "rangeA",
    "phevBlended", "charge120", "charge240",
    "gears", "sCharger", "tCharger", "fuelType2",
    "guzzler", "evMotor", "atvType", "trans_dscr",
    "startStop", "mfrCode", "eng_dscr",
    "createdOn", "modifiedOn",
    "displacement_l", "is_model_year_2026", "is_guzzler", "vehicle_age",
    "is_awd", "is_4wd", "is_fwd", "is_rwd",
]

# Extra columns dropped after filtering (become constant or redundant)
DROP_EXTRA = ["is_electric", "is_plugin_hybrid", "is_diesel", "fuelType",
              "is_supercharged", "is_start_stop", "is_flex_fuel"]


def load_and_clean(raw_path: str = RAW_PATH) -> pd.DataFrame:
    """Load raw EPA data and produce the clean modeling table."""
    df = pd.read_csv(raw_path, low_memory=False)
    print(f"Loaded raw: {df.shape}")

    # --- Row filter ---
    n0 = len(df)
    df = df[df["is_electric"] == False]
    df = df[df["fuelType1"].isin(
        ["Regular Gasoline", "Premium Gasoline", "Midgrade Gasoline"])]
    df = df[df["is_plugin_hybrid"] == False]
    df = df[df["year"] <= 2026]
    print(f"After row filter: {len(df)} rows (from {n0})")

    # --- Column drop ---
    drop_now = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=drop_now)

    # --- Fill drive, drop missing cylinders ---
    df["drive"] = df["drive"].fillna("Unknown")
    df = df.dropna(subset=["cylinders"])

    # --- Drop newly-constant columns ---
    drop_extra = [c for c in DROP_EXTRA if c in df.columns]
    df = df.drop(columns=drop_extra)

    # --- Drop the 2 rows with missing trany ---
    df = df.dropna(subset=["trany"])

    print(f"Clean table: {df.shape}")
    return df


def evaluate(y_true, y_pred) -> dict:
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = float((np.abs((y_true - y_pred) / y_true)).mean() * 100)
    return {"rmse": round(float(rmse), 4),
            "mae": round(float(mae), 4),
            "r2": round(float(r2), 4),
            "mape": round(mape, 2)}


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs("data", exist_ok=True)

    df = load_and_clean(RAW_PATH)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"Saved clean table -> {CLEAN_PATH}")

    # --- Split 60 / 20 / 20 ---
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42)

    print(f"Split -> train {len(X_train)} | val {len(X_val)} | test {len(X_test)}")

    # --- Encode with DictVectorizer ---
    dv = DictVectorizer(sparse=True)
    X_train_enc = dv.fit_transform(X_train.to_dict(orient="records"))
    X_val_enc = dv.transform(X_val.to_dict(orient="records"))
    X_test_enc = dv.transform(X_test.to_dict(orient="records"))
    print(f"Encoded features: {X_train_enc.shape[1]}")

    # --- Train final XGBoost (tuned params from notebook) ---
    params = {
        "n_estimators": 700,
        "max_depth": 10,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    }
    model = xgb.XGBRegressor(
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        **params,
    )
    model.fit(X_train_enc, y_train)

    # --- Evaluate ---
    val_metrics = evaluate(y_val, model.predict(X_val_enc))
    test_metrics = evaluate(y_test, model.predict(X_test_enc))
    print(f"Validation: {val_metrics}")
    print(f"Test      : {test_metrics}")

    # --- Save artifacts ---
    import joblib
    joblib.dump(dv, os.path.join(MODELS_DIR, "dv.joblib"))
    joblib.dump(model, os.path.join(MODELS_DIR, "xgb_model.joblib"))

    metadata = {
        "model_type": "XGBRegressor",
        "target": TARGET,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "n_features_encoded": int(X_train_enc.shape[1]),
        "best_params": params,
        "fixed_params": {
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": -1,
        },
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "raw_columns": list(X.columns),
        "notes": (
            "Gasoline vehicles only (no EV, no PHEV), model years <= 2026. "
            "Target is EPA test-cycle combined MPG (comb08), not real-world fuel economy. "
            "Fuel CPK (USD/km) can be derived as fuel_price / MPG."
        ),
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved artifacts -> {MODELS_DIR}/ (dv.joblib, xgb_model.joblib, metadata.json)")


if __name__ == "__main__":
    main()