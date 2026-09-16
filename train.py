"""
Trains a gradient boosting regressor to predict Remaining Useful Life (RUL)
from rolling-window sensor features. Splits by unit (not by row) so the
model is evaluated on machines it has never seen, not just unseen timestamps
from a machine it trained on.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "sensor_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "rul_model.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.json")

SENSOR_COLS = ["temperature", "vibration", "pressure"]
ROLLING_WINDOW = 5
TEST_FRACTION = 0.2
SEED = 42


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.sort_values(["unit_id", "cycle"]).copy()
    for col in SENSOR_COLS:
        grouped = data.groupby("unit_id")[col]
        data[f"{col}_roll_mean"] = grouped.transform(
            lambda s: s.rolling(ROLLING_WINDOW, min_periods=1).mean()
        )
        data[f"{col}_roll_std"] = grouped.transform(
            lambda s: s.rolling(ROLLING_WINDOW, min_periods=1).std().fillna(0)
        )
    return data


def feature_columns():
    cols = ["cycle"] + SENSOR_COLS
    for col in SENSOR_COLS:
        cols += [f"{col}_roll_mean", f"{col}_roll_std"]
    return cols


def main():
    if not os.path.exists(DATA_PATH):
        raise SystemExit(f"No data found at {DATA_PATH}. Run `python simulate.py` first.")

    data = pd.read_csv(DATA_PATH)
    data = engineer_features(data)

    rng = np.random.default_rng(SEED)
    unit_ids = data["unit_id"].unique()
    rng.shuffle(unit_ids)
    n_test = max(1, int(len(unit_ids) * TEST_FRACTION))
    test_units = set(unit_ids[:n_test])

    features = feature_columns()
    train_df = data[~data["unit_id"].isin(test_units)]
    test_df = data[data["unit_id"].isin(test_units)]

    model = GradientBoostingRegressor(random_state=SEED)
    model.fit(train_df[features], train_df["RUL"])

    predictions = model.predict(test_df[features])
    rmse = float(np.sqrt(mean_squared_error(test_df["RUL"], predictions)))
    mae = float(mean_absolute_error(test_df["RUL"], predictions))

    print(f"Held-out units: {sorted(int(u) for u in test_units)}")
    print(f"RMSE: {rmse:.2f} cycles")
    print(f"MAE:  {mae:.2f} cycles")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({"model": model, "features": features}, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump({"rmse": rmse, "mae": mae, "test_units": sorted(int(u) for u in test_units)}, f, indent=2)

    print(f"Saved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
