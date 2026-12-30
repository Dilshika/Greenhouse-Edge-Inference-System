from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from tensorflow import keras

PROJECT_ROOT = Path("/Users/dilshika/Desktop/Research/Greenhouse-Edge-Inference-System/python")
sys.path.insert(0, str(PROJECT_ROOT))
from training_data import load_split, build_windows

DATA_ROOT = PROJECT_ROOT / "data"
RESULTS_ROOT = PROJECT_ROOT / "results"

DATASET = "second_edition"  # Change to "first_edition" for the first edition
FEATURE_COLUMNS = ["Temperature", "Humidity", "CO2"]

MODEL_CONFIG = {
    "GRU": {
        "folder": "gru_keras_tuned_actual",
        "prep_file": "gru_keras_tuned_preprocessing.joblib",
        "model_file": "gru_keras_tuned_forecast.keras",
        "flatten": False,
    },
    "LSTM": {
        "folder": "lstm_keras_tuned_actual",
        "prep_file": "lstm_keras_tuned_preprocessing.joblib",
        "model_file": "lstm_keras_tuned_forecast.keras",
        "flatten": False,
    },
    "TinyML": {
        "folder": "tinyml_keras_tuned_actual",
        "prep_file": "tinyml_keras_tuned_preprocessing.joblib",
        "model_file": "tinyml_keras_tuned_forecast.keras",
        "flatten": True,
    },
    "XGBoost": {
        "folder": "xgboost_optuna_tuned_actual",
        "prep_file": "xgboost_optuna_preprocessing.joblib",
        "model_file": "xgboost_optuna_models.joblib",
        "flatten": True,
    },
}

OUTPUT_FILE = RESULTS_ROOT / f"best_hyperparameters_and_mae_{DATASET}_actual.xlsx"


def create_windows(values: np.ndarray, lookback: int, horizon: int, flatten: bool):
    X, y = [], []
    for i in range(lookback, len(values) - horizon + 1):
        x_win = values[i - lookback : i]
        y_tgt = values[i + horizon - 1]
        if np.isnan(x_win).any() or np.isnan(y_tgt).any():
            continue
        X.append(x_win.reshape(-1) if flatten else x_win)
        y.append(y_tgt)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def evaluate_saved_model(model_name: str, config: dict, model_dir: Path, val_df: pd.DataFrame, prep: dict) -> dict:
    scaler = prep["scaler"]
    lookback = prep["lookback"]
    horizon = prep["horizon"]

    feature_columns = prep.get("feature_columns", FEATURE_COLUMNS)
    target_columns = prep.get("target_columns", FEATURE_COLUMNS)

    if isinstance(scaler, dict):
        # Reproduce TinyML training preprocessing using saved statistics.
        required = {"X_mean", "X_std", "y_mean", "y_std"}
        if not required.issubset(scaler):
            raise ValueError(f"Unsupported scaler dictionary for {model_name}: {list(scaler)}")
        val_df = val_df.copy()
        val_df["Timestamp"] = pd.to_datetime(val_df["Timestamp"], errors="raise")
        windows = build_windows(
            val_df, lookback=lookback, horizon=horizon,
            interval_minutes=prep.get("interval_minutes", 5),
        )
        X_val = (windows.X - scaler["X_mean"]) / scaler["X_std"]
        y_val_scaled = (windows.y - scaler["y_mean"]) / scaler["y_std"]
        if config["flatten"] and len(X_val):
            X_val = X_val.reshape(len(X_val), -1)
    else:
        # Preserve the original preprocessing for sklearn scalers.
        val_scaled = scaler.transform(val_df[feature_columns].values)
        X_val, y_val_scaled = create_windows(val_scaled, lookback, horizon, config["flatten"])

    if len(X_val) == 0:
        raise ValueError(f"No valid validation windows for {model_name}")

    if model_name == "XGBoost":
        # Can read directly from saved validation_metrics OR predict from saved models
        models = joblib.load(model_dir / config["model_file"])
        preds_scaled = np.column_stack([models[t].predict(X_val) for t in target_columns])
    else:
        model = keras.models.load_model(model_dir / config["model_file"], compile=False)
        preds_scaled = model.predict(X_val, verbose=0)

    if preds_scaled.shape != y_val_scaled.shape:
        raise ValueError(f"Prediction shape {preds_scaled.shape} != target shape {y_val_scaled.shape} for {model_name}")

    # 1. Scaled MAE (matches the objective used during KerasTuner & Optuna tuning)
    scaled_maes = [
        float(mean_absolute_error(y_val_scaled[:, i], preds_scaled[:, i]))
        for i in range(len(target_columns))
    ]

    # 2. Physical-unit MAE (°C, %, ppm) after inverse scaling
    if isinstance(scaler, dict):
        y_val_phys = y_val_scaled * scaler["y_std"] + scaler["y_mean"]
        preds_phys = preds_scaled * scaler["y_std"] + scaler["y_mean"]
    else:
        y_val_phys = scaler.inverse_transform(y_val_scaled)
        preds_phys = scaler.inverse_transform(preds_scaled)
    phys_maes = {
        target: float(mean_absolute_error(y_val_phys[:, i], preds_phys[:, i]))
        for i, target in enumerate(target_columns)
    }

    return {
        "Val_MAE_Scaled_Mean": round(float(np.mean(scaled_maes)), 6),
        "Val_MAE_Temp_C": round(phys_maes["Temperature"], 4),
        "Val_MAE_Humidity_Pct": round(phys_maes["Humidity"], 4),
        "Val_MAE_CO2_ppm": round(phys_maes["CO2"], 4),
    }


def main():
    dataset_path = RESULTS_ROOT / DATASET
    results = []

    for outer_path in sorted(dataset_path.glob("outer_*")):
        outer_name = outer_path.name
        for inner_path in sorted(outer_path.glob("inner_*")):
            inner_name = inner_path.name
            val_csv = DATA_ROOT / DATASET / "rotating_splits" / outer_name / inner_name / "validation.csv"
            if not val_csv.exists():
                print(f"Missing validation CSV: {val_csv}")
                continue

            val_df = pd.read_csv(val_csv)
            print(f"\nEvaluating {outer_name} / {inner_name}")

            for model_name, config in MODEL_CONFIG.items():
                model_dir = inner_path / config["folder"]
                prep_path = model_dir / config["prep_file"]

                if not prep_path.exists():
                    print(f"  Missing: {model_name}")
                    continue

                prep = joblib.load(prep_path)
                if "best_hyperparameters" not in prep:
                    print(f"  No hyperparameters: {model_name}")
                    continue

                # Use the original training loader for dictionary-based preprocessing.
                model_val_df = load_split(val_csv) if isinstance(prep["scaler"], dict) else val_df
                mae_metrics = evaluate_saved_model(model_name, config, model_dir, model_val_df, prep)

                row = {
                    "Dataset": DATASET,
                    "Outer Split": outer_name,
                    "Inner Split": inner_name,
                    "Model": model_name,
                    **mae_metrics,
                }

                for key, value in prep["best_hyperparameters"].items():
                    if isinstance(value, (dict, list, tuple)):
                        value = json.dumps(value)
                    row[key] = value

                results.append(row)
                print(f"  Completed: {model_name} -> Scaled MAE: {mae_metrics['Val_MAE_Scaled_Mean']}")

    if not results:
        print("\nNo results found.")
        return

    df = pd.DataFrame(results)
    id_cols = ["Dataset", "Outer Split", "Inner Split", "Model"]
    mae_cols = ["Val_MAE_Scaled_Mean", "Val_MAE_Temp_C", "Val_MAE_Humidity_Pct", "Val_MAE_CO2_ppm"]
    param_cols = sorted(c for c in df.columns if c not in id_cols and c not in mae_cols)
    df = df[id_cols + mae_cols + param_cols]

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Best Parameters & MAE", index=False)
        ws = writer.sheets["Best Parameters & MAE"]
        ws.freeze_panes = "E2"
        ws.auto_filter.ref = ws.dimensions
        for col in ws.columns:
            max_len = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 3, 40)

    print(f"\nSaved {len(results)} rows to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()