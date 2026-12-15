from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from tensorflow import keras

PROJECT_ROOT = Path("/Users/dilshika/Desktop/Research/Greenhouse-Edge-Inference-System/python")
DATA_ROOT = PROJECT_ROOT / "data"
RESULTS_ROOT = PROJECT_ROOT / "results"

DATASET = "first_edition"  # Change to "first_edition" for the first edition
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

    val_scaled = scaler.transform(val_df[FEATURE_COLUMNS].values)
    X_val, y_val_scaled = create_windows(val_scaled, lookback, horizon, config["flatten"])

    if model_name == "XGBoost":
        # Can read directly from saved validation_metrics OR predict from saved models
        models = joblib.load(model_dir / config["model_file"])
        preds_scaled = np.column_stack([models[t].predict(X_val) for t in FEATURE_COLUMNS])
    else:
        model = keras.models.load_model(model_dir / config["model_file"])
        preds_scaled = model.predict(X_val, verbose=0)

    # 1. Scaled MAE (matches the objective used during KerasTuner & Optuna tuning)
    scaled_maes = [
        float(mean_absolute_error(y_val_scaled[:, i], preds_scaled[:, i]))
        for i in range(len(FEATURE_COLUMNS))
    ]

    # 2. Physical-unit MAE (°C, %, ppm) after inverse scaling
    y_val_phys = scaler.inverse_transform(y_val_scaled)
    preds_phys = scaler.inverse_transform(preds_scaled)
    phys_maes = [
        float(mean_absolute_error(y_val_phys[:, i], preds_phys[:, i]))
        for i in range(len(FEATURE_COLUMNS))
    ]

    return {
        "Val_MAE_Scaled_Mean": round(float(np.mean(scaled_maes)), 6),
        "Val_MAE_Temp_C": round(phys_maes[0], 4),
        "Val_MAE_Humidity_Pct": round(phys_maes[1], 4),
        "Val_MAE_CO2_ppm": round(phys_maes[2], 4),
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

                mae_metrics = evaluate_saved_model(model_name, config, model_dir, val_df, prep)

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