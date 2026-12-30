"""
evaluate_seen.py

Evaluates already-trained greenhouse forecasting models on test_seen.csv
or test_unseen.csv for horizon 1 or horizon 3. No training or tuning.

Usage examples:
    python evaluate_seen.py --split seen   --horizon 1
    python evaluate_seen.py --split seen   --horizon 3
    python evaluate_seen.py --split unseen --horizon 3

Windows are built per compartment and only inside continuous segments
(no missing timestamps), so inputs and targets never cross compartments
or gaps. Persistence = last observed value in the lookback window.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import load_model


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
RESULTS_ROOT = PROJECT_ROOT / "results"

DATASETS = ["first_edition", "second_edition"]
OUTER_SPLITS = [f"outer_{i:02d}" for i in range(1, 7)]
INNER_SPLITS = [f"inner_{i:02d}" for i in range(1, 4)]
MODELS = ["gru", "lstm", "xgboost", "tinyml"]
TARGETS = ["Temperature", "Humidity", "CO2"]
FEATURE_COLUMNS = ["Temperature", "Humidity", "CO2"]

LOOKBACK = 12
INTERVAL_MINUTES = 5

# Change to match your CSV headers (the splitter default is Timestamp / Compartment).
TIMESTAMP_COLUMN = "Timestamp"
COMPARTMENT_COLUMN = "Compartment"

# Model folder name per horizon. "{model}" is replaced with gru/lstm/xgboost/tinyml.
# Edit these to match the folders you actually saved the models in.
MODEL_FOLDER_TEMPLATE = {
    1: "{model}_horizon_1",
    3: "{model}_horizon_3",
}

# Output folder suffix per horizon, so results never overwrite each other.
OUTPUT_SUFFIX = {1: "horizon_1", 3: "horizon_3"}


# ============================================================
# 2. LOADING MODELS
# ============================================================

def load_model_and_artifacts(model_dir: Path, model_name: str):
    if model_name == "gru":
        return (load_model(model_dir / "gru_forecast.keras"),
                joblib.load(model_dir / "gru_preprocessing.joblib"))
    if model_name == "lstm":
        return (load_model(model_dir / "lstm_forecast.keras"),
                joblib.load(model_dir / "lstm_preprocessing.joblib"))
    if model_name == "tinyml":
        return (load_model(model_dir / "tinyml_mlp_forecast.keras"),
                joblib.load(model_dir / "tinyml_preprocessing.joblib"))
    if model_name == "xgboost":
        return joblib.load(model_dir / "xgboost_models.joblib"), None
    raise ValueError(f"Unknown model: {model_name}")


def get_scalers(preprocessing):
    return (preprocessing["scalers"]
            if isinstance(preprocessing, dict) and "scalers" in preprocessing
            else preprocessing)


def scale_inputs(X, preprocessing):
    s = get_scalers(preprocessing)
    return (X - np.asarray(s["X_mean"], dtype=float)) / np.asarray(s["X_std"], dtype=float)


def inverse_scale_predictions(pred, preprocessing):
    s = get_scalers(preprocessing)
    return pred * np.asarray(s["y_std"], dtype=float) + np.asarray(s["y_mean"], dtype=float)


# ============================================================
# 3. WINDOWING (per compartment, continuous segments only)
# ============================================================

def create_windows(df: pd.DataFrame, lookback: int, horizon: int):
    """
    Returns X (n, lookback, features), y (n, features), and a compartment label per row.
    A window is kept only if all lookback + horizon rows are consecutive
    5-minute observations from one compartment.
    """
    step = pd.Timedelta(minutes=INTERVAL_MINUTES)
    X_all, y_all, comp_all = [], [], []

    for comp, g in df.groupby(COMPARTMENT_COLUMN, sort=False):
        g = g.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)
        t = pd.to_datetime(g[TIMESTAMP_COLUMN])
        values = g[FEATURE_COLUMNS].to_numpy(dtype=float)

        segment_id = (t.diff() != step).cumsum().to_numpy()

        for seg in np.unique(segment_id):
            v = values[np.where(segment_id == seg)[0]]
            for i in range(lookback, len(v) - horizon + 1):
                x_window = v[i - lookback:i]
                y_target = v[i + horizon - 1]
                if np.isnan(x_window).any() or np.isnan(y_target).any():
                    continue
                X_all.append(x_window)
                y_all.append(y_target)
                comp_all.append(comp)

    if not X_all:
        return (np.empty((0, lookback, len(FEATURE_COLUMNS))),
                np.empty((0, len(FEATURE_COLUMNS))), np.array([]))
    return np.array(X_all), np.array(y_all), np.array(comp_all)


# ============================================================
# 4. PREDICTION AND METRICS
# ============================================================

def predict(model, model_name: str, X: np.ndarray) -> np.ndarray:
    if model_name in ("gru", "lstm", "tinyml"):
        return np.asarray(model.predict(X, verbose=0))

    X_flat = X.reshape(X.shape[0], -1)
    if isinstance(model, dict):
        models = model["models"] if isinstance(model.get("models"), dict) else model
        if not all(t in models for t in TARGETS):
            raise KeyError(f"Unexpected xgboost structure. Keys: {list(model.keys())}")
        return np.column_stack([models[t].predict(X_flat) for t in TARGETS])
    return np.asarray(model.predict(X_flat))


def calculate_metrics(y_true, y_pred, persistence):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    p_mae = mean_absolute_error(y_true, persistence)
    p_rmse = np.sqrt(mean_squared_error(y_true, persistence))
    return {
        "MAE": mae, "RMSE": rmse, "R2": r2,
        "Persistence_MAE": p_mae, "Persistence_RMSE": p_rmse,
        "Improvement_MAE": p_mae - mae,
        "Improvement_RMSE": p_rmse - rmse,
    }


# ============================================================
# 5. EVALUATE ONE MODEL
# ============================================================

def evaluate_model(dataset, outer_split, inner_split, model_name,
                   test_df, horizon, split_name):
    model_dir = (RESULTS_ROOT / f"{dataset}_h3" / outer_split / inner_split
                 / MODEL_FOLDER_TEMPLATE[horizon].format(model=model_name))
    if not model_dir.exists():
        print(f"Skipping missing model folder: {model_dir}")
        return []

    print(f"Evaluating: {model_dir}")
    model, preprocessing = load_model_and_artifacts(model_dir, model_name)

    X, y, comps = create_windows(test_df, LOOKBACK, horizon)
    if len(X) == 0:
        print(f"  No valid windows for {dataset}/{outer_split}; skipping.")
        return []

    X_in = X if model_name == "xgboost" else scale_inputs(X, preprocessing)
    pred = predict(model, model_name, X_in)
    if model_name != "xgboost":
        pred = inverse_scale_predictions(pred, preprocessing)

    persistence = X[:, -1, :]

    rows = []
    for ti, target in enumerate(TARGETS):
        base = {
            "Dataset": dataset, "Outer_Split": outer_split, "Inner_Split": inner_split,
            "Model": model_name.upper(), "Target": target,
            "Lookback": LOOKBACK, "Horizon": horizon,
            "Interval_Minutes": INTERVAL_MINUTES, "N_Windows": len(X),
        }
        rows.append({**base, "Compartment": "ALL",
                     **calculate_metrics(y[:, ti], pred[:, ti], persistence[:, ti])})

        if split_name == "seen":
            for comp in np.unique(comps):
                m = comps == comp
                if m.sum() < 2:
                    continue
                rows.append({**base, "Compartment": str(comp), "N_Windows": int(m.sum()),
                             **calculate_metrics(y[m, ti], pred[m, ti], persistence[m, ti])})
    return rows


# ============================================================
# 6. MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["seen", "unseen"], default="seen")
    parser.add_argument("--horizon", type=int, choices=[1, 3], required=True)
    args = parser.parse_args()

    test_file = "test_seen.csv" if args.split == "seen" else "test_unseen.csv"
    output_root = Path(f"{args.split}_results_{OUTPUT_SUFFIX[args.horizon]}")
    output_root.mkdir(parents=True, exist_ok=True)

    all_results = []

    for dataset in DATASETS:
        for outer_split in OUTER_SPLITS:
            path = DATA_ROOT / dataset / "rotating_splits" / outer_split / test_file
            if not path.exists():
                print(f"Skipping missing test file: {path}")
                continue

            print(f"\nLoading {args.split} test data: {path}")
            test_df = pd.read_csv(path)
            for col in (TIMESTAMP_COLUMN, COMPARTMENT_COLUMN, *FEATURE_COLUMNS):
                if col not in test_df.columns:
                    raise KeyError(f"Column {col!r} not in {path}. Found: {list(test_df.columns)}")
            test_df[TIMESTAMP_COLUMN] = pd.to_datetime(test_df[TIMESTAMP_COLUMN])

            for inner_split in INNER_SPLITS:
                for model_name in MODELS:
                    all_results.extend(evaluate_model(
                        dataset, outer_split, inner_split, model_name,
                        test_df, args.horizon, args.split))

    if not all_results:
        print("No results generated. Check paths, folder names and column names.")
        return

    detailed = pd.DataFrame(all_results)
    detailed.to_csv(output_root / f"{args.split}_results_detailed_latest.csv", index=False)

    pooled = detailed[detailed["Compartment"] == "ALL"]
    summary = (pooled.groupby(["Dataset", "Model", "Target"])
               .agg(MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
                    RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
                    R2_mean=("R2", "mean"),
                    Persistence_MAE_mean=("Persistence_MAE", "mean"),
                    Improvement_MAE_mean=("Improvement_MAE", "mean"),
                    Improvement_RMSE_mean=("Improvement_RMSE", "mean"))
               .reset_index())
    summary.to_csv(output_root / f"{args.split}_results_summary_latest.csv", index=False)

    print("\nEvaluation complete.")
    print(f"Detailed: {output_root / f'{args.split}_results_detailed_latest.csv'}")
    print(f"Summary:  {output_root / f'{args.split}_results_summary_latest.csv'}")


if __name__ == "__main__":
    main()
