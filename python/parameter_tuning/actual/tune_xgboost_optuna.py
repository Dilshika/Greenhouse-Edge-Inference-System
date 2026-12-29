"""
tune_xgboost_optuna.py

Uses Optuna to tune the XGBoost greenhouse forecasting model.

Uses:
- fit.csv for training
- validation.csv for validation

Does not use:
- test_seen.csv
- test_unseen.csv
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import optuna
import argparse
from functools import lru_cache
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    "/Users/dilshika/Desktop/Research/Greenhouse-Edge-Inference-System/python"
)

import sys

sys.path.insert(0, str(PROJECT_ROOT))

from training_data import load_split, build_windows

DATA_ROOT = PROJECT_ROOT / "data"
RESULTS_ROOT = PROJECT_ROOT / "results"
TUNING_ROOT = PROJECT_ROOT / "parameter_tuning/actual/optuna_results"

DATASET = "second_edition"
OUTER_SPLIT = "outer_06"
INNER_SPLIT = "inner_03"

LOOKBACK = 12
HORIZON = 3
INTERVAL_MINUTES = 5

# Change these to the exact column names in your CSV files
FEATURE_COLUMNS = [
    "Temperature",
    "Humidity",
    "CO2",
]

TARGET_COLUMNS = FEATURE_COLUMNS

N_TRIALS = 30
RANDOM_SEED = 42


# ============================================================
# 2. DATA LOADING AND WINDOW CREATION
# ============================================================

def load_data(dataset, outer_split, inner_split):
    fit_path = (
        DATA_ROOT
        / dataset
        / "rotating_splits"
        / outer_split
        / inner_split
        / "fit.csv"
    )

    validation_path = (
        DATA_ROOT
        / dataset
        / "rotating_splits"
        / outer_split
        / inner_split
        / "validation.csv"
    )

    if not fit_path.exists():
        raise FileNotFoundError(f"Missing fit file: {fit_path}")

    if not validation_path.exists():
        raise FileNotFoundError(
            f"Missing validation file: {validation_path}"
        )

    fit_df = load_split(fit_path)
    validation_df = load_split(validation_path)

    return fit_df, validation_df


def create_windows(df, lookback, horizon):
    """Build 3D windows from timestamped, compartment-labelled data."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("create_windows requires a DataFrame, not a NumPy array")

    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="raise")

    if df["Timestamp"].isna().any():
        raise ValueError("Missing timestamps found.")

    windows = build_windows(
        df,
        lookback=lookback,
        horizon=horizon,
        interval_minutes=INTERVAL_MINUTES,
    )

    # Keep the time and feature dimensions until after scaling.
    return windows.X, windows.y


def prepare_data(dataset, outer_split, inner_split):
    # Reuse identical prepared arrays for every trial and the final refit.
    return _prepare_data(dataset, outer_split, inner_split, HORIZON)


@lru_cache(maxsize=1)
def _prepare_data(dataset, outer_split, inner_split, horizon):
    fit_df, validation_df = load_data(dataset, outer_split, inner_split)

    if fit_df["Timestamp"].max() >= validation_df["Timestamp"].min():
        raise ValueError("Training and validation periods overlap or are out of order.")

    if set(fit_df["Compartment"]) != set(validation_df["Compartment"]):
        raise ValueError("Training and validation compartments do not match.")

    # Generate windows BEFORE conversion/scaling removes metadata.
    X_train_raw, y_train_raw = create_windows(fit_df, LOOKBACK, horizon)
    X_validation_raw, y_validation_raw = create_windows(
        validation_df, LOOKBACK, horizon
    )

    # Keep the original MinMax scaling method: fit on training rows only.
    # No validation or test observations influence the scaler.
    scaler = MinMaxScaler()
    scaler.fit(fit_df[FEATURE_COLUMNS].to_numpy())

    n_features = len(FEATURE_COLUMNS)

    def scale_and_flatten(X):
        # Scale each environmental feature independently at every time step,
        # then flatten the 12 x 3 window for XGBoost.
        scaled = scaler.transform(X.reshape(-1, n_features))
        return scaled.reshape(len(X), -1).astype(np.float32)

    X_train_scaled = scale_and_flatten(X_train_raw)
    X_validation_scaled = scale_and_flatten(X_validation_raw)
    y_train_scaled = scaler.transform(y_train_raw).astype(np.float32)
    y_validation_scaled = scaler.transform(y_validation_raw).astype(np.float32)

    print("Training shapes:", X_train_scaled.shape, y_train_scaled.shape)
    print("Validation shapes:", X_validation_scaled.shape, y_validation_scaled.shape)

    return (
        X_train_scaled,
        y_train_scaled,
        X_validation_scaled,
        y_validation_scaled,
        scaler,
    )


# ============================================================
# 3. OPTUNA OBJECTIVE
# ============================================================

def objective(trial,dataset, outer_split, inner_split):
    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        scaler,
    ) = prepare_data(dataset, outer_split, inner_split)

    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators",
            100,
            800,
            step=100
        ),
        "max_depth": trial.suggest_int(
            "max_depth",
            3,
            10
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate",
            0.01,
            0.3,
            log=True
        ),
        "subsample": trial.suggest_float(
            "subsample",
            0.6,
            1.0
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree",
            0.6,
            1.0
        ),
        "min_child_weight": trial.suggest_int(
            "min_child_weight",
            1,
            10
        ),
        "gamma": trial.suggest_float(
            "gamma",
            0.0,
            5.0
        ),
        "reg_alpha": trial.suggest_float(
            "reg_alpha",
            0.0,
            10.0
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda",
            0.0,
            10.0
        ),
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "objective": "reg:squarederror",
    }

    validation_mae_scores = []

    for target_index, target_name in enumerate(TARGET_COLUMNS):

        model = XGBRegressor(**params)

        model.fit(
            X_train,
            y_train[:, target_index],
            eval_set=[
                (X_validation, y_validation[:, target_index])
            ],
            verbose=False
        )

        validation_predictions = model.predict(X_validation)

        validation_mae = mean_absolute_error(
            y_validation[:, target_index],
            validation_predictions
        )

        validation_mae_scores.append(validation_mae)

    # Average validation MAE across temperature, humidity and CO2
    average_validation_mae = np.mean(validation_mae_scores)

    return average_validation_mae


# ============================================================
# 4. TRAIN BEST XGBOOST MODELS
# ============================================================

def train_best_models(best_params,dataset, outer_split, inner_split):
    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        scaler,
    ) = prepare_data(dataset, outer_split, inner_split)

    models = {}
    validation_metrics = {}

    for target_index, target_name in enumerate(TARGET_COLUMNS):

        model = XGBRegressor(**best_params)

        model.fit(
            X_train,
            y_train[:, target_index],
            eval_set=[
                (X_validation, y_validation[:, target_index])
            ],
            verbose=False
        )

        validation_predictions = model.predict(X_validation)

        validation_metrics[target_name] = {
            "MAE": mean_absolute_error(
                y_validation[:, target_index],
                validation_predictions
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    y_validation[:, target_index],
                    validation_predictions
                )
            ),
            "R2": r2_score(
                y_validation[:, target_index],
                validation_predictions
            ),
        }

        models[target_name] = model

    return models, validation_metrics


# ============================================================
# 5. SAVE BEST MODELS
# ============================================================

def save_best_models(
    best_params,
    models,
    validation_metrics,
    scaler,
    dataset, 
    outer_split, 
    inner_split
):
    output_dir = (
        RESULTS_ROOT
        / dataset
        / outer_split
        / inner_split
        / "xgboost_optuna_tuned_actual"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "xgboost_optuna_models.joblib"
    preprocessing_path = output_dir / "xgboost_optuna_preprocessing.joblib"

    joblib.dump(models, model_path)

    joblib.dump(
        {
            "feature_columns": FEATURE_COLUMNS,
            "target_columns": TARGET_COLUMNS,
            "lookback": LOOKBACK,
            "horizon": HORIZON,
            "interval_minutes": INTERVAL_MINUTES,
            "scaler": scaler,
            "best_hyperparameters": best_params,
            "validation_metrics": validation_metrics,
        },
        preprocessing_path
    )

    return output_dir


# ============================================================
# 6. MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run Optuna for one XgBoost inner split."
    )
    parser.add_argument(
        "--dataset",
        default=DATASET,
        choices=["first_edition", "second_edition"],
        help="Dataset edition to tune (default: first_edition)",
    )
    parser.add_argument(
        "--outer",
        default=OUTER_SPLIT,
        help="Outer split name, e.g. outer_01",
    )
    parser.add_argument(
        "--inner",
        default=INNER_SPLIT,
        help="Inner split name, e.g. inner_01",
    )
    args = parser.parse_args()
    
    TUNING_ROOT.mkdir(parents=True, exist_ok=True)

    print(
        f"Starting Optuna XGBoost tuning..."
        f"{args.dataset} / {args.outer} / {args.inner}..."
    )

    study = optuna.create_study(
        direction="minimize",
        study_name="xgboost_greenhouse_tuning",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED)
    )

    study.optimize(
        lambda trial: objective(trial, dataset=args.dataset, outer_split=args.outer, inner_split=args.inner),
        n_trials=N_TRIALS
    )

    best_params = study.best_params.copy()
    best_params["random_state"] = RANDOM_SEED
    best_params["n_jobs"] = -1
    best_params["objective"] = "reg:squarederror"

    print("\nBest average validation MAE:")
    print(study.best_value)

    print("\nBest hyperparameters:")
    print(json.dumps(study.best_params, indent=4))

    models, validation_metrics = train_best_models(best_params, dataset=args.dataset, outer_split=args.outer, inner_split=args.inner)

    output_dir = save_best_models(
        best_params=best_params,
        models=models,
        validation_metrics=validation_metrics,
        scaler=prepare_data(args.dataset,args.outer,args.inner)[4],
        dataset=args.dataset,
        outer_split=args.outer,
        inner_split=args.inner
    )

    print("\nBest model saved to:")
    print(output_dir)


if __name__ == "__main__":
    main()