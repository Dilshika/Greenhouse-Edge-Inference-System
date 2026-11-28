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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "data"
RESULTS_ROOT = PROJECT_ROOT / "results"
TUNING_ROOT = PROJECT_ROOT / "optuna_results"

DATASET = "first_edition"
OUTER_SPLIT = "outer_01"
INNER_SPLIT = "inner_01"

LOOKBACK = 12
HORIZON = 1
INTERVAL_MINUTES = 5

# Change these to the exact column names in your CSV files
FEATURE_COLUMNS = [
    "temperature",
    "humidity",
    "co2",
]

TARGET_COLUMNS = FEATURE_COLUMNS

N_TRIALS = 30
RANDOM_SEED = 42


# ============================================================
# 2. DATA LOADING AND WINDOW CREATION
# ============================================================

def load_data():
    fit_path = (
        DATA_ROOT
        / DATASET
        / "rotating_splits"
        / OUTER_SPLIT
        / INNER_SPLIT
        / "fit.csv"
    )

    validation_path = (
        DATA_ROOT
        / DATASET
        / "rotating_splits"
        / OUTER_SPLIT
        / INNER_SPLIT
        / "validation.csv"
    )

    if not fit_path.exists():
        raise FileNotFoundError(f"Missing fit file: {fit_path}")

    if not validation_path.exists():
        raise FileNotFoundError(
            f"Missing validation file: {validation_path}"
        )

    fit_df = pd.read_csv(fit_path)
    validation_df = pd.read_csv(validation_path)

    return fit_df, validation_df


def create_windows(df, lookback, horizon):
    """
    Create sliding windows.

    X shape: (samples, lookback * features)
    y shape: (samples, features)
    """

    values = df[FEATURE_COLUMNS].values

    X = []
    y = []

    for i in range(lookback, len(df) - horizon + 1):
        X.append(values[i - lookback:i].flatten())
        y.append(values[i + horizon - 1])

    return np.array(X), np.array(y)


def prepare_data():
    fit_df, validation_df = load_data()

    scaler = MinMaxScaler()

    X_train_raw, y_train_raw = create_windows(
        fit_df,
        LOOKBACK,
        HORIZON
    )

    X_validation_raw, y_validation_raw = create_windows(
        validation_df,
        LOOKBACK,
        HORIZON
    )

    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_validation_scaled = scaler.transform(X_validation_raw)

    y_train_scaled = scaler.transform(y_train_raw)
    y_validation_scaled = scaler.transform(y_validation_raw)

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

def objective(trial):
    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        scaler,
    ) = prepare_data()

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

def train_best_models(best_params):
    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        scaler,
    ) = prepare_data()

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
):
    output_dir = (
        RESULTS_ROOT
        / DATASET
        / OUTER_SPLIT
        / INNER_SPLIT
        / "xgboost_optuna_tuned"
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
    TUNING_ROOT.mkdir(parents=True, exist_ok=True)

    print("Starting Optuna XGBoost tuning...")

    study = optuna.create_study(
        direction="minimize",
        study_name="xgboost_greenhouse_tuning",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED)
    )

    study.optimize(
        objective,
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

    models, validation_metrics = train_best_models(best_params)

    output_dir = save_best_models(
        best_params=best_params,
        models=models,
        validation_metrics=validation_metrics,
        scaler=prepare_data()[4],
    )

    print("\nBest model saved to:")
    print(output_dir)


if __name__ == "__main__":
    main()