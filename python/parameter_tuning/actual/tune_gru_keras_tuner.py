"""
tune_gru_keras_tuner.py

Uses KerasTuner to tune the GRU greenhouse forecasting model.

Uses:
- fit.csv for training
- validation.csv for validation and early stopping

Does not use:
- test_seen.csv
- test_unseen.csv
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import keras_tuner as kt
import argparse
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler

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
TUNING_ROOT = PROJECT_ROOT / "parameter_tuning/actual/keras_tuner_results"

DATASET = "first_edition"
OUTER_SPLIT = "outer_01"
INNER_SPLIT = "inner_01"

LOOKBACK = 12
HORIZON = 3
INTERVAL_MINUTES = 5

# Change these to the exact column names in your CSV
FEATURE_COLUMNS = [
    "Temperature",
    "Humidity",
    "CO2",
]

TARGET_COLUMNS = FEATURE_COLUMNS

MAX_TRIALS = 20
EXECUTIONS_PER_TRIAL = 1
MAX_EPOCHS = 100
PATIENCE = 10
RANDOM_SEED = 42


# ============================================================
# 2. DATA LOADING AND WINDOWS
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
        raise FileNotFoundError(f"Missing validation file: {validation_path}")

    fit_df = load_split(fit_path)
    validation_df = load_split(validation_path)

    return fit_df, validation_df

def create_windows(df, lookback, horizon):

    df = df.copy()

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"],
        errors="raise",
    )

    if df["Timestamp"].isna().any():
        raise ValueError("Missing timestamps found.")

    windows = build_windows(
        df,
        lookback=lookback,
        horizon=horizon,
        interval_minutes=INTERVAL_MINUTES,
    )

    return windows.X, windows.y

# def create_windows(df, lookback, horizon):
#     values = df[FEATURE_COLUMNS].values

#     X = []
#     y = []

#     for i in range(lookback, len(df) - horizon + 1):
#         x_window = values[i - lookback:i]
#         y_target = values[i + horizon - 1]

#         if np.isnan(x_window).any() or np.isnan(y_target).any():
#             continue

#         X.append(x_window)
#         y.append(y_target)

#     return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

# ============================================================
# 3. PREPARE DATA
# ============================================================
def prepare_data(dataset, outer_split, inner_split):
    fit_df, validation_df = load_data(dataset, outer_split, inner_split)

    scaler = MinMaxScaler()

    X_train_raw, y_train_raw = create_windows(fit_df, LOOKBACK, HORIZON)
    X_validation_raw, y_validation_raw = create_windows(validation_df, LOOKBACK, HORIZON)

    samples_train, lookback, features = X_train_raw.shape
    samples_validation = X_validation_raw.shape[0]

    X_train_scaled = scaler.fit_transform(
        X_train_raw.reshape(-1, features)
    ).reshape(samples_train, lookback, features)

    X_validation_scaled = scaler.transform(
        X_validation_raw.reshape(-1, features)
    ).reshape(samples_validation, lookback, features)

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
# 4. GRU MODEL BUILDER FOR KERAS TUNER
# ============================================================

def build_gru_model(hp):
    keras.utils.set_random_seed(RANDOM_SEED)

    recurrent_units = hp.Choice(
        "recurrent_units",
        values=[32, 64, 96, 128]
    )

    dense_units = hp.Choice(
        "dense_units",
        values=[16, 32, 64]
    )

    dropout = hp.Choice(
        "dropout",
        values=[0.0, 0.1, 0.2, 0.3]
    )

    learning_rate = hp.Choice(
        "learning_rate",
        values=[0.001, 0.0005, 0.0001]
    )

    model = keras.Sequential()

    model.add(
        layers.GRU(
            recurrent_units,
            input_shape=(LOOKBACK, len(FEATURE_COLUMNS)),
            return_sequences=False
        )
    )

    model.add(layers.Dropout(dropout))

    model.add(
        layers.Dense(
            dense_units,
            activation="relu"
        )
    )

    model.add(layers.Dropout(dropout))

    model.add(
        layers.Dense(
            len(TARGET_COLUMNS)
        )
    )

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="mse",
        metrics=["mae"]
    )

    return model


# ============================================================
# 5. RUN KERAS TUNER
# ============================================================
def run_tuning(dataset, outer_split, inner_split):
    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        scaler,
    ) = prepare_data(dataset, outer_split, inner_split)

    tuner = kt.RandomSearch(
        hypermodel=build_gru_model,
        objective="val_mae",
        max_trials=MAX_TRIALS,
        executions_per_trial=EXECUTIONS_PER_TRIAL,
        directory=TUNING_ROOT,
        project_name=f"gru_{dataset}_{outer_split}_{inner_split}",
        overwrite=True,
        seed=RANDOM_SEED,
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    tuner.search(
        X_train,
        y_train,
        validation_data=(X_validation, y_validation),
        epochs=MAX_EPOCHS,
        batch_size=32,
        callbacks=[early_stopping],
        verbose=1,
    )

    best_hp = tuner.get_best_hyperparameters(1)[0]
    best_model = tuner.get_best_models(1)[0]

    return best_hp, best_model, scaler

# ============================================================
# 6. SAVE BEST MODEL
# ============================================================

def save_best_model(best_hp, best_model, scaler, dataset, outer_split, inner_split):
    output_dir = (
        RESULTS_ROOT
        / dataset
        / outer_split
        / inner_split
        / "gru_keras_tuned_actual"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "gru_keras_tuned_forecast.keras"
    best_model.save(model_path)

    preprocessing_path = output_dir / "gru_keras_tuned_preprocessing.joblib"

    joblib.dump(
        {
            "feature_columns": FEATURE_COLUMNS,
            "target_columns": TARGET_COLUMNS,
            "lookback": LOOKBACK,
            "horizon": HORIZON,
            "interval_minutes": INTERVAL_MINUTES,
            "scaler": scaler,
            "best_hyperparameters": best_hp.values,
        },
        preprocessing_path,
    )

    return output_dir


# ============================================================
# 6. MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run KerasTuner for one GRU inner split."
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
        f"Starting KerasTuner GRU tuning for "
        f"{args.dataset} / {args.outer} / {args.inner}..."
    )

    best_hp, best_model, scaler = run_tuning(
        args.dataset,
        args.outer,
        args.inner,
    )

    output_dir = save_best_model(
        best_hp,
        best_model,
        scaler,
        args.dataset,
        args.outer,
        args.inner,
    )

    print("\nBest hyperparameters:")
    print(json.dumps(best_hp.values, indent=4))
    print(f"\nBest model saved to: {output_dir}")


if __name__ == "__main__":
    main()
