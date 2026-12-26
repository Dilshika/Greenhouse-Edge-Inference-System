"""
tune_tinyml_keras_tuner.py

Uses KerasTuner to tune the TinyML MLP greenhouse forecasting model.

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

# Change these to the exact column names in your CSV files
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
BATCH_SIZE = 32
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

    df = df.copy()

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"],
        errors="raise",
    )

    windows = build_windows(
        df,
        lookback=lookback,
        horizon=horizon,
        interval_minutes=INTERVAL_MINUTES,
    )

    return windows.X, windows.y


def prepare_data(dataset, outer_split, inner_split):

    fit_df, validation_df = load_data(
        dataset, outer_split, inner_split
    )

    # Generate compartment-aware windows FIRST.
    X_train_raw, y_train_raw = create_windows(
        fit_df, LOOKBACK, HORIZON
    )

    X_validation_raw, y_validation_raw = create_windows(
        validation_df, LOOKBACK, HORIZON
    )

    # Calculate statistics using training data only.
    X_mean = X_train_raw.mean(axis=(0, 1), keepdims=True)
    X_std = X_train_raw.std(axis=(0, 1), keepdims=True)

    y_mean = y_train_raw.mean(axis=0, keepdims=True)
    y_std = y_train_raw.std(axis=0, keepdims=True)

    X_std = np.where(X_std < 1e-8, 1.0, X_std)
    y_std = np.where(y_std < 1e-8, 1.0, y_std)

    # Standardise.
    X_train_scaled = (X_train_raw - X_mean) / X_std
    X_validation_scaled = (
        X_validation_raw - X_mean
    ) / X_std

    y_train_scaled = (y_train_raw - y_mean) / y_std
    y_validation_scaled = (
        y_validation_raw - y_mean
    ) / y_std

    # Flatten AFTER scaling for TinyML.
    X_train_scaled = X_train_scaled.reshape(
        len(X_train_scaled), -1
    )

    X_validation_scaled = X_validation_scaled.reshape(
        len(X_validation_scaled), -1
    )

    scaler = {
        "X_mean": X_mean,
        "X_std": X_std,
        "y_mean": y_mean,
        "y_std": y_std,
    }

    print("Training shape:", X_train_scaled.shape)
    print("Validation shape:", X_validation_scaled.shape)

    return (
        X_train_scaled,
        y_train_scaled,
        X_validation_scaled,
        y_validation_scaled,
        scaler,
    )


# ============================================================
# 3. TINYML MODEL BUILDER FOR KERAS TUNER
# ============================================================

def build_tinyml_model(hp):
    keras.utils.set_random_seed(RANDOM_SEED)

    hidden_units_1 = hp.Choice(
        "hidden_units_1",
        values=[16, 32, 64]
    )

    hidden_units_2 = hp.Choice(
        "hidden_units_2",
        values=[0, 16, 32]
    )

    dropout = hp.Choice(
        "dropout",
        values=[0.0, 0.1, 0.2]
    )

    learning_rate = hp.Choice(
        "learning_rate",
        values=[0.001, 0.0005, 0.0001]
    )

    model = keras.Sequential()

    model.add(
        layers.Input(
            shape=(LOOKBACK * len(FEATURE_COLUMNS),)
        )
    )

    model.add(
        layers.Dense(
            hidden_units_1,
            activation="relu"
        )
    )

    if dropout > 0:
        model.add(layers.Dropout(dropout))

    # Optional second hidden layer
    if hidden_units_2 > 0:
        model.add(
            layers.Dense(
                hidden_units_2,
                activation="relu"
            )
        )

        if dropout > 0:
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
# 4. RUN KERAS TUNER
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
        hypermodel=build_tinyml_model,
        objective="val_mae",
        max_trials=MAX_TRIALS,
        executions_per_trial=EXECUTIONS_PER_TRIAL,
        directory=TUNING_ROOT,
        project_name=f"tinyml_{dataset}_{outer_split}_{inner_split}",
        overwrite=True,
        seed=RANDOM_SEED,
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True,
        verbose=1
    )

    tuner.search(
        X_train,
        y_train,
        validation_data=(
            X_validation,
            y_validation
        ),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping],
        verbose=1
    )

    best_hp = tuner.get_best_hyperparameters(1)[0]
    best_model = tuner.get_best_models(1)[0]

    return best_hp, best_model, scaler


# ============================================================
# 5. SAVE BEST MODEL
# ============================================================

def save_best_model(best_hp, best_model, scaler, dataset, outer_split, inner_split):
    output_dir = (
        RESULTS_ROOT
        / dataset
        / outer_split
        / inner_split
        / "tinyml_keras_tuned_actual"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "tinyml_keras_tuned_forecast.keras"
    best_model.save(model_path)

    preprocessing_path = (
        output_dir
        / "tinyml_keras_tuned_preprocessing.joblib"
    )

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
        preprocessing_path
    )

    return output_dir


# ============================================================
# 6. MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run KerasTuner for one TinyML inner split."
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
        f"Starting KerasTuner TinyML tuning..."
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