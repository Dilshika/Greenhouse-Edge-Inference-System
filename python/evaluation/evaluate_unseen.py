"""
Evaluate already-trained greenhouse forecasting models on test_unseen.csv.

- Uses exactly the same load_split/build_windows as training_data.py.
- Defaults to horizon 3 (15 minutes with five-minute sampling).
- Fits no scaler and trains/tunes no model.
- Uses identical valid windows for all four architectures in an outer split.
- Checks saved model horizon metadata before predicting.

Examples (from the project's python directory):
    python evaluate_unseen_corrected.py
    python evaluate_unseen_corrected.py --horizon 1
    python evaluate_unseen_corrected.py --dataset first_edition --outer outer_01 --inner inner_01
    python evaluate_unseen_corrected.py --results-dataset-template "{dataset}"
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATASETS = ["first_edition", "second_edition"]
OUTER_SPLITS = [f"outer_{i:02d}" for i in range(1, 7)]
INNER_SPLITS = [f"inner_{i:02d}" for i in range(1, 4)]
MODELS = ["gru", "lstm", "xgboost", "tinyml"]
FEATURE_COLUMNS = ["Temperature", "Humidity", "CO2"]
TARGETS = FEATURE_COLUMNS.copy()

LOOKBACK = 12
HORIZON = 3
INTERVAL_MINUTES = 5


def get_project_root(explicit_root=None):
    """Find the Python project root, regardless of the script's subfolder."""
    if explicit_root is not None:
        root = Path(explicit_root).expanduser().resolve()
        if not (root / "training_data.py").is_file():
            raise FileNotFoundError(f"training_data.py not found in {root}")
        return root

    for root in [Path.cwd(), *Path.cwd().parents,
                 *Path(__file__).resolve().parents]:
        if (root / "training_data.py").is_file():
            return root

    raise FileNotFoundError(
        "Cannot locate training_data.py. Supply --project-root with "
        "the path to Greenhouse-Edge-Inference-System/python."
    )


def resolve_results_dataset(results_root, dataset, horizon, template):
    """Select the results folder, never the data folder with a horizon suffix."""
    if template is not None:
        folder = results_root / template.format(dataset=dataset, horizon=horizon)
    else:
        # Prefer an explicitly horizon-labelled results folder when available.
        suffixed = results_root / f"{dataset}_h{horizon}"
        plain = results_root / dataset
        folder = suffixed if suffixed.is_dir() else plain

    if not folder.is_dir():
        raise FileNotFoundError(f"Missing results directory: {folder}")

    print(f"Using model results: {folder}")
    return folder


def load_model_and_artifacts(model_dir, model_name):
    """Use the same saved model filenames as the original evaluator."""
    if model_name == "xgboost":
        path = model_dir / "xgboost_models.joblib"
        bundle = joblib.load(path)
        return bundle, None

    from tensorflow.keras.models import load_model

    if model_name == "tinyml":
        model_file = "tinyml_mlp_forecast.keras"
    else:
        model_file = f"{model_name}_forecast.keras"

    model = load_model(model_dir / model_file, compile=False)
    preprocessing = joblib.load(model_dir / f"{model_name}_preprocessing.joblib")
    return model, preprocessing


def validate_model_configuration(metadata, model_dir, args):
    """Reject accidentally mixing H1 models with H3 targets, or vice versa."""
    expected = {
        "lookback": args.lookback,
        "horizon": args.horizon,
        "interval_minutes": args.interval_minutes,
    }
    for key, value in expected.items():
        saved = metadata.get(key) if isinstance(metadata, dict) else None
        if saved is None:
            if key == "horizon" and not args.allow_unverified_metadata:
                raise ValueError(
                    f"{model_dir}: saved horizon is missing. Verify the model "
                    "was trained for the requested horizon. Only if verified, "
                    "use --allow-unverified-metadata."
                )
            print(f"WARNING: {model_dir}: cannot verify saved {key}.")
        elif float(saved) != float(value):
            raise ValueError(
                f"{model_dir}: model was trained with {key}={saved}, "
                f"but evaluation requested {value}. Select the correct model."
            )

    if isinstance(metadata, dict):
        for key, expected_columns in [
            ("feature_columns", FEATURE_COLUMNS),
            ("target_columns", TARGETS),
        ]:
            saved = metadata.get(key)
            if saved is not None and list(saved) != expected_columns:
                raise ValueError(
                    f"{model_dir}: saved {key}={list(saved)} does not match "
                    f"evaluation order={expected_columns}."
                )


def verify_held_out_compartment(outer_dir, inner_split, unseen_compartments):
    """
    Verify that the unseen compartment does not occur in fit or validation.
    This checks the split files, not the provenance of the saved model itself.
    """
    for name in ["fit.csv", "validation.csv"]:
        path = outer_dir / inner_split / name
        if not path.is_file():
            raise FileNotFoundError(f"Cannot verify held-out compartment: {path}")

        frame = pd.read_csv(
            path, usecols=lambda column: column.strip() == "Compartment"
        )
        frame.columns = frame.columns.str.strip()
        if "Compartment" not in frame or frame["Compartment"].isna().any():
            raise ValueError(f"Missing compartment labels: {path}")

        compartments = set(frame["Compartment"].astype(str).str.strip())
        overlap = unseen_compartments & compartments
        if overlap:
            raise ValueError(f"Unseen compartment {overlap} occurs in {path}")


def create_windows(df, lookback, horizon, interval_minutes, build_windows):
    """Delegate all window selection to the training implementation."""
    windows = build_windows(
        df,
        lookback=lookback,
        horizon=horizon,
        interval_minutes=interval_minutes,
    )
    print("Window audit:", windows.audit)
    return windows


def scale_inputs(X, preprocessing):
    """
    Apply saved standardization statistics only (no scaler fitting).
    Standard training_data workflow stores per-feature means/stds in scalers.
    Also accepts per-flattened-position means/stds if saved by the MLP.
    """
    if not isinstance(preprocessing, dict):
        raise TypeError("Expected a saved preprocessing dictionary.")

    scalers = preprocessing.get("scalers", preprocessing)
    if not isinstance(scalers, dict):
        raise TypeError("Expected saved X_mean/X_std and y_mean/y_std.")

    mean = np.asarray(scalers["X_mean"], dtype=np.float32)
    std = np.asarray(scalers["X_std"], dtype=np.float32)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Stored input scaling statistics are invalid.")

    n_features = X.shape[-1]
    flat_width = X.shape[1] * n_features
    if mean.size == n_features and std.size == n_features:
        X_scaled = (X - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)
    elif mean.size == flat_width and std.size == flat_width:
        flat = X.reshape(len(X), -1)
        X_scaled = ((flat - mean.reshape(1, -1)) /
                    std.reshape(1, -1)).reshape(X.shape)
    else:
        raise ValueError(
            f"Saved input scaling shapes {mean.shape}, {std.shape} "
            f"do not match X shape {X.shape}."
        )
    return X_scaled.astype(np.float32)


def inverse_scale_predictions(predictions_scaled, preprocessing):
    scalers = preprocessing.get("scalers", preprocessing)
    mean = np.asarray(scalers["y_mean"], dtype=np.float32).reshape(1, -1)
    std = np.asarray(scalers["y_std"], dtype=np.float32).reshape(1, -1)
    if mean.size != len(TARGETS) or std.size != len(TARGETS):
        raise ValueError("Saved target scaling does not match forecast targets.")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Stored target scaling statistics are invalid.")
    if predictions_scaled.ndim != 2 or predictions_scaled.shape[1] != len(TARGETS):
        raise ValueError(f"Unexpected prediction shape: {predictions_scaled.shape}")
    return predictions_scaled * std + mean


def predict(model, model_name, X):
    """Adapt input shape without guessing whether TinyML flattens internally."""
    if model_name == "xgboost":
        X_flat = X.reshape(len(X), -1)
        if not isinstance(model, dict):
            raise TypeError("Expected an XGBoost model bundle dictionary.")
        models = model.get("models", model)
        missing = [target for target in TARGETS if target not in models]
        if missing:
            raise KeyError(f"Missing saved XGBoost target models: {missing}")
        predictions = np.column_stack([
            models[target].predict(X_flat) for target in TARGETS
        ])
    else:
        shape = model.input_shape
        if isinstance(shape, list):
            raise ValueError("Expected a single-input Keras forecasting model.")
        if len(shape) == 2 and model_name == "tinyml":
            model_input = X.reshape(len(X), -1)
        elif len(shape) == 3:
            model_input = X
        else:
            raise ValueError(f"{model_name}: unexpected model input shape {shape}")

        if any(expected is not None and int(expected) != actual
               for expected, actual in zip(shape[1:], model_input.shape[1:])):
            raise ValueError(
                f"{model_name}: model expects {shape}, got {model_input.shape}"
            )
        predictions = model.predict(model_input, verbose=0)

    predictions = np.asarray(predictions)
    if predictions.shape != (len(X), len(TARGETS)):
        raise ValueError(f"{model_name}: invalid predictions shape {predictions.shape}")
    if not np.isfinite(predictions).all():
        raise ValueError(f"{model_name}: non-finite predictions detected.")
    return predictions


def calculate_metrics(y_true, y_pred, persistence):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    persistence_mae = mean_absolute_error(y_true, persistence)
    persistence_rmse = np.sqrt(mean_squared_error(y_true, persistence))

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Persistence_MAE": persistence_mae,
        "Persistence_RMSE": persistence_rmse,
        "Improvement_MAE": persistence_mae - mae,
        "Improvement_RMSE": persistence_rmse - rmse,
    }


def evaluate_model(dataset, outer_split, inner_split, model_name,
                   model_dir, windows, unseen_compartment, args):
    print(f"Evaluating: {model_dir}")
    model, preprocessing = load_model_and_artifacts(model_dir, model_name)
    metadata = model if model_name == "xgboost" else preprocessing
    validate_model_configuration(metadata, model_dir, args)

    X, y = windows.X, windows.y
    persistence = windows.persistence

    if model_name == "xgboost":
        # Actual XGBoost training uses raw flattened input and raw targets.
        predictions = predict(model, model_name, X)
    else:
        X_scaled = scale_inputs(X, preprocessing)
        predictions_scaled = predict(model, model_name, X_scaled)
        predictions = inverse_scale_predictions(predictions_scaled, preprocessing)

    if not np.isfinite(predictions).all():
        raise ValueError(f"{model_dir}: non-finite predictions after inverse scaling.")

    for index, target in enumerate(TARGETS):
        yield {
            "Dataset": dataset,
            "Outer_Split": outer_split,
            "Inner_Split": inner_split,
            "Model": model_name.upper(),
            "Target": target,
            "Test_Type": "unseen",
            "Compartment": unseen_compartment,
            "Lookback": args.lookback,
            "Horizon": args.horizon,
            "Interval_Minutes": args.interval_minutes,
            "Test_Windows": len(X),
            **calculate_metrics(y[:, index], predictions[:, index],
                                persistence[:, index]),
        }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--dataset", choices=DATASETS, default=None)
    parser.add_argument("--outer", choices=OUTER_SPLITS, default=None)
    parser.add_argument("--inner", choices=INNER_SPLITS, default=None)
    parser.add_argument("--model", choices=MODELS, default=None)
    parser.add_argument("--lookback", type=int, default=LOOKBACK)
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--interval-minutes", type=float, default=INTERVAL_MINUTES)
    parser.add_argument("--results-dataset-template", default=None,
                        help='Override results folder naming, e.g. "{dataset}" '
                             'or "{dataset}_h{horizon}".')
    parser.add_argument("--allow-unverified-metadata", action="store_true",
                        help="Allow missing horizon metadata only after manually "
                             "confirming the correct model. Mismatches still fail.")
    args = parser.parse_args()
    if min(args.lookback, args.horizon, args.interval_minutes) <= 0:
        parser.error("Lookback, horizon and interval must be positive.")
    return args


def main():
    args = parse_args()
    project_root = get_project_root(args.project_root)
    sys.path.insert(0, str(project_root))
    from training_data import load_split, build_windows, FEATURES, TARGETS as TRAIN_TARGETS

    if list(FEATURES) != FEATURE_COLUMNS or list(TRAIN_TARGETS) != TARGETS:
        raise ValueError("Training and evaluation feature/target order differs.")

    data_root = args.data_root or project_root / "data"
    results_root = args.results_root or project_root / "results"
    output_root = args.output_root or Path(f"unseen_results_h{args.horizon}")
    datasets = [args.dataset] if args.dataset else DATASETS
    outer_splits = [args.outer] if args.outer else OUTER_SPLITS
    inner_splits = [args.inner] if args.inner else INNER_SPLITS
    models = [args.model] if args.model else MODELS

    print(f"Forecast: {args.horizon * args.interval_minutes:g} minutes ahead")
    all_results = []
    audit_rows = []

    for dataset in datasets:
        results_dataset = resolve_results_dataset(
            results_root, dataset, args.horizon, args.results_dataset_template
        )
        for outer_split in outer_splits:
            outer_dir = data_root / dataset / "rotating_splits" / outer_split
            unseen_path = outer_dir / "test_unseen.csv"
            print(f"\nLoading unseen test data: {unseen_path}")

            # load_split parses timestamps, validates columns and sorts data.
            unseen_df = load_split(unseen_path)
            compartments = set(unseen_df["Compartment"])
            if len(compartments) != 1:
                raise ValueError(
                    f"{unseen_path}: expected one held-out compartment, "
                    f"found {sorted(compartments)}."
                )
            unseen_compartment = next(iter(compartments))

            # Construct raw windows ONCE; all models receive the exact same X/y.
            windows = create_windows(
                unseen_df, args.lookback, args.horizon,
                args.interval_minutes, build_windows,
            )
            if len(windows.X) < 2:
                raise ValueError("At least two valid windows are needed to compute R2.")
            expected_delta = pd.Timedelta(
                minutes=args.horizon * args.interval_minutes
            )
            actual_delta = (windows.metadata["target_timestamp"] -
                            windows.metadata["forecast_origin"])
            if not actual_delta.eq(expected_delta).all():
                raise ValueError("Unexpected forecast timestamp alignment.")

            audit_rows.append({
                "Dataset": dataset,
                "Outer_Split": outer_split,
                "Test_Type": "unseen",
                "Compartment": unseen_compartment,
                "Lookback": args.lookback,
                "Horizon": args.horizon,
                "Interval_Minutes": args.interval_minutes,
                **windows.audit,
            })

            for inner_split in inner_splits:
                verify_held_out_compartment(outer_dir, inner_split, compartments)
                for model_name in models:
                    model_dir = results_dataset / outer_split / inner_split / f"{model_name}_horizon_{args.horizon}"
                    if not model_dir.is_dir():
                        raise FileNotFoundError(f"Missing model folder: {model_dir}")
                    all_results.extend(evaluate_model(
                        dataset, outer_split, inner_split, model_name,
                        model_dir, windows, unseen_compartment, args,
                    ))

    detailed_df = pd.DataFrame(all_results)
    expected_rows = (len(datasets) * len(outer_splits) * len(inner_splits)
                     * len(models) * len(TARGETS))
    if len(detailed_df) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} evaluation records, got {len(detailed_df)}."
        )

    summary_df = (
        detailed_df.groupby(
            ["Dataset", "Model", "Target", "Test_Type", "Lookback",
             "Horizon", "Interval_Minutes"]
        )
        .agg(
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            R2_mean=("R2", "mean"),
            Persistence_MAE_mean=("Persistence_MAE", "mean"),
            Improvement_MAE_mean=("Improvement_MAE", "mean"),
            Improvement_RMSE_mean=("Improvement_RMSE", "mean"),
            Split_Count=("MAE", "count"),
        )
        .reset_index()
    )

    # Write results only after all requested evaluations succeed.
    output_root.mkdir(parents=True, exist_ok=True)
    detailed_path = output_root / "unseen_results_detailed_latest.csv"
    summary_path = output_root / "unseen_results_summary_latest.csv"
    audit_path = output_root / "unseen_window_audit_latest.csv"
    detailed_df.to_csv(detailed_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    pd.DataFrame(audit_rows).to_csv(audit_path, index=False)

    print(f"\nEvaluation complete: {len(detailed_df)} / {expected_rows} records")
    print(f"Detailed results: {detailed_path}")
    print(f"Summary results:  {summary_path}")
    print(f"Window audit:     {audit_path}")


if __name__ == "__main__":
    main()
