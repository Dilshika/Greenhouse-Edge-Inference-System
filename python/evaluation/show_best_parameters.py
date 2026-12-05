
from pathlib import Path
import json
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_ROOT = PROJECT_ROOT / "results"

DATASET = "second_edition"

MODEL_CONFIG = {
    "GRU": {
        "folder": "gru_keras_tuned",
        "file": "gru_keras_tuned_preprocessing.joblib",
    },
    "LSTM": {
        "folder": "lstm_keras_tuned",
        "file": "lstm_keras_tuned_preprocessing.joblib",
    },
    "TinyML": {
        "folder": "tinyml_keras_tuned",
        "file": "tinyml_keras_tuned_preprocessing.joblib",
    },
    "XGBoost": {
        "folder": "xgboost_optuna_tuned",
        "file": "xgboost_optuna_preprocessing.joblib",
    },
}

OUTPUT_FILE = RESULTS_ROOT / f"best_hyperparameters_{DATASET}.xlsx"


def main():

    dataset_path = RESULTS_ROOT / DATASET

    results = []

    # Iterate through every outer split
    outer_splits = sorted(dataset_path.glob("outer_*"))

    for outer_path in outer_splits:

        outer_name = outer_path.name

        # Iterate through every inner split
        inner_splits = sorted(outer_path.glob("inner_*"))

        for inner_path in inner_splits:

            inner_name = inner_path.name

            print(f"\nProcessing {outer_name} / {inner_name}")

            # Iterate through every model
            for model_name, config in MODEL_CONFIG.items():

                preprocessing_path = (
                    inner_path
                    / config["folder"]
                    / config["file"]
                )

                if not preprocessing_path.exists():
                    print(f"  Missing: {model_name}")
                    continue

                preprocessing = joblib.load(preprocessing_path)

                if "best_hyperparameters" not in preprocessing:
                    print(f"  No hyperparameters: {model_name}")
                    continue

                hyperparameters = preprocessing["best_hyperparameters"]

                # Create one Excel row per model and split
                row = {
                    "Dataset": DATASET,
                    "Outer Split": outer_name,
                    "Inner Split": inner_name,
                    "Model": model_name,
                }

                # Add each hyperparameter as a separate column
                for key, value in hyperparameters.items():

                    if isinstance(value, (dict, list, tuple)):
                        value = json.dumps(value)

                    row[key] = value

                results.append(row)

                print(f"  Completed: {model_name}")

    if not results:
        print("\nNo hyperparameter results found.")
        return

    # Create DataFrame
    df = pd.DataFrame(results)

    # Keep identification columns first
    identifier_columns = [
        "Dataset",
        "Outer Split",
        "Inner Split",
        "Model",
    ]

    parameter_columns = sorted(
        col for col in df.columns
        if col not in identifier_columns
    )

    df = df[identifier_columns + parameter_columns]

    # Save Excel workbook
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:

        df.to_excel(
            writer,
            sheet_name="Best Parameters",
            index=False
        )

        worksheet = writer.sheets["Best Parameters"]

        # Freeze header and identification columns
        worksheet.freeze_panes = "E2"

        # Enable filters
        worksheet.auto_filter.ref = worksheet.dimensions

        # Automatically adjust column widths
        for column in worksheet.columns:

            max_length = max(
                len(str(cell.value)) if cell.value is not None else 0
                for cell in column
            )

            worksheet.column_dimensions[
                column[0].column_letter
            ].width = min(max_length + 3, 40)

    print("\n" + "=" * 60)
    print("HYPERPARAMETER EXTRACTION COMPLETED")
    print("=" * 60)

    print(f"Total records: {len(results)}")
    print(f"Output file: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
