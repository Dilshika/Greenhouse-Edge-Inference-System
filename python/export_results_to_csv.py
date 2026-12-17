import argparse
import csv
import json
import os
from pathlib import Path

MODELS = ["tinyml", "xgboost", "lstm", "gru"]
TARGETS = ["Temperature", "Humidity", "CO2"]

METRICS = [
    "mae",
    "rmse",
    "r2",
    "persistence_mae",
    "persistence_rmse",
    "improvement_over_persistence_mae",
    "improvement_over_persistence_rmse",
]

HEADERS = [
    "Dataset",
    "Outer Split",
    "Inner Split",
    "Model",
    "Target",
    "MAE",
    "RMSE",
    "R2",
    "Persistence MAE",
    "Persistence RMSE",
    "Improvement MAE",
    "Improvement RMSE",
    "Lookback",
    "Horizon",
    "Interval Minutes",
    "Epochs Completed",
    "Best Validation Loss",
    "Train Windows",
    "Validation Windows",
    "Test Windows",
]


def find_metrics_json(results_dir, edition, outer_id, inner_id, model):
    """Check standard model folder and xgboost_horizon_3 folder."""
    base = Path(results_dir) / edition / f"outer_{outer_id}" / f"inner_{inner_id}"
    candidates = [
        base / model / f"{model}_test_metrics.json",
    ]
    if model == "xgboost":
        candidates.append(base / "xgboost_horizon_3" / "xgboost_test_metrics.json")

    for path in candidates:
        if path.exists():
            return path
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Export rotating-split test metrics JSON files to CSV."
    )
    parser.add_argument("--edition", required=True, help="e.g. first_edition_h3 or second_edition_h3")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output", default=None, help="Output CSV path")
    args = parser.parse_args()

    output_path = Path(
        args.output
        or f"results_csv/{args.edition}_detailed_metrics.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing rows to avoid duplicates when re-running
    rows_by_key = {}
    if output_path.exists():
        with output_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (
                    row["Dataset"],
                    row["Outer Split"],
                    row["Inner Split"],
                    row["Model"],
                    row["Target"],
                )
                rows_by_key[key] = row

    added = 0
    updated = 0
    skipped = 0

    for outer in range(1, 7):
        for inner in range(1, 4):
            outer_id = f"{outer:02d}"
            inner_id = f"{inner:02d}"

            for model in MODELS:
                json_path = find_metrics_json(
                    args.results_dir, args.edition, outer_id, inner_id, model
                )

                if json_path is None:
                    print(f"SKIP: {args.edition}/outer_{outer_id}/inner_{inner_id}/{model}")
                    skipped += 1
                    continue

                with json_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)

                test_metrics = (
                    data.get("test_metrics")
                    or data.get("floating_point_test_metrics")
                    or {}
                )

                for target, metrics in test_metrics.items():
                    key = (
                        args.edition,
                        f"Outer {outer_id}",
                        f"Inner {inner_id}",
                        model.upper(),
                        target,
                    )

                    row = {
                        "Dataset": key[0],
                        "Outer Split": key[1],
                        "Inner Split": key[2],
                        "Model": key[3],
                        "Target": key[4],
                        "MAE": metrics.get("mae"),
                        "RMSE": metrics.get("rmse"),
                        "R2": metrics.get("r2"),
                        "Persistence MAE": metrics.get("persistence_mae"),
                        "Persistence RMSE": metrics.get("persistence_rmse"),
                        "Improvement MAE": metrics.get("improvement_over_persistence_mae"),
                        "Improvement RMSE": metrics.get("improvement_over_persistence_rmse"),
                        "Lookback": data.get("lookback"),
                        "Horizon": data.get("horizon"),
                        "Interval Minutes": data.get("interval_minutes"),
                        "Epochs Completed": data.get("epochs_completed"),
                        "Best Validation Loss": data.get("best_validation_loss"),
                        "Train Windows": data.get("window_counts", {}).get("train"),
                        "Validation Windows": data.get("window_counts", {}).get("validation"),
                        "Test Windows": data.get("window_counts", {}).get("test"),
                    }

                    if key in rows_by_key:
                        updated += 1
                    else:
                        added += 1
                    rows_by_key[key] = row

    sorted_rows = sorted(
        rows_by_key.values(),
        key=lambda r: (
            r["Dataset"],
            r["Outer Split"],
            r["Inner Split"],
            r["Model"],
            r["Target"],
        ),
    )

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HEADERS)
        writer.writeheader()
        writer.writerows(sorted_rows)

    print("\n========== CSV EXPORT SUMMARY ==========")
    print(f"Edition:         {args.edition}")
    print(f"New records:     {added}")
    print(f"Updated records: {updated}")
    print(f"Skipped JSONs:   {skipped}")
    print(f"Total rows:      {len(sorted_rows)}")
    print(f"CSV saved to:    {output_path}")
    print("========================================")


if __name__ == "__main__":
    main()