#!/bin/bash

set -e

RESULTS_DIR="results"
OUT_DIR="results_csv"
mkdir -p "$OUT_DIR"

# Export First Edition (horizon=3)
python export_results_to_csv.py \
    --edition "first_edition_h3" \
    --results-dir "$RESULTS_DIR" \
    --output "${OUT_DIR}/first_edition_h3_detailed_metrics_actual.csv"

# Export Second Edition (horizon=3)
python export_results_to_csv.py \
    --edition "second_edition_h3" \
    --results-dir "$RESULTS_DIR" \
    --output "${OUT_DIR}/second_edition_h3_detailed_metrics_actual.csv"

# Combine both editions into a single CSV
COMBINED="${OUT_DIR}/all_editions_h3_detailed_metrics_actual.csv"
head -n 1 "${OUT_DIR}/first_edition_h3_detailed_metrics_actual.csv" > "$COMBINED"
tail -n +2 "${OUT_DIR}/first_edition_h3_detailed_metrics_actual.csv" >> "$COMBINED"
tail -n +2 "${OUT_DIR}/second_edition_h3_detailed_metrics_actual.csv" >> "$COMBINED"

echo "Combined CSV created at: ${COMBINED}"