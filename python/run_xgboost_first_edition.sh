#!/bin/bash

set -e


for outer in {1..6}; do
    for inner in {1..3}; do

        OUTER=$(printf "%02d" $outer)
        INNER=$(printf "%02d" $inner)

        TRAIN="data/first_edition/rotating_splits/outer_${OUTER}/inner_${INNER}/fit.csv"
        VALIDATION="data/first_edition/rotating_splits/outer_${OUTER}/inner_${INNER}/validation.csv"
        TEST="data/first_edition/rotating_splits/outer_${OUTER}/test_seen.csv"
        OUTPUT="results/first_edition_h3/outer_${OUTER}/inner_${INNER}/xgboost_horizon_3"

        echo "======================================================"
        echo "Running First Edition XGBoost (H=3) | Outer ${OUTER} - Inner ${INNER}"
        echo "======================================================"

        python train_xgboost_first_edition.py \
            --train "$TRAIN" \
            --validation "$VALIDATION" \
            --test "$TEST" \
            --output-dir "$OUTPUT" \
            --lookback 12 \
            --horizon 3 \
            --interval-minutes 5

    done
done

echo "All 18 first-edition XGBoost (horizon=3) runs completed!"