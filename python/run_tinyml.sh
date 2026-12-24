#!/bin/bash

set -e


for outer in {1..6}; do
    for inner in {1..3}; do

        OUTER=$(printf "%02d" $outer)
        INNER=$(printf "%02d" $inner)

        TRAIN="data/second_edition/rotating_splits/outer_${OUTER}/inner_${INNER}/fit.csv"
        VALIDATION="data/second_edition/rotating_splits/outer_${OUTER}/inner_${INNER}/validation.csv"
        TEST="data/second_edition/rotating_splits/outer_${OUTER}/test_seen.csv"
        OUTPUT="results/second_edition_h3/outer_${OUTER}/inner_${INNER}/tinyml_horizon_3"

        echo "======================================================"
        echo "Running Second Edition TinyML (H=3) | Outer ${OUTER} - Inner ${INNER}"
        echo "======================================================"

        python train_tinyml_second_edition.py \
            --train "$TRAIN" \
            --validation "$VALIDATION" \
            --test "$TEST" \
            --output-dir "$OUTPUT" \
            --lookback 12 \
            --horizon 3 \
            --interval-minutes 5

    done
done

echo "All 18 second-edition TinyML (horizon=3) runs completed!"