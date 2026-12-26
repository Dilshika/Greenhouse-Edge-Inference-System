
#!/bin/bash

# ==========================================
# TINYML Hyperparameter Tuning - Overnight
# ==========================================

set -euo pipefail

SCRIPT="tune_tinyml_keras_tuner.py"
PYTHON="python"

LOG_DIR="logs/tinyml_tuning"
mkdir -p "$LOG_DIR"

if [[ ! -f "$SCRIPT" ]]; then
    echo "ERROR: Python script not found: $SCRIPT"
    exit 1
fi

SUMMARY="$LOG_DIR/summary_$(date +%Y%m%d_%H%M%S).csv"

echo "Dataset,Outer,Inner,Status,Start,End" > "$SUMMARY"

TOTAL=0
SUCCESS=0
FAILED=0

echo "Python: $($PYTHON --version)"
echo "Script: $SCRIPT"

run_experiment() {

    local dataset=$1
    local outer=$2
    local inner=$3

    TOTAL=$((TOTAL + 1))

    local name="${dataset}_${outer}_${inner}"
    local log_file="$LOG_DIR/${name}.log"

    local start_time
    start_time=$(date '+%Y-%m-%d %H:%M:%S')

    echo ""
    echo "=========================================="
    echo "[$TOTAL/36] Running: $name"
    echo "Started: $start_time"
    echo "=========================================="

    local status

    if "$PYTHON" -u "$SCRIPT" \
        --dataset "$dataset" \
        --outer "$outer" \
        --inner "$inner" \
        > "$log_file" 2>&1; then

        status="SUCCESS"
        SUCCESS=$((SUCCESS + 1))

    else

        status="FAILED"
        FAILED=$((FAILED + 1))

    fi

    local end_time
    end_time=$(date '+%Y-%m-%d %H:%M:%S')

    echo "$dataset,$outer,$inner,$status,$start_time,$end_time" >> "$SUMMARY"

    echo "Status: $status"
    echo "Completed: $name"
}

for dataset in first_edition second_edition; do

    for outer in  outer_01 outer_02 outer_03 outer_04 outer_05 outer_06; do

        for inner in inner_01 inner_02 inner_03; do

            run_experiment "$dataset" "$outer" "$inner"

        done

    done

done



echo ""
echo "=========================================="
echo "TINYML TUNING COMPLETED"
echo "=========================================="

echo "Total experiments : $TOTAL"
echo "Successful        : $SUCCESS"
echo "Failed            : $FAILED"
echo "Summary file      : $SUMMARY"
echo "=========================================="
