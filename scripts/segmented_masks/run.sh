#!/bin/bash
# Usage: nohup bash scripts/segmented_masks/run.sh > masks_run.log 2>&1 &

DATA=${DATA:-/data/wildlife_datasets/data}
OUTPUT=${OUTPUT:-masks}
LOGS=${LOGS:-$OUTPUT/logs}
WORKERS=${WORKERS:-8}
REPO=$(cd "$(dirname "$0")/../.." && pwd)

export PYTHONPATH=$REPO
# One OpenCV thread per worker, so the job uses at most WORKERS cores.
export OPENCV_FOR_THREADS_NUM=1
mkdir -p "$LOGS"

run() {
    echo "$(date '+%F %T') $1 started"
    python "$REPO/scripts/segmented_masks/generate_masks.py" \
        --dataset "$1" \
        --root "$2" \
        --output "$OUTPUT/$1" \
        --workers "$WORKERS" \
        > "$LOGS/$1.log" 2>&1
    echo "$(date '+%F %T') $1 finished with exit code $?"
}

run SealID "$DATA/SealID"
run BalearicLizard "$DATA/BalearicLizard"
run BirdIndividualID "$DATA/BirdIndividualID"
