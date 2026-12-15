#!/usr/bin/env bash

set -euo pipefail

cd /home/wzc/nas/home/projects/dggt

export DGGT_DATA_ROOT="$PWD/data/waymo/processed/street_smoke"

NFRAMES=64

ROOT="outputs/waymo_002_nvs_sweep_${NFRAMES}frames_$(date +%Y%m%d_%H%M%S)"

mkdir -p "$ROOT/logs"

test -f inference_novel_view.py

python -m py_compile inference_novel_view.py

CONFIGS=(
    "center:0.00"
    "left_01:-0.01"
    "right_01:0.01"
    "left_02:-0.02"
    "right_02:0.02"
    "left_05:-0.05"
    "right_05:0.05"
    "left_10:-0.10"
    "right_10:0.10"
)

for CONFIG in "${CONFIGS[@]}"
do
    NAME="${CONFIG%%:*}"
    RATIO="${CONFIG#*:}"

    export DGGT_NVS_SHIFT="$RATIO"

    echo "========================================"
    echo "Experiment: $NAME"
    echo "Sequence length: $NFRAMES"
    echo "Shift ratio: $DGGT_NVS_SHIFT"
    echo "========================================"

    python -u inference_novel_view.py \
        --image_dir "$DGGT_DATA_ROOT" \
        --scene_names 2 \
        --input_views 1 \
        --sequence_length "$NFRAMES" \
        --start_idx 0 \
        --mode 2 \
        --ckpt_path pretrained/model_latest_waymo.pth \
        --output_path "$ROOT/$NAME" \
        -images \
        2>&1 | tee "$ROOT/logs/$NAME.log"

    for ((I=0; I<NFRAMES; I++))
    do
        printf -v FRAME "view_%04d.png" "$I"

        if [[ ! -s "$ROOT/$NAME/001/$FRAME" ]]; then
            echo "ERROR: Missing frame $NAME/$FRAME"
            exit 1
        fi
    done

    test -s "$ROOT/$NAME/001/novel_view.mp4"

    echo "COMPLETED: $NAME ($NFRAMES frames)"
done

echo "========================================"
echo "ALL NVS EXPERIMENTS COMPLETED"
echo "Results: $ROOT"
echo "========================================"
