#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

# Reproduce the original WASD + AMiD medium main setting (with LM).
# Match the DLAKD medium experiment's effective batch size of 32 on one GPU.
GPU_NUM=${WASD_GPU_NUM:-1}
BATCH_SIZE=${WASD_BATCH_SIZE:-8}
GRAD_ACC=${WASD_GRAD_ACC:-4}
EVAL_BATCH_SIZE=${WASD_EVAL_BATCH_SIZE:-32}
MASTER_PORT=${WASD_MASTER_PORT:-2014}
RUN_NAME=${WASD_RUN_NAME:-wasd_20epochs}
HF_REPO_ID=${WASD_HF_REPO_ID:-vohuutridung/DLA-KD}
HF_FOLDER=${WASD_HF_FOLDER:-gpt2-xl-to-medium/${RUN_NAME}}

for value in "$GPU_NUM" "$BATCH_SIZE" "$GRAD_ACC" "$EVAL_BATCH_SIZE" "$MASTER_PORT"; do
    if ! [[ "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "WASD GPU count, batch sizes, accumulation and port must be positive integers" >&2
        exit 2
    fi
done
if ! [[ "$RUN_NAME" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "WASD_RUN_NAME must contain only letters, numbers, underscores or hyphens" >&2
    exit 2
fi
if ! [[ "$HF_REPO_ID" =~ ^[^/[:space:]]+/[^/[:space:]]+$ ]] || [[ -z "$HF_FOLDER" ]]; then
    echo "Invalid Hugging Face repository or folder" >&2
    exit 2
fi

# These are the original medium WASD script's AMiD, LR and save-path defaults.
AMID_ALPHA=-5
AMID_LAM=0.5
LR=0.0001
SAVE_PATH="./results/gpt2/train/0.3B_1.5B#wasd/sink_pr_${AMID_ALPHA}_${AMID_LAM}_${BATCH_SIZE}_${LR}_${RUN_NAME}"

echo "WASD effective batch size: $((GPU_NUM * BATCH_SIZE * GRAD_ACC))"
echo "Training output: $SAVE_PATH"
echo "HF destination: $HF_REPO_ID/$HF_FOLDER"

# Auto-resume currently supports DLAKD only. Keep the untouched legacy
# launcher and override only the per-GPU batch/accumulation configuration.
DLAKD_AUTO_RESUME=0 bash scripts/gpt2/wasd/train_0.3B_1.5B.sh \
    ./ "$MASTER_PORT" "$GPU_NUM" "$AMID_ALPHA" "$AMID_LAM" \
    "$BATCH_SIZE" "$LR" "$RUN_NAME" \
    "--gradient-accumulation-steps $GRAD_ACC --eval-batch-size $EVAL_BATCH_SIZE"

# Only after torchrun succeeds, upload the best validation checkpoint once.
UPLOAD=(python tools/upload_best_ckpt.py "$SAVE_PATH" --repo-id "$HF_REPO_ID" --hf-folder "$HF_FOLDER")
if ! "${UPLOAD[@]}"; then
    echo "Training completed, but HF upload failed. Retry without retraining:" >&2
    printf '%q ' "${UPLOAD[@]}" >&2; printf '\n' >&2
    exit 1
fi
