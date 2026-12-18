#!/usr/bin/env bash
set -euo pipefail

# BASE_PATH MASTER_PORT GPU_NUM BETA_GEO BATCH_SIZE LR SAVE_NAME [extra flags...]
BASE_PATH=${1:-./}
MASTER_PORT=${2:-2012}
GPUS_PER_NODE=${3:-1}
BETA_GEO=${4:-1.0}
BATCH_SIZE=${5:-8}
LR=${6:-0.0001}
SAVE_NAME=${7:-dlakd}

SETTING=${DLA_SETTING:-main}
CKPT_NAME=gpt2-base
TEACHER_CKPT="${BASE_PATH}/results/gpt2/train/sft/gpt2-xlarge/"
DATA_DIR="${BASE_PATH}/processed_data/dolly/full/gpt2/"
case "$SETTING" in
    main)
        CKPT="${BASE_PATH}/results/gpt2/train/init/${CKPT_NAME}"
        SETTING_ARGS=(
            --type adaptive-dlakd
            --lm-data-dir "${BASE_PATH}/processed_data/openwebtext/gpt2/512/10M/"
            --student-gen --gen-num-beams 1 --gen-top-p 1.0
            --init-threshold 0.0 --loss-eps 0.1 --capacity 1000
        )
        ;;
    nolm)
        CKPT="${BASE_PATH}/checkpoints/${CKPT_NAME}"
        SETTING_ARGS=(--type dlakd)
        ;;
    *) echo "Unknown DLA_SETTING: $SETTING (expected main or nolm)" >&2; exit 2 ;;
esac

SAVE_PATH="${BASE_PATH}/results/gpt2/train/0.1B_1.5B#dlakd/${SETTING}_beta${BETA_GEO}_bs${BATCH_SIZE}_lr${LR}_${SAVE_NAME}"

OPTS=(
    --base-path "$BASE_PATH" --model-path "$CKPT" --ckpt-name "$CKPT_NAME"
    --teacher-model-path "$TEACHER_CKPT" --teacher-ckpt-name xlarge-sft
    --teacher-model-fp16 --n-gpu "$GPUS_PER_NODE"
    --data-dir "$DATA_DIR" --num-workers 4 --dev-num 1000
    --lr "$LR" --batch-size "$BATCH_SIZE" --eval-batch-size 64
    --gradient-accumulation-steps 1 --warmup-iters 0 --lr-decay-style cosine
    --weight-decay 1e-2 --clip-grad 1.0 --epochs 20 --kd-ratio 1.0
    --max-length 512 --max-prompt-length 256
    --do-train --do-valid --eval-gen --save-interval -1 --eval-interval -1
    --log-interval 4 --mid-log-num -1 --save "$SAVE_PATH" --seed 10
    --deepspeed --deepspeed_config "${BASE_PATH}/configs/deepspeed/ds_config_zero1_bf16.json"
    --do-sample --top-k 0 --top-p 1.0 --temperature 1.0
    --dla-geo-weight "$BETA_GEO" --dla-eps 1e-8 --dla-chunk-size 128 --student-temp 1.0
    "${SETTING_ARGS[@]}"
)

export NCCL_DEBUG=""
export WANDB_DISABLED=True
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONPATH="$BASE_PATH"
export CODE_BASE=HF

mkdir -p "$SAVE_PATH"
CMD=(torchrun --nproc_per_node "$GPUS_PER_NODE" --nnodes 1 --node_rank 0
     --master_addr localhost --master_port "$MASTER_PORT" "${BASE_PATH}/finetune.py"
     "${OPTS[@]}")
if (( $# > 7 )); then
    CMD+=("${@:8}")
fi
printf '%q ' "${CMD[@]}"; printf '\n'
"${CMD[@]}"
