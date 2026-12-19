#!/usr/bin/env bash
set -euo pipefail

DATA_NAMES=$1
DATA_SUBDIR=$2
DEV_NUM=$3
shift 3

BASE_PATH=${1:-/home/MiniLLM}
MASTER_PORT=${2:-2113}
GPUS_PER_NODE=${3:-1}
CKPT_NAME=${4:-gpt2-base}
CKPT="${BASE_PATH}/results/gpt2/train/${CKPT_NAME}/"
SAVE_PATH="${BASE_PATH}/results/gpt2/eval_main/"

CMD=(torchrun --nproc_per_node "$GPUS_PER_NODE" --nnodes 1 --node_rank 0
     --master_addr localhost --master_port "$MASTER_PORT" "${BASE_PATH}/evaluate.py"
     --base-path "$BASE_PATH" --model-path "$CKPT" --ckpt-name "$CKPT_NAME"
     --n-gpu "$GPUS_PER_NODE" --model-type gpt2
     --data-dir "${BASE_PATH}/data/${DATA_SUBDIR}" --data-names "$DATA_NAMES"
     --num-workers 0 --dev-num "$DEV_NUM" --data-process-workers -1 --json-data
     --eval-batch-size 16 --max-length 512 --max-prompt-length 256
     --do-eval --save "$SAVE_PATH" --seed 10
     --deepspeed --deepspeed_config "${BASE_PATH}/configs/deepspeed/ds_config.json"
     --type eval_main --do-sample --top-k 0 --top-p 1.0 --temperature 1.0)
# Explicit --model-path from run_eval.sh can override the default training path.
if (( $# > 4 )); then CMD+=("${@:5}"); fi

export NCCL_DEBUG=""
export TOKENIZERS_PARALLELISM=false
export PYTHONIOENCODING=utf-8
export PYTHONPATH="$BASE_PATH"
mkdir -p "$SAVE_PATH"
printf '%q ' "${CMD[@]}"; printf '\n'
"${CMD[@]}"
