#!/bin/bash
set -euo pipefail
# Usage (from the repository root):
#   bash ./scripts/gpt2/eval/run_eval.sh <checkpoint> [MASTER_PORT] [GPU_NUM] [NUM_SEEDS]
#   bash ./scripts/gpt2/eval/run_eval.sh <checkpoint> --gpu-num 2 --num-seeds 3
#   bash ./scripts/gpt2/eval/run_eval.sh <checkpoint> --gpu-num 2 --seeds 10,30,50
#   bash ./scripts/gpt2/eval/run_eval.sh --run-name pilot --gpu-num 2 --num-seeds 2
#   bash ./scripts/gpt2/eval/run_eval.sh --latest --gpu-num 2 --num-seeds 2 --eval-batch-size 32
#   bash ./scripts/gpt2/eval/run_eval.sh --hf-repo-id username/model --hf-folder experiment --gpu-num 2 --num-seeds 2
#
# <checkpoint> is either a checkpoint directory  results/gpt2/train/<run>/<step>
# or a training run directory                     results/gpt2/train/<run>
# (the step with the best validation ROUGE-L in <run>/log.txt is selected).
# Absolute paths and paths with or without the "results/gpt2/train/" prefix are accepted.

usage() {
    echo "Usage: $0 [<checkpoint> [MASTER_PORT] [GPU_NUM] [NUM_SEEDS]] [options]"
    echo "Sources: --run-name NAME [--latest], --latest, --hf-repo-id ID [--hf-folder FOLDER] [--hf-revision REV]"
    echo "Options: --master-port PORT --gpu-num NUM --num-seeds N (1-5) --seeds SEED,SEED,..."
    echo "         --eval-batch-size N (per GPU; default: 16)"
}

if [[ $# -eq 0 || $1 == --help || $1 == -h ]]; then
    usage
    exit 0
fi
LOCAL_PATH=""
RUN_NAME=""
LATEST=0
HF_REPO_ID=""
HF_FOLDER=""
HF_REVISION=""

MASTER_PORT=29500
GPU_NUM=1
EVAL_BATCH_SIZE=16
NUM_SEEDS=5
DEFAULT_SEEDS=(10 20 30 40 50)
CUSTOM_SEEDS=""
NUM_SEEDS_SET=0

# Keep the original positional interface, while accepting named options.
if [[ $# -gt 0 && $1 != --* ]]; then
    LOCAL_PATH=$1; shift
    if [[ $# -gt 0 && $1 != --* ]]; then MASTER_PORT=$1; shift; fi
    if [[ $# -gt 0 && $1 != --* ]]; then GPU_NUM=$1; shift; fi
    if [[ $# -gt 0 && $1 != --* ]]; then NUM_SEEDS=$1; NUM_SEEDS_SET=1; shift; fi
fi
while [[ $# -gt 0 ]]; do
    case "$1" in
        --local-path) LOCAL_PATH=${2:?"--local-path requires a path"}; shift 2 ;;
        --run-name) RUN_NAME=${2:?"--run-name requires a name"}; shift 2 ;;
        --latest) LATEST=1; shift ;;
        --hf-repo-id) HF_REPO_ID=${2:?"--hf-repo-id requires username/model"}; shift 2 ;;
        --hf-folder|--hf-path-in-repo) HF_FOLDER=${2:?"--hf-folder requires a folder"}; shift 2 ;;
        --hf-revision) HF_REVISION=${2:?"--hf-revision requires a revision"}; shift 2 ;;
        --master-port) MASTER_PORT=${2:?"--master-port requires a value"}; shift 2 ;;
        --gpu-num) GPU_NUM=${2:?"--gpu-num requires a value"}; shift 2 ;;
        --eval-batch-size) EVAL_BATCH_SIZE=${2:?"--eval-batch-size requires a value"}; shift 2 ;;
        --num-seeds) NUM_SEEDS=${2:?"--num-seeds requires a value"}; NUM_SEEDS_SET=1; shift 2 ;;
        --seeds) CUSTOM_SEEDS=${2:?"--seeds requires comma-separated seeds"}; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if ! [[ $GPU_NUM =~ ^[1-9][0-9]*$ ]]; then
    echo "GPU_NUM must be a positive integer" >&2; exit 2
fi
if ! [[ $EVAL_BATCH_SIZE =~ ^[1-9][0-9]*$ ]]; then
    echo "--eval-batch-size must be a positive integer" >&2; exit 2
fi
if [[ -n $CUSTOM_SEEDS ]]; then
    if [[ $NUM_SEEDS_SET -eq 1 ]]; then
        echo "Use either --num-seeds or --seeds, not both" >&2; exit 2
    fi
    if ! [[ $CUSTOM_SEEDS =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]]; then
        echo "--seeds requires comma-separated positive integers (e.g. 10,30,50)" >&2; exit 2
    fi
    IFS=, read -r -a SEEDS <<< "$CUSTOM_SEEDS"
else
    if ! [[ $NUM_SEEDS =~ ^[1-5]$ ]]; then
        echo "NUM_SEEDS must be between 1 and 5" >&2; exit 2
    fi
    SEEDS=("${DEFAULT_SEEDS[@]:0:$NUM_SEEDS}")
fi
seen=" "
for seed in "${SEEDS[@]}"; do
    if [[ $seen == *" $seed "* ]]; then
        echo "Duplicate seed: $seed" >&2; exit 2
    fi
    seen+="$seed "
done
RESOLVE=(python ./tools/resolve_eval_model.py)
if [[ -n "$LOCAL_PATH" ]]; then RESOLVE+=(--local-path "$LOCAL_PATH"); fi
if [[ -n "$RUN_NAME" ]]; then RESOLVE+=(--run-name "$RUN_NAME"); fi
if [[ "$LATEST" -eq 1 ]]; then RESOLVE+=(--latest); fi
if [[ -n "$HF_REPO_ID" ]]; then RESOLVE+=(--hf-repo-id "$HF_REPO_ID"); fi
if [[ -n "$HF_FOLDER" ]]; then RESOLVE+=(--hf-folder "$HF_FOLDER"); fi
if [[ -n "$HF_REVISION" ]]; then RESOLVE+=(--hf-revision "$HF_REVISION"); fi
resolved=$("${RESOLVE[@]}")
IFS=$'\t' read -r ckpt MODEL_PATH <<< "$resolved"
echo "Evaluating ${MODEL_PATH}"
echo "Result name: ${ckpt}"
echo "GPUs per evaluation: ${GPU_NUM}; seeds (${#SEEDS[@]}): ${SEEDS[*]}"
echo "Eval batch size per GPU: ${EVAL_BATCH_SIZE}"

for seed in "${SEEDS[@]}"
do
    for benchmark in dolly self_inst vicuna sinst uinst; do
        bash "./scripts/gpt2/eval/eval_main_${benchmark}.sh" ./ "$MASTER_PORT" "$GPU_NUM" "$ckpt" --model-path "$MODEL_PATH" --seed "$seed" --eval-batch-size "$EVAL_BATCH_SIZE"
    done
done

# mean / std of ROUGE-L over the seeds -> results/gpt2/eval_main/_summary/
python parse_result.py --model gpt2 --method "${ckpt}" --seeds "${SEEDS[@]}"
