#!/bin/bash
set -euo pipefail
# Usage (from the repository root):
#   bash ./scripts/gpt2/eval/run_eval.sh <checkpoint> [MASTER_PORT] [GPU_NUM] [NUM_SEEDS]
#   bash ./scripts/gpt2/eval/run_eval.sh <checkpoint> --gpu-num 2 --num-seeds 3
#   bash ./scripts/gpt2/eval/run_eval.sh <checkpoint> --gpu-num 2 --seeds 10,30,50
#
# <checkpoint> is either a checkpoint directory  results/gpt2/train/<run>/<step>
# or a training run directory                     results/gpt2/train/<run>
# (the step with the best validation ROUGE-L in <run>/log.txt is selected).
# Absolute paths and paths with or without the "results/gpt2/train/" prefix are accepted.

usage() {
    echo "Usage: $0 <checkpoint> [MASTER_PORT] [GPU_NUM] [NUM_SEEDS]"
    echo "Options: --master-port PORT --gpu-num NUM --num-seeds N (1-5) --seeds SEED,SEED,..."
}

if [[ $# -eq 0 || $1 == --help || $1 == -h ]]; then
    usage
    exit 0
fi
ckpt=$1
shift

MASTER_PORT=29500
GPU_NUM=1
NUM_SEEDS=5
DEFAULT_SEEDS=(10 20 30 40 50)
CUSTOM_SEEDS=""
NUM_SEEDS_SET=0

# Keep the original positional interface, while accepting named options.
if [[ $# -gt 0 && $1 != --* ]]; then MASTER_PORT=$1; shift; fi
if [[ $# -gt 0 && $1 != --* ]]; then GPU_NUM=$1; shift; fi
if [[ $# -gt 0 && $1 != --* ]]; then NUM_SEEDS=$1; NUM_SEEDS_SET=1; shift; fi
while [[ $# -gt 0 ]]; do
    case "$1" in
        --master-port) MASTER_PORT=${2:?"--master-port requires a value"}; shift 2 ;;
        --gpu-num) GPU_NUM=${2:?"--gpu-num requires a value"}; shift 2 ;;
        --num-seeds) NUM_SEEDS=${2:?"--num-seeds requires a value"}; NUM_SEEDS_SET=1; shift 2 ;;
        --seeds) CUSTOM_SEEDS=${2:?"--seeds requires comma-separated seeds"}; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if ! [[ $GPU_NUM =~ ^[1-9][0-9]*$ ]]; then
    echo "GPU_NUM must be a positive integer" >&2; exit 2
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
TRAIN_ROOT="results/gpt2/train"

# normalize to a path relative to results/gpt2/train/
ckpt=${ckpt%/}
case "${ckpt}" in
    *"${TRAIN_ROOT}/"*) ckpt=${ckpt#*"${TRAIN_ROOT}/"} ;;
esac

# a run directory: pick the checkpoint with the best validation ROUGE-L
if [[ ! "$(basename "${ckpt}")" =~ ^[0-9]+$ ]]; then
    step=$(python ./tools/find_best_ckpt.py "${TRAIN_ROOT}/${ckpt}") || exit 1
    ckpt="${ckpt}/${step}"
fi

if [ ! -d "${TRAIN_ROOT}/${ckpt}" ]; then
    echo "checkpoint not found: ${TRAIN_ROOT}/${ckpt}"
    exit 1
fi
echo "Evaluating ${TRAIN_ROOT}/${ckpt}"
echo "GPUs per evaluation: ${GPU_NUM}; seeds (${#SEEDS[@]}): ${SEEDS[*]}"

for seed in "${SEEDS[@]}"
do
    for benchmark in dolly self_inst vicuna sinst uinst; do
        bash "./scripts/gpt2/eval/eval_main_${benchmark}.sh" ./ "$MASTER_PORT" "$GPU_NUM" "$ckpt" --seed "$seed" --eval-batch-size 16
    done
done

# mean / std of ROUGE-L over the seeds -> results/gpt2/eval_main/_summary/
python parse_result.py --model gpt2 --method "${ckpt}" --seeds "${SEEDS[@]}"
