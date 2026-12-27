#!/usr/bin/env bash
set -euo pipefail

# BASE_PATH MASTER_PORT GPU_NUM BATCH_SIZE LR SAVE_NAME [extra flags...]
# For legacy loss only: --dla-objective legacy --dla-geo-weight BETA_GEO
# GPT-2 XL -> GPT-2 Medium: v8 recipe (24.03 on the 0.1B student).
# Match the WASD medium SFT initialization and effective training batch size.
BASE_PATH=${1:-./}
MASTER_PORT=${2:-2014}
GPUS_PER_NODE=${3:-1}
BATCH_SIZE=${4:-16}
LR=${5:-0.0001}
SAVE_NAME=${6:-dlakd}

if ! [[ "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || { (( $# > 6 )) && [[ "$7" != --* ]]; }; then
    echo "Usage: $0 BASE_PATH MASTER_PORT GPU_NUM BATCH_SIZE LR SAVE_NAME [extra flags...]" >&2
    echo "The positional BETA_GEO argument was removed. For legacy use --dla-objective legacy --dla-geo-weight BETA." >&2
    exit 2
fi

SETTING=${DLA_SETTING:-main}
CKPT_NAME=gpt2-medium
TEACHER_CKPT="${BASE_PATH}/results/gpt2/train/sft/gpt2-xlarge/"
DATA_DIR="${BASE_PATH}/processed_data/dolly/full/gpt2/"
case "$SETTING" in
    main)
        CKPT="${BASE_PATH}/results/gpt2/train/init/${CKPT_NAME}"
        RUN_PREFIX=main_amid
        SETTING_ARGS=(
            --type adaptive-amid-dlakd
            --amid-alpha -5 --amid-lam 0.5 --amid-div-order pr
            --lm-data-dir "${BASE_PATH}/processed_data/openwebtext/gpt2/512/10M/"
            --student-gen --gen-num-beams 1 --gen-top-p 1.0
            --init-threshold 0.0 --loss-eps 0.1 --capacity 1000
        )
        ;;
    nolm)
        CKPT="${BASE_PATH}/checkpoints/${CKPT_NAME}"
        RUN_PREFIX=nolm
        SETTING_ARGS=(--type dlakd)
        ;;
    *) echo "Unknown DLA_SETTING: $SETTING (expected main or nolm)" >&2; exit 2 ;;
esac

SAVE_PATH=""
OBJECTIVE=gmd
LEGACY_BETA=1.0
LEGACY_FLAG=""

# Launcher-only options: upload once, after all torchrun workers finish.
# HF authentication is handled by huggingface_hub (HF_TOKEN or cached login).
HF_REPO_ID=""
HF_PATH_IN_REPO=""
HF_PUBLIC=1
HF_VISIBILITY_SET=0
TRAIN_EXTRA=()
if (( $# > 6 )); then
    shift 6
    while (( $# > 0 )); do
        case "$1" in
            --hf-repo-id) HF_REPO_ID=${2:?"--hf-repo-id requires username/model"}; shift 2 ;;
            --hf-folder|--hf-path-in-repo) HF_PATH_IN_REPO=${2:?"--hf-folder requires a subfolder"}; shift 2 ;;
            --hf-public) HF_PUBLIC=1; HF_VISIBILITY_SET=1; shift ;;
            --hf-private) HF_PUBLIC=0; HF_VISIBILITY_SET=1; shift ;;
            --save) SAVE_PATH=${2:?"--save requires a directory"}; shift 2 ;;
            --save=*) SAVE_PATH=${1#--save=}; shift ;;
            --dla-objective) OBJECTIVE=${2:?"--dla-objective requires gmd or legacy"}; TRAIN_EXTRA+=("$1" "$2"); shift 2 ;;
            --dla-objective=*) OBJECTIVE=${1#*=}; TRAIN_EXTRA+=("$1"); shift ;;
            --dla-geo-weight) LEGACY_BETA=${2:?"--dla-geo-weight requires beta"}; LEGACY_FLAG="$1"; TRAIN_EXTRA+=("$1" "$2"); shift 2 ;;
            --dla-geo-weight=*) LEGACY_BETA=${1#*=}; LEGACY_FLAG="--dla-geo-weight"; TRAIN_EXTRA+=("$1"); shift ;;
            --dla-chunk-size) LEGACY_FLAG="$1"; TRAIN_EXTRA+=("$1" "${2:?"--dla-chunk-size requires a size"}"); shift 2 ;;
            --dla-chunk-size=*) LEGACY_FLAG="--dla-chunk-size"; TRAIN_EXTRA+=("$1"); shift ;;
            *) TRAIN_EXTRA+=("$1"); shift ;;
        esac
    done
fi
if [[ -n "$HF_REPO_ID" ]]; then
    if ! [[ "$HF_REPO_ID" =~ ^[^/[:space:]]+/[^/[:space:]]+$ ]]; then
        echo "--hf-repo-id must be username/model or organization/model" >&2
        exit 2
    fi
elif [[ -n "$HF_PATH_IN_REPO" || "$HF_VISIBILITY_SET" -eq 1 ]]; then
    echo "--hf-folder, --hf-public and --hf-private require --hf-repo-id" >&2
    exit 2
fi

case "$OBJECTIVE" in
    gmd)
        if [[ -n "$LEGACY_FLAG" ]]; then
            echo "$LEGACY_FLAG is legacy-only; use --dla-objective legacy, or remove the flag for GMD." >&2
            exit 2
        fi
        OBJECTIVE_TAG=gmd
        ;;
    legacy) OBJECTIVE_TAG="beta${LEGACY_BETA}" ;;
    *) echo "Unknown DLA objective: $OBJECTIVE (expected gmd or legacy)" >&2; exit 2 ;;
esac
if [[ -z "$SAVE_PATH" ]]; then
    SAVE_PATH="${BASE_PATH}/results/gpt2/train/0.3B_1.5B#dlakd/${RUN_PREFIX}_${OBJECTIVE_TAG}_bs${BATCH_SIZE}_lr${LR}_${SAVE_NAME}"
fi

OPTS=(
    --base-path "$BASE_PATH" --model-path "$CKPT" --ckpt-name "$CKPT_NAME"
    --teacher-model-path "$TEACHER_CKPT" --teacher-ckpt-name xlarge-sft
    --teacher-model-fp16 --n-gpu "$GPUS_PER_NODE"
    --data-dir "$DATA_DIR" --num-workers 4 --dev-num 1000
    --lr "$LR" --batch-size "$BATCH_SIZE" --eval-batch-size 32
    --gradient-accumulation-steps 2 --warmup-iters 0 --lr-decay-style cosine
    --weight-decay 1e-2 --clip-grad 1.0 --epochs 20 --kd-ratio 1.0
    --max-length 512 --max-prompt-length 256
    --do-train --do-valid --eval-gen --save-interval -1 --eval-interval -1
    --log-interval 4 --mid-log-num -1 --save "$SAVE_PATH" --seed 10
    --deepspeed --deepspeed_config "${BASE_PATH}/configs/deepspeed/ds_config_zero1_bf16.json"
    --do-sample --top-k 0 --top-p 1.0 --temperature 1.0
    --dla-eps 1e-8 --student-temp 2.0
    "${SETTING_ARGS[@]}"
)

# Explicit CLI flags below may override these defaults.
if [[ "$OBJECTIVE" == "gmd" ]]; then
    OPTS+=(
        --gmd-estimator chain --gmd-bandwidth fixed
        --gmd-num-samples 16 --gmd-sigma-scale 0.25
        --gmd-context-chunk-size 8 --gmd-vocab-chunk-size 0
    )
fi

export NCCL_DEBUG=""
export WANDB_DISABLED=True
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONPATH="$BASE_PATH"
export CODE_BASE=HF

mkdir -p "$SAVE_PATH"
CMD=(torchrun --nproc_per_node "$GPUS_PER_NODE" --nnodes 1 --node_rank 0
     --master_addr localhost --master_port "$MASTER_PORT" "${BASE_PATH}/finetune.py"
     "${OPTS[@]}")
if [[ ${TRAIN_EXTRA[0]+set} == set ]]; then
    CMD+=("${TRAIN_EXTRA[@]}")
fi
printf '%q ' "${CMD[@]}"; printf '\n'
"${CMD[@]}"

if [[ -n "$HF_REPO_ID" ]]; then
    # set -e prevents publication if training fails. Run outside torchrun so
    # that even a multi-GPU run performs exactly one upload.
    UPLOAD=(python "${BASE_PATH}/tools/upload_best_ckpt.py" "$SAVE_PATH" --repo-id "$HF_REPO_ID")
    if [[ -n "$HF_PATH_IN_REPO" ]]; then UPLOAD+=(--path-in-repo "$HF_PATH_IN_REPO"); fi
    if [[ "$HF_PUBLIC" -eq 0 ]]; then UPLOAD+=(--private); fi
    if ! "${UPLOAD[@]}"; then
        echo "Training completed, but HF upload failed. Local checkpoints were kept. Retry without retraining:" >&2
        printf '%q ' "${UPLOAD[@]}" >&2; printf '\n' >&2
        exit 1
    fi
fi
