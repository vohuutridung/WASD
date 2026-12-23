#!/usr/bin/env bash
set -euo pipefail

# BASE_PATH MASTER_PORT GPU_NUM BETA_GEO BATCH_SIZE LR SAVE_NAME [extra flags...]
# BETA_GEO is retained for legacy compatibility; GMD ignores it.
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
OBJECTIVE=${DLA_OBJECTIVE:-gmd}
GMD_ESTIMATOR=chain
GMD_SIGMA=auto
GMD_SIGMA_SCALE=0.25
GMD_NUM_SAMPLES=8

# Launcher-only options: upload once, after all torchrun workers finish.
# HF authentication is handled by huggingface_hub (HF_TOKEN or cached login).
HF_REPO_ID=""
HF_PATH_IN_REPO=""
HF_PUBLIC=1
HF_VISIBILITY_SET=0
TRAIN_EXTRA=()
if (( $# > 7 )); then
    shift 7
    while (( $# > 0 )); do
        case "$1" in
            --hf-repo-id) HF_REPO_ID=${2:?"--hf-repo-id requires username/model"}; shift 2 ;;
            --hf-folder|--hf-path-in-repo) HF_PATH_IN_REPO=${2:?"--hf-folder requires a subfolder"}; shift 2 ;;
            --hf-public) HF_PUBLIC=1; HF_VISIBILITY_SET=1; shift ;;
            --hf-private) HF_PUBLIC=0; HF_VISIBILITY_SET=1; shift ;;
            --save) SAVE_PATH=${2:?"--save requires a directory"}; shift 2 ;;
            --save=*) SAVE_PATH=${1#--save=}; shift ;;
            --dla-objective) OBJECTIVE=${2:?"--dla-objective requires gmd or legacy"}; shift 2 ;;
            --dla-objective=*) OBJECTIVE=${1#--dla-objective=}; shift ;;
            --gmd-estimator|--gmd-sigma|--gmd-sigma-scale|--gmd-num-samples)
                case "$1" in
                    --gmd-estimator) GMD_ESTIMATOR=${2:?"missing estimator"} ;;
                    --gmd-sigma) GMD_SIGMA=${2:?"missing sigma"} ;;
                    --gmd-sigma-scale) GMD_SIGMA_SCALE=${2:?"missing sigma scale"} ;;
                    --gmd-num-samples) GMD_NUM_SAMPLES=${2:?"missing sample count"} ;;
                esac
                TRAIN_EXTRA+=("$1" "$2"); shift 2 ;;
            --gmd-estimator=*) GMD_ESTIMATOR=${1#*=}; TRAIN_EXTRA+=("$1"); shift ;;
            --gmd-sigma=*) GMD_SIGMA=${1#*=}; TRAIN_EXTRA+=("$1"); shift ;;
            --gmd-sigma-scale=*) GMD_SIGMA_SCALE=${1#*=}; TRAIN_EXTRA+=("$1"); shift ;;
            --gmd-num-samples=*) GMD_NUM_SAMPLES=${1#*=}; TRAIN_EXTRA+=("$1"); shift ;;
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
        SIGMA_TAG="${GMD_SIGMA}"
        if [[ "$GMD_SIGMA" == auto ]]; then SIGMA_TAG="auto${GMD_SIGMA_SCALE}"; fi
        OBJECTIVE_TAG="gmd_${GMD_ESTIMATOR}_sigma${SIGMA_TAG}_m${GMD_NUM_SAMPLES}"
        ;;
    legacy) OBJECTIVE_TAG="beta${BETA_GEO}" ;;
    *) echo "Unknown DLA objective: $OBJECTIVE (expected gmd or legacy)" >&2; exit 2 ;;
esac
if [[ -z "$SAVE_PATH" ]]; then
    SAVE_PATH="${BASE_PATH}/results/gpt2/train/0.1B_1.5B#dlakd/${RUN_PREFIX}_${OBJECTIVE_TAG}_bs${BATCH_SIZE}_lr${LR}_${SAVE_NAME}"
fi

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
    --dla-objective "$OBJECTIVE" --dla-geo-weight "$BETA_GEO" --dla-eps 1e-8 --dla-chunk-size 128 --student-temp 2.0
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
