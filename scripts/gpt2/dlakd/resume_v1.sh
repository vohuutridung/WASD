#!/usr/bin/env bash
set -euo pipefail

BASE_PATH=${1:-/workspace/WASD}
RUN_DIR="${BASE_PATH}/results/gpt2/train/0.3B_1.5B#dlakd/main_amid_gmd_bs8_lr0.0001_v1"
CKPT_STEP=${2:-5355}
CKPT_DIR="${RUN_DIR}/${CKPT_STEP}"
LOG_FILE="${RUN_DIR}/resume_${CKPT_STEP}.log"

if [[ ! -f "${CKPT_DIR}/config.json" ]]; then
    echo "Missing checkpoint: ${CKPT_DIR}" >&2
    exit 1
fi

if [[ -f /workspace/WASD/run_all.sh ]]; then
    # Reuse the existing launcher token without printing it.
    HF_TOKEN_LINE=$(grep -E '^export HF_TOKEN=' /workspace/WASD/run_all.sh || true)
    if [[ -n "${HF_TOKEN_LINE}" ]]; then
        eval "${HF_TOKEN_LINE}"
    fi
fi

source /venv/main/bin/activate
cd "${BASE_PATH}"

echo "Waiting for GPU..."
for i in $(seq 1 60); do
    if python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)'; then
        nvidia-smi -L || true
        break
    fi
    if [[ "$i" -eq 60 ]]; then
        echo "GPU is still unavailable; aborting resume." >&2
        exit 1
    fi
    sleep 5
done

echo "Resuming from ${CKPT_DIR} at $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
# Keep the original recipe, but load the last saved student weights and
# continue the cosine schedule / adaptive threshold from step 5355.
bash scripts/gpt2/dlakd/train_0.3B_1.5B.sh \
  ./ 2012 1 8 0.0001 v1 \
  --gradient-accumulation-steps 4 \
  --epochs 20 \
  --gmd-num-samples 16 \
  --gmd-sigma-scale 0.25 \
  --gmd-bandwidth fixed \
  --gmd-sigma 0.0094193574 \
  --model-path "${CKPT_DIR}" \
  --resume-step "${CKPT_STEP}" \
  --init-threshold 0.5 \
  --resume-prev-avg-loss 7.87109375 \
  --hf-repo-id vohuutridung/DLA-KD \
  --hf-folder gpt2-xl-to-medium/v1_20epochs_gmd_amid_fixed_m16_s025 \
  2>&1 | tee -a "${LOG_FILE}"
