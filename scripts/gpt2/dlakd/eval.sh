#!/usr/bin/env bash
set -euo pipefail

# Keep the training and evaluation destinations aligned, without overwriting
# the existing legacy checkpoint when running the default GMD objective.
export DLA_OBJECTIVE=${DLA_OBJECTIVE:-gmd}
case "$DLA_OBJECTIVE" in
    gmd) DEFAULT_HF_FOLDER=gpt2-xl-to-base/v5_20epochs_gmd_amid ;;
    legacy) DEFAULT_HF_FOLDER=gpt2-xl-to-base/v4_20epochs_beta2000_amid ;;
    *) echo "Unknown DLA objective: $DLA_OBJECTIVE" >&2; exit 2 ;;
esac
HF_FOLDER=${DLA_HF_FOLDER:-$DEFAULT_HF_FOLDER}

bash scripts/gpt2/eval/run_eval.sh \
    --hf-repo-id vohuutridung/DLA-KD \
    --hf-folder "$HF_FOLDER" \
    --gpu-num 1 \
    --num-seeds 2 \
    --eval-batch-size 32
