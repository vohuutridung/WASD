#!/usr/bin/env bash
set -euo pipefail

# Keep the training and evaluation destinations aligned, without overwriting
# the existing legacy checkpoint when running the default GMD objective.
export DLA_OBJECTIVE=${DLA_OBJECTIVE:-gmd}
case "$DLA_OBJECTIVE" in
    gmd) DEFAULT_HF_FOLDER=gpt2-xl-to-base/v5_20epochs_gmd_amid; BETA_GEO=0 ;;
    legacy) DEFAULT_HF_FOLDER=gpt2-xl-to-base/v4_20epochs_beta2000_amid; BETA_GEO=2000.0 ;;
    *) echo "Unknown DLA objective: $DLA_OBJECTIVE" >&2; exit 2 ;;
esac
HF_FOLDER=${DLA_HF_FOLDER:-$DEFAULT_HF_FOLDER}

bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
  ./ 2012 1 "$BETA_GEO" 16 0.0001 pilot \
  --gradient-accumulation-steps 2 \
  --epochs 20 \
  --hf-repo-id vohuutridung/DLA-KD \
  --hf-folder "$HF_FOLDER"
