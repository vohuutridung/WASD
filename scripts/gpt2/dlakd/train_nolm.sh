#!/usr/bin/env bash
set -euo pipefail

# v1
bash scripts/gpt2/dlakd/train_0.1B_1.5B_nolm.sh \
  ./ 2013 1 16 0.0001 v1 \
  --gradient-accumulation-steps 2 \
  --epochs 20 \
  --gmd-bandwidth adaptive \
  --gmd-num-samples 16 \
  --gmd-sigma-scale 0.25 \
  --hf-repo-id vohuutridung/DLA-KD \
  --hf-folder gpt2-xl-to-base_nolm/v1_20epochs_gmd_adaptive_m16_s025
