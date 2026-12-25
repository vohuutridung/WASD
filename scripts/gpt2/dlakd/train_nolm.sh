#!/usr/bin/env bash
set -euo pipefail

# v1
bash scripts/gpt2/dlakd/train_0.1B_1.5B_nolm.sh \
  ./ 2013 1 16 0.0001 v1 \
  --gradient-accumulation-steps 2 \
  --epochs 20 \
  --gmd-estimator chain \
  --gmd-bandwidth fixed \
  --gmd-num-samples 8 \
  --gmd-sigma-scale 0.25 \
  --gmd-context-chunk-size 8 \
  --gmd-vocab-chunk-size 0 \
  --hf-repo-id vohuutridung/DLA-KD \
  --hf-folder gpt2-xl-to-base_nolm/v1_20epochs_gmd
