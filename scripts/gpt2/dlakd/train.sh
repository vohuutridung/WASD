#!/usr/bin/env bash
set -e

# bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
#   ./ 2012 1 16 0.0001 pilot \
#   --gradient-accumulation-steps 2 \
#   --epochs 20 \
#   --hf-repo-id vohuutridung/DLA-KD \
#   --hf-folder gpt2-xl-to-base/v4_20epochs_beta2000_amid

bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
  ./ 2012 1 16 0.0001 pilot \
  --gradient-accumulation-steps 2 \
  --epochs 20 \
  --gmd-estimator chain \
  --gmd-num-samples 8 \
  --gmd-sigma-scale 0.25 \
  --gmd-context-chunk-size 8 \
  --gmd-vocab-chunk-size 0 \
  --hf-repo-id vohuutridung/DLA-KD \
  --hf-folder gpt2-xl-to-base/v5_20epochs_gmd_amid