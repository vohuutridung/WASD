#!/usr/bin/env bash
set -e

bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
  ./ 2012 1 2000.0 16 0.0001 pilot \
  --gradient-accumulation-steps 2 \
  --epochs 20 \
  --hf-repo-id vohuutridung/DLA-KD \
  --hf-folder gpt2-xl-to-base/v4_20epochs_beta2000_amid
