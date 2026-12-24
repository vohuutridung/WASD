#!/usr/bin/env bash
set -e

# bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
#   ./ 2012 1 16 0.0001 pilot \
#   --gradient-accumulation-steps 2 \
#   --epochs 20 \
#   --hf-repo-id vohuutridung/DLA-KD \
#   --hf-folder gpt2-xl-to-base/v4_20epochs_beta2000_amid

# # v5
# bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
#   ./ 2012 1 16 0.0001 pilot \
#   --gradient-accumulation-steps 2 \
#   --epochs 20 \
#   --gmd-estimator chain \
#   --gmd-num-samples 8 \
#   --gmd-sigma-scale 0.25 \
#   --gmd-context-chunk-size 8 \
#   --gmd-vocab-chunk-size 0 \
#   --hf-repo-id vohuutridung/DLA-KD \
#   --hf-folder gpt2-xl-to-base/v5_20epochs_gmd_amid

# # v6
# bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
#   ./ 2012 1 16 0.0001 v6 \
#   --gradient-accumulation-steps 2 \
#   --epochs 20 \
#   --gmd-estimator chain \
#   --gmd-bandwidth adaptive \
#   --gmd-num-samples 16 \
#   --gmd-sigma-scale 0.5 \
#   --gmd-context-chunk-size 8 \
#   --gmd-vocab-chunk-size 0 \
#   --hf-repo-id vohuutridung/DLA-KD \
#   --hf-folder gpt2-xl-to-base/v6_20epochs_gmd_amid_adaptive_m16_s05

# v7: v6 with (1-s) * KL + s * GMD. Runs one training per value of s, in order.
# Tune with e.g.  GMD_INTERPS="0.25 0.5 0.75" bash scripts/gpt2/dlakd/train.sh
for GMD_INTERP in ${GMD_INTERPS:-0.5}; do
  bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
    ./ 2012 1 16 0.0001 "v7_interp${GMD_INTERP}" \
    --gradient-accumulation-steps 2 \
    --epochs 20 \
    --gmd-estimator chain \
    --gmd-interp "$GMD_INTERP" \
    --gmd-bandwidth adaptive \
    --gmd-num-samples 16 \
    --gmd-sigma-scale 0.5 \
    --gmd-context-chunk-size 8 \
    --gmd-vocab-chunk-size 0 \
    --hf-repo-id vohuutridung/DLA-KD \
    --hf-folder "gpt2-xl-to-base/v7_20epochs_gmd_amid_adaptive_m16_s05_interp${GMD_INTERP}"
done
