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

# # v7
# bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
#   ./ 2012 1 16 0.0001 v7 \
#   --gradient-accumulation-steps 2 \
#   --epochs 20 \
#   --gmd-bandwidth adaptive \
#   --gmd-num-samples 16 \
#   --gmd-sigma-scale 0.25 \
#   --hf-repo-id vohuutridung/DLA-KD \
#   --hf-folder gpt2-xl-to-base/v7_20epochs_gmd_amid_adaptive_m16_s025

# # v8
# bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
#   ./ 2012 1 16 0.0001 v8 \
#   --gradient-accumulation-steps 2 \
#   --epochs 20 \
#   --gmd-bandwidth fixed \
#   --gmd-num-samples 16 \
#   --gmd-sigma-scale 0.25 \
#   --hf-repo-id vohuutridung/DLA-KD \
#   --hf-folder gpt2-xl-to-base/v8_20epochs_gmd_amid_fixed_m16_s025

# # v9
# bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
#   ./ 2012 1 16 0.0001 v9 \
#   --gradient-accumulation-steps 2 \
#   --epochs 20 \
#   --gmd-bandwidth fixed \
#   --gmd-num-samples 16 \
#   --gmd-sigma-scale 0.375 \
#   --hf-repo-id vohuutridung/DLA-KD \
#   --hf-folder gpt2-xl-to-base/v9_20epochs_gmd_amid_fixed_m16_s0375

# v10 (modal)
bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
  ./ 2012 1 32 0.0001 v10 \
  --gradient-accumulation-steps 1 \
  --epochs 20 \
  --gmd-bandwidth fixed \
  --gmd-num-samples 16 \
  --gmd-sigma-scale 0.125 \
  --hf-repo-id vohuutridung/DLA-KD \
  --hf-folder gpt2-xl-to-base/v10_20epochs_gmd_amid_fixed_m16_s0125

# ------------------------------------------------------------

# # v1 medium
# bash scripts/gpt2/dlakd/train_0.3B_1.5B.sh \
#   ./ 2012 1 8 0.0001 v1 \
#   --gradient-accumulation-steps 4 \
#   --epochs 20 \
#   --gmd-num-samples 16 \
#   --gmd-sigma-scale 0.25 \
#   --gmd-bandwidth fixed \
#   --hf-repo-id vohuutridung/DLA-KD \
#   --hf-folder gpt2-xl-to-medium/v1_20epochs_gmd_amid_fixed_m16_s025

# # v2 medium (modal)
# bash scripts/gpt2/dlakd/train_0.3B_1.5B.sh \
#   ./ 2012 1 32 0.0001 v2 \
#   --gradient-accumulation-steps 1 \
#   --epochs 20 \
#   --gmd-num-samples 16 \
#   --gmd-sigma-scale 0.375 \
#   --gmd-bandwidth fixed \
#   --hf-repo-id vohuutridung/DLA-KD \
#   --hf-folder gpt2-xl-to-medium/v2_20epochs_gmd_amid_fixed_m16_s0375