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

# # v7: v6 with (1-s) * KL + s * GMD. Runs one training per value of s, in order.
# # Tune with e.g.  GMD_INTERPS="0.25 0.5 0.75" bash scripts/gpt2/dlakd/train.sh
# for GMD_INTERP in ${GMD_INTERPS:-0.5}; do
#   bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
#     ./ 2012 1 16 0.0001 "v7_interp${GMD_INTERP}" \
#     --gradient-accumulation-steps 2 \
#     --epochs 20 \
#     --gmd-estimator chain \
#     --gmd-interp "$GMD_INTERP" \
#     --gmd-bandwidth adaptive \
#     --gmd-num-samples 16 \
#     --gmd-sigma-scale 0.5 \
#     --gmd-context-chunk-size 8 \
#     --gmd-vocab-chunk-size 0 \
#     --hf-repo-id vohuutridung/DLA-KD \
#     --hf-folder "gpt2-xl-to-base/v7_20epochs_gmd_amid_adaptive_m16_s05_interp${GMD_INTERP}"
# done

# # v8: v5 (fixed bandwidth, scale 0.25) with the reverse direction KL(Q||P). It uses 16
# # samples instead of 8, as reverse gradients are noisier; the objective is unaffected.
# # One training per reverse weight, in order: 1 = reverse only, 0.5 = both directions.
# # Tune with e.g.  GMD_REVERSE_WEIGHTS="1.0 0.5" GMD_INTERP=0.5 bash scripts/gpt2/dlakd/train.sh
# GMD_INTERP=${GMD_INTERP:-1.0}
# for GMD_REVERSE_WEIGHT in ${GMD_REVERSE_WEIGHTS:-1.0}; do
#   TAG="rev${GMD_REVERSE_WEIGHT}_interp${GMD_INTERP}"
#   bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
#     ./ 2012 1 16 0.0001 "v8_${TAG}" \
#     --gradient-accumulation-steps 2 \
#     --epochs 20 \
#     --gmd-estimator chain \
#     --gmd-reverse-weight "$GMD_REVERSE_WEIGHT" \
#     --gmd-interp "$GMD_INTERP" \
#     --gmd-bandwidth fixed \
#     --gmd-num-samples 16 \
#     --gmd-sigma-scale 0.25 \
#     --gmd-context-chunk-size 8 \
#     --gmd-vocab-chunk-size 0 \
#     --hf-repo-id sonspeed/DLA-KD \
#     --hf-folder "gpt2-xl-to-base/v8_20epochs_gmd_amid_fixed_m16_s025_${TAG}"
# done

# # v10: v6 (adaptive bandwidth, scale 0.5) with the fine error up-weighted instead of
# # removed: KL(p||r) + c * E_z KL(rho_p||rho_r). One training per value of c, in order.
# # Tune with e.g.  GMD_FINE_WEIGHTS="0.5 1.0 2.0" bash scripts/gpt2/dlakd/train.sh
# for GMD_FINE_WEIGHT in ${GMD_FINE_WEIGHTS:-1.0}; do
#   bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
#     ./ 2012 1 16 0.0001 "v10_fine${GMD_FINE_WEIGHT}" \
#     --gradient-accumulation-steps 2 \
#     --epochs 20 \
#     --gmd-estimator chain \
#     --gmd-fine-weight "$GMD_FINE_WEIGHT" \
#     --gmd-bandwidth adaptive \
#     --gmd-num-samples 16 \
#     --gmd-sigma-scale 0.5 \
#     --gmd-context-chunk-size 8 \
#     --gmd-vocab-chunk-size 0 \
#     --hf-repo-id sonspeed/DLA-KD \
#     --hf-folder "gpt2-xl-to-base/v10_20epochs_gmd_fine${GMD_FINE_WEIGHT}_adaptive_m16_s05"
# done

# v11: the plain-KL run (s=0, fixed bandwidth) with a weight per token position:
# (1 + gamma * omega) * KL(p||r). omega = geo is the teacher's rejection probability of
# the token, smoothed over the DLA geometry. The controls are token (the same without
# geometry) and kl (size of the KL only). gamma = 0 is the plain KL.
# One training per mode, in order. Run the controls with e.g.
#   KL_WEIGHTS="token kl" bash scripts/gpt2/dlakd/train.sh
KL_WEIGHT_GAMMA=${KL_WEIGHT_GAMMA:-2.0}
for KL_WEIGHT in ${KL_WEIGHTS:-geo}; do
  TAG="${KL_WEIGHT}_gamma${KL_WEIGHT_GAMMA}"
  bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
    ./ 2012 1 16 0.0001 "v11_wkl_${TAG}" \
    --gradient-accumulation-steps 2 \
    --epochs 20 \
    --gmd-estimator chain \
    --gmd-interp 0 \
    --gmd-kl-weight "$KL_WEIGHT" \
    --gmd-kl-weight-gamma "$KL_WEIGHT_GAMMA" \
    --gmd-kl-weight-scale 0.5 \
    --gmd-kl-weight-samples 16 \
    --gmd-bandwidth fixed \
    --gmd-num-samples 8 \
    --gmd-sigma-scale 0.25 \
    --gmd-context-chunk-size 8 \
    --gmd-vocab-chunk-size 0 \
    --hf-repo-id sonspeed/DLA-KD \
    --hf-folder "gpt2-xl-to-base/v11_20epochs_wkl_${TAG}_s05_m16"
done
