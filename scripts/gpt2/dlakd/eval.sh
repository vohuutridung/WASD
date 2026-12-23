#!/usr/bin/env bash
set -e

bash scripts/gpt2/eval/run_eval.sh \
    --hf-repo-id vohuutridung/DLA-KD \
    --hf-folder gpt2-xl-to-base/v4_20epochs_beta2000_amid \
    --gpu-num 1 \
    --num-seeds 2 \
    --eval-batch-size 32
