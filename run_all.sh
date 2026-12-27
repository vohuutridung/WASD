#!/usr/bin/env bash
set -e

export HF_TOKEN="hf_xxxxxxxxx"

bash scripts/gpt2/dlakd/setup_0.3B.sh
echo "Setup done!"
bash scripts/gpt2/dlakd/train.sh
echo "Train done!"
# bash scripts/gpt2/dlakd/eval.sh
# echo "Eval done!"

echo "All done!"