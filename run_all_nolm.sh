#!/usr/bin/env bash
set -e

export HF_TOKEN="hf_xxxxxxxxx"

bash scripts/gpt2/dlakd/setup.sh
echo "Setup done!"
bash scripts/gpt2/dlakd/train_nolm.sh
echo "Train done!"
# bash scripts/gpt2/dlakd/eval.sh
# echo "Eval done!"

echo "All done!"