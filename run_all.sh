#!/usr/bin/env bash
set -e

# Use an exported HF_TOKEN or an existing Hugging Face login.
# Do not overwrite credentials with a placeholder.

bash scripts/gpt2/dlakd/setup.sh
echo "Setup done!"
bash scripts/gpt2/dlakd/train.sh
echo "Train done!"
bash scripts/gpt2/dlakd/eval.sh
echo "Eval done!"

echo "All done!"