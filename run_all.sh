#!/usr/bin/env bash
set -e

export HF_TOKEN="hf_xxxxxxxxx"

bash scripts/gpt2/dlakd/setup.sh
bash scripts/gpt2/dlakd/train.sh
bash scripts/gpt2/dlakd/eval.sh

echo "All done!"