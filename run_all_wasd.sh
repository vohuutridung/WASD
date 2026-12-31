#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

: "${HF_TOKEN:?HF_TOKEN is not set}"
export HF_TOKEN

if [[ "${WASD_SKIP_SETUP:-0}" != 1 ]]; then
    bash scripts/gpt2/wasd/setup_0.3B.sh
    echo "Setup done!"
else
    echo "Skipping setup (WASD_SKIP_SETUP=1)"
fi

bash scripts/gpt2/wasd/train.sh
echo "WASD training and best-checkpoint upload done!"
