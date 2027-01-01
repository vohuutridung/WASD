#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

MODEL_SIZE=${1:-0.3B}
if [[ $# -gt 1 || ( "$MODEL_SIZE" != 0.1B && "$MODEL_SIZE" != 0.3B ) ]]; then
    echo "Usage: bash run_all_wasd.sh [0.1B|0.3B]" >&2
    exit 2
fi

: "${HF_TOKEN:?HF_TOKEN is not set}"
export HF_TOKEN

if [[ -n "${DLAKD_MODAL_SETUP_MARKER:-}" && -f "$DLAKD_MODAL_SETUP_MARKER" ]]; then
    echo "Reusing WASD setup from Modal Volume"
elif [[ "${WASD_SKIP_SETUP:-0}" != 1 ]]; then
    bash "scripts/gpt2/wasd/setup_${MODEL_SIZE}.sh"
    if [[ -n "${DLAKD_MODAL_SETUP_MARKER:-}" ]]; then
        python3 modal_commit.py
        touch "$DLAKD_MODAL_SETUP_MARKER"
        python3 modal_commit.py
    fi
    echo "Setup done!"
else
    echo "Skipping setup (WASD_SKIP_SETUP=1)"
fi

bash scripts/gpt2/wasd/train.sh "$MODEL_SIZE"
echo "WASD training and best-checkpoint upload done!"
