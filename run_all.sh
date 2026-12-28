#!/usr/bin/env bash
set -e

: "${HF_TOKEN:?HF_TOKEN is not set}"
export HF_TOKEN

if [[ -n "${DLAKD_MODAL_SETUP_MARKER:-}" && -f "$DLAKD_MODAL_SETUP_MARKER" ]]; then
    echo "Reusing setup from Modal Volume"
else
    bash scripts/gpt2/dlakd/setup_0.3B.sh
    if [[ -n "${DLAKD_MODAL_SETUP_MARKER:-}" ]]; then
        python3 modal_commit.py
        touch "$DLAKD_MODAL_SETUP_MARKER"
        python3 modal_commit.py
    fi
fi
echo "Setup done!"
bash scripts/gpt2/dlakd/train.sh
echo "Train done!"
# bash scripts/gpt2/dlakd/eval.sh
# echo "Eval done!"

echo "All done!"