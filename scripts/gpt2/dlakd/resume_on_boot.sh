#!/usr/bin/env bash
set -euo pipefail

LOG=/workspace/WASD/results/gpt2/train/0.3B_1.5B#dlakd/main_amid_gmd_bs8_lr0.0001_v1/resume_boot.log
mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1

echo "==== resume_on_boot $(date -u '+%Y-%m-%d %H:%M:%S UTC') ===="

if pgrep -f "finetune.py" >/dev/null 2>&1; then
    echo "finetune.py already running; skip"
    exit 0
fi

# Give the container a moment to finish GPU/runtime bring-up.
sleep 20

source /venv/main/bin/activate
for i in $(seq 1 60); do
    if python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)'; then
        echo "GPU ready after ${i} checks"
        nvidia-smi || true
        break
    fi
    echo "GPU not ready yet (${i}/60)"
    if [[ "$i" -eq 60 ]]; then
        echo "GPU still unavailable; not starting training"
        exit 1
    fi
    sleep 5
done

cd /workspace/WASD
tmux has-session -t wasd-train 2>/dev/null && tmux kill-session -t wasd-train
tmux new-session -d -s wasd-train "bash /workspace/WASD/scripts/gpt2/dlakd/resume_v1.sh"
echo "started tmux session wasd-train"
