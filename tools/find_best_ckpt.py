"""Print the checkpoint step with the best validation ROUGE-L of a training run.

Usage: python tools/find_best_ckpt.py results/gpt2/train/<run>

New runs record exact checkpoint/validation pairs in checkpoint_metrics.jsonl.
Older runs fall back to matching numeric checkpoint directories to the last
validation ROUGE-L records in log.txt (under the original equal-interval setup).
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

ROUGE_PATTERN = re.compile(r"dev\s*\|.*?['\"]rougeL['\"]\s*:\s*([0-9]+(?:\.[0-9]+)?)")


def select_best_checkpoint(run_dir, *, verbose=True):
    """Return (step, ROUGE-L) for the best available validated checkpoint."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ValueError(f"run directory not found: {run_dir}")

    steps = sorted(int(p.name) for p in run_dir.iterdir() if p.is_dir() and p.name.isdigit())
    if not steps:
        raise ValueError(f"no checkpoint directories found in {run_dir}")

    metrics_path = run_dir / "checkpoint_metrics.jsonl"
    if metrics_path.is_file():
        scores_by_step = {}
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            score = float(entry["rougeL"])
            if math.isfinite(score) and entry["step"] in steps:
                scores_by_step[entry["step"]] = score
        candidates = sorted(scores_by_step.items())
        if not candidates:
            raise ValueError(f"no saved checkpoints with validation ROUGE-L in {metrics_path}; check save/eval intervals and --eval-gen")
    else:
        log_path = run_dir / "log.txt"
        if not log_path.is_file():
            raise ValueError(f"log.txt not found: {log_path}")

        scores = []
        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m = ROUGE_PATTERN.search(line)
                if m:
                    scores.append(float(m.group(1)))
        if len(scores) < len(steps):
            raise ValueError(f"fewer dev rougeL records ({len(scores)}) than checkpoints ({len(steps)}) in {log_path}")
        candidates = list(zip(steps, scores[-len(steps):]))

    best_step, best_score = max(candidates, key=lambda x: x[1])

    if verbose:
        for step, score in candidates:
            print(f"step {step:>8d} | dev rougeL {score:.4f}" + ("  <- best" if step == best_step else ""), file=sys.stderr)
    return best_step, best_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", help="training run directory (results/gpt2/train/<run>)")
    args = parser.parse_args()
    try:
        best_step, _ = select_best_checkpoint(args.run_dir)
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(str(exc))
    print(best_step)


if __name__ == "__main__":
    main()
