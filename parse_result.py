"""Aggregate ROUGE-L over the selected evaluation seeds."""
import argparse
from pathlib import Path
import re
import statistics

DEFAULT_SEEDS = [10, 20, 30, 40, 50]
METRICS = ["dolly-512", "self_inst-512", "vicuna-512", "sinst_11_-512", "uinst_11_-512"]
ROUGE_PATTERN = re.compile(r"'rougeL'\s*:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")


def main():
    parser = argparse.ArgumentParser(description="Aggregate benchmark ROUGE-L")
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS,
                        help="evaluation seeds to aggregate (default: 10 20 30 40 50)")
    args = parser.parse_args()
    if any(s <= 0 for s in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain distinct positive integers")

    # Match the save path in arguments.py for --type eval_main.
    parts = args.method.strip("/").split("/")
    prefix = "_".join(parts[:-1])
    if prefix and parts[-1].isdigit():
        name = f"{prefix}/{parts[-1]}"
        name_log = f"{prefix}#{parts[-1]}"
    else:
        name = name_log = "_".join(parts)
    if args.seeds != DEFAULT_SEEDS:
        # Do not overwrite the canonical five-seed paper summary with a pilot.
        name_log += "_seeds" + "-".join(map(str, args.seeds))
    root = Path("results") / args.model / "eval_main"
    lines = []
    print(f"{name} | seeds: {args.seeds}")
    for metric in METRICS:
        scores = []
        for seed in args.seeds:
            log_path = root / metric / name / str(seed) / "log.txt"
            if not log_path.is_file():
                raise SystemExit(f"Missing evaluation log: {log_path}")
            matches = ROUGE_PATTERN.findall(log_path.read_text(encoding="utf-8"))
            if not matches:
                raise SystemExit(f"No ROUGE-L result found in {log_path}")
            scores.append(float(matches[-1]))
        lines.append(f"{metric:<15} | {statistics.mean(scores):.2f} ({statistics.pstdev(scores):.2f}) | {scores}")

    output = root / "_summary" / f"{name_log}.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved summary: {output}")


if __name__ == "__main__":
    main()
