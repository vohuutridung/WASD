"""Resolve an evaluation source to a stable result name and local model path."""
import argparse
from contextlib import redirect_stdout
import hashlib
from pathlib import Path, PurePosixPath
import re
import sys

from find_best_ckpt import select_best_checkpoint


def stable_name(kind, source, label):
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-.")[:120]
    digest = hashlib.sha256(source.encode()).hexdigest()[:12]
    return f"{kind}-{slug}-{digest}"


def pick_run(root, run_name=None, latest=False):
    """Find validated runs; don't silently choose among ambiguous names."""
    candidates = []
    if root.is_dir():
        possible = {p.parent for pattern in ("checkpoint_metrics.jsonl", "log.txt") for p in root.rglob(pattern)}
        for run in possible:
            if run_name and run.name != run_name and not run.name.endswith("_" + run_name):
                continue
            try:
                step, score = select_best_checkpoint(run, verbose=False)
            except (ValueError, KeyError, OSError):
                continue
            metric_file = run / "checkpoint_metrics.jsonl"
            if not metric_file.is_file():
                metric_file = run / "log.txt"
            candidates.append((metric_file.stat().st_mtime_ns, run, step, score))
    if not candidates:
        raise ValueError(f"No validated local runs{' matching ' + repr(run_name) if run_name else ''} under {root}")
    candidates.sort(key=lambda item: (item[0], str(item[1])), reverse=True)
    if len(candidates) > 1 and not latest:
        choices = "\n".join(f"  {run.relative_to(root)} (best step {step}, ROUGE-L {score:.4f})"
                            for _, run, step, score in candidates)
        raise ValueError(f"Multiple validated runs match {run_name!r}:\n{choices}\nUse --latest with --run-name, or specify one exact run path.")
    return candidates[0][1]


def resolve_local(root, checkpoint=None, run_name=None, latest=False):
    root = Path(root).resolve()
    if checkpoint:
        model = Path(checkpoint).expanduser()
        if not model.is_dir():
            model = root / model
        if not model.is_dir():
            raise ValueError(f"Local checkpoint/run not found: {checkpoint}")
        model = model.resolve()
    else:
        model = pick_run(root, run_name, latest)

    # A run is not itself a model directory; choose its best saved checkpoint.
    if not model.name.isdigit() and not (model / "config.json").is_file():
        step, _ = select_best_checkpoint(model)
        model = model / str(step)
    if not model.is_dir():
        raise ValueError(f"Checkpoint directory not found: {model}")
    try:
        name = model.relative_to(root).as_posix()
    except ValueError:
        name = stable_name("local", str(model), model.name)
    return name, model


def normalize_folder(folder):
    folder = (folder or "").strip("/")
    if folder and (any(part in {"", ".", ".."} for part in folder.split("/"))
                   or any(c in folder for c in "*?[]\\\t\n\r")):
        raise ValueError(f"Invalid HF folder: {folder!r}")
    return folder


def resolve_hf(repo_id, folder=None, revision=None):
    """Download direct files from just the selected HF model folder once."""
    from huggingface_hub import HfApi, snapshot_download

    folder = normalize_folder(folder)
    api = HfApi()
    # Pin the snapshot to the resolved commit so every benchmark and worker
    # uses identical weights, even if a branch is updated mid-evaluation.
    info = api.model_info(repo_id=repo_id, revision=revision)
    commit = info.sha
    if not commit:
        raise ValueError(f"Unable to resolve HF revision for {repo_id}")
    parent = PurePosixPath(folder or ".")
    files = [entry.rfilename for entry in (info.siblings or [])
             if PurePosixPath(entry.rfilename).parent == parent]
    prefix = f"{folder}/" if folder else ""
    if prefix + "config.json" not in files or not any(
        PurePosixPath(name).name.startswith(("model", "pytorch_model"))
        and PurePosixPath(name).suffix in {".bin", ".safetensors"} for name in files
    ):
        raise ValueError(f"HF model config/weights not found in {repo_id}/{folder or '(root)'} at {commit}")
    snapshot = Path(snapshot_download(repo_id=repo_id, repo_type="model", revision=commit,
                                      allow_patterns=files))
    model = snapshot / folder
    if not (model / "config.json").is_file():
        raise ValueError(f"HF model download incomplete: {model}")
    # Include both the folder and pinned revision in the result identity.
    identity = f"{repo_id}/{folder}@{commit}"
    name = stable_name("hf", identity, f"{repo_id}-{folder or 'root'}-{commit[:12]}")
    print(f"HF source: {identity}", file=sys.stderr)
    return name, model.resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", default="results/gpt2/train")
    parser.add_argument("--local-path")
    parser.add_argument("--run-name")
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--hf-repo-id")
    parser.add_argument("--hf-folder")
    parser.add_argument("--hf-revision")
    args = parser.parse_args()
    local_selected = bool(args.local_path or args.run_name or args.latest)
    if args.hf_repo_id and local_selected:
        parser.error("select either an HF source or a local source, not both")
    if not args.hf_repo_id and (args.hf_folder is not None or args.hf_revision is not None):
        parser.error("--hf-folder and --hf-revision require --hf-repo-id")
    if args.local_path and (args.run_name or args.latest):
        parser.error("explicit local path cannot be combined with --run-name or --latest")
    if not args.hf_repo_id and not local_selected:
        parser.error("provide a checkpoint/run path, --run-name, --latest, or --hf-repo-id")
    try:
        if args.hf_repo_id:
            # Stdout is a machine-readable name/path pair for the Bash runner.
            with redirect_stdout(sys.stderr):
                name, model = resolve_hf(args.hf_repo_id, args.hf_folder, args.hf_revision)
        else:
            name, model = resolve_local(args.train_root, args.local_path, args.run_name, args.latest)
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(str(exc))
    if any(c in str(model) or c in name for c in "\t\n\r"):
        sys.exit("Evaluation path/name cannot contain tabs or line breaks")
    print(f"{name}\t{model}")


if __name__ == "__main__":
    main()
