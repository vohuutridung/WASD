"""Upload the best validated checkpoint and analysis logs to a HF model repository.

Uses HF_TOKEN or the existing Hugging Face login. Can be rerun independently
of training if the network/authentication fails at the end of a run.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

from find_best_ckpt import select_best_checkpoint


# Only publish the explicitly selected run artifacts, not the whole training
# directory (which contains other checkpoints and potentially generated data).
ANALYSIS_FILES = ("dla_metrics.jsonl", "checkpoint_metrics.jsonl", "log.txt", "args.json")


def attach_analysis_files(run_dir, checkpoint, step, score):
    """Copy full-run diagnostics alongside the selected model before upload."""
    included = []
    missing = []
    for name in ANALYSIS_FILES:
        source = run_dir / name
        if source.is_file():
            shutil.copy2(source, checkpoint / name)
            included.append(name)
        else:
            # Older runs may not have the structured logging files. Never
            # construct synthetic diagnostics just to fill missing artifacts.
            missing.append(name)
            print(f"Analysis file not found, skipping: {source}", file=sys.stderr)
    metadata = {
        "best_step": step,
        "validation_rougeL": score,
        "analysis_scope": "full_training_run",
        "analysis_files": included,
        "missing_analysis_files": missing,
    }
    (checkpoint / "best_checkpoint.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Including analysis files: " + ", ".join([*included, "best_checkpoint.json"]), flush=True)
    return missing


def upload_best_checkpoint(run_dir, repo_id, path_in_repo=None, public=True):
    from huggingface_hub import HfApi

    run_dir = Path(run_dir)
    step, score = select_best_checkpoint(run_dir)
    checkpoint = run_dir / str(step)
    if not (checkpoint / "config.json").is_file() or not any(
        p.is_file() and (p.name.startswith("pytorch_model") or p.name.startswith("model"))
        and p.suffix in {".bin", ".safetensors"} for p in checkpoint.iterdir()
    ):
        raise ValueError(f"checkpoint has no model config or weights: {checkpoint}")

    missing = attach_analysis_files(run_dir, checkpoint, step, score)
    print(f"Uploading checkpoint {checkpoint} (validation ROUGE-L={score:.4f}) to {repo_id}", flush=True)
    api = HfApi()
    # Public by default for newly created repos. Existing repo visibility is
    # not changed. Authentication comes from HF_TOKEN or the local HF login.
    api.create_repo(repo_id=repo_id, repo_type="model", private=not public, exist_ok=True)
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(checkpoint),
        path_in_repo=path_in_repo,
        # If a local checkpoint was previously packaged, do not re-publish an
        # outdated diagnostic copy when its source no longer exists.
        ignore_patterns=missing or None,
        commit_message=f"Upload best checkpoint step {step} and training logs (validation ROUGE-L {score:.4f})",
    )
    print(f"Upload complete: https://huggingface.co/{repo_id}")
    print(f"Commit: {commit}")
    return step, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--repo-id", required=True, help="Hugging Face model repo, e.g. username/model-name")
    parser.add_argument("--hf-folder", "--path-in-repo", dest="path_in_repo",
                        help="optional subfolder instead of repository root (e.g. dlakd/beta2)")
    visibility = parser.add_mutually_exclusive_group()
    visibility.add_argument("--public", dest="public", action="store_true", help="create a public repository (default)")
    visibility.add_argument("--private", "--hf-private", dest="public", action="store_false", help="create a private repository")
    parser.set_defaults(public=True)
    args = parser.parse_args()
    upload_best_checkpoint(args.run_dir, args.repo_id, args.path_in_repo, args.public)


if __name__ == "__main__":
    main()
