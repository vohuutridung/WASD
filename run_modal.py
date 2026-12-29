import json
import os
from pathlib import Path
import re
import subprocess
from uuid import uuid4
from typing import Optional

import modal

# ==================== CONFIG ====================

APP_NAME = "dlakd"
PYTHON_VERSION = "3.11"

# GPU = "A100-80GB"
GPU = "L40S"
CPU = 4
RAM_GB = 16
TIMEOUT_HOURS = 24
MAX_RETRIES = 10
RESUME_SAVE_INTERVAL = 50  # optimizer steps (independent of HF/eval interval)

REPO_URL = "https://github.com/vohuutridung/WASD.git"
BRANCH = "dlakd"
REPO_DIR = "/root/WASD"

SCRIPT = "run_all.sh"
SCRIPT_ARGS = []

VOLUME_NAME = "dlakd-storage-v2"
VOLUME_PATH = "/storage"

# ==================== MODAL ====================

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python=PYTHON_VERSION)
    .entrypoint([])
    .apt_install("git", "wget", "curl")
    .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install_from_requirements("requirements.txt")
)


def _atomic_write(path, value):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


@app.function(
    image=image,
    gpu=GPU,
    cpu=CPU,
    memory=RAM_GB * 1024,
    timeout=TIMEOUT_HOURS * 3600,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={VOLUME_PATH: volume},
    retries=modal.Retries(initial_delay=0.0, max_retries=MAX_RETRIES),
    single_use_containers=True,
)
def run(run_id: str, resume_save_interval: Optional[int] = None):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run_id):
        raise ValueError("run-id must contain only letters, digits, hyphens or underscores")
    root = Path(VOLUME_PATH) / "runs" / run_id
    root.mkdir(parents=True, exist_ok=True)
    metadata_path = root / "run.json"
    config = {"repo": REPO_URL, "branch": BRANCH, "script": SCRIPT,
              "script_args": SCRIPT_ARGS, "gpu": GPU, "python": PYTHON_VERSION}
    previous = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    if resume_save_interval is not None and resume_save_interval <= 0:
        raise ValueError("resume-save-interval must be positive")
    if previous is None:
        interval = RESUME_SAVE_INTERVAL if resume_save_interval is None else resume_save_interval
    else:
        saved_interval = previous["config"].get("resume_save_interval")
        if saved_interval is None and resume_save_interval is not None:
            raise ValueError("Existing run is pinned to the old checkpoint cadence; choose a new run-id")
        interval = saved_interval if resume_save_interval is None else resume_save_interval
    # Old runs retain their original metadata/recipe and checkpoint cadence.
    if interval is not None:
        if interval <= 0:
            raise ValueError("resume-save-interval must be positive")
        config["resume_save_interval"] = interval
    if previous and previous["config"] != config:
        raise ValueError("Run configuration changed: choose a new run-id")
    if (root / "finished").is_file():
        if previous is None:
            raise RuntimeError("Completed run has no metadata")
        print(f"Run {run_id} already finished", flush=True)
        return

    subprocess.run(["git", "clone", "-b", BRANCH, REPO_URL, REPO_DIR], check=True)
    if previous:
        # Retries must train with the same code, even if the branch moves.
        subprocess.run(["git", "checkout", "--detach", previous["revision"]], cwd=REPO_DIR, check=True)
    if not all((Path(REPO_DIR) / name).is_file() for name in ("training_resume.py", "modal_commit.py")):
        raise RuntimeError("Remote repo lacks the resume implementation; commit and push the updated branch first")
    if interval is not None and "--resume-save-interval" not in (Path(REPO_DIR) / "arguments.py").read_text():
        raise RuntimeError("Remote repo lacks the configurable resume interval; commit and push the updated branch first")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, text=True).strip()
    if previous is None:
        _atomic_write(metadata_path, json.dumps({"config": config, "revision": revision}, indent=2))
        volume.commit()
    print(f"Run ID: {run_id} | revision: {revision}", flush=True)

    # Preserve the existing relative paths in every WASD script. Each run is
    # isolated; retries reuse its downloaded data, checkpoints and logs.
    for name in ("results", "processed_data", "data", "checkpoints"):
        persistent = root / name
        persistent.mkdir(exist_ok=True)
        (Path(REPO_DIR) / name).symlink_to(persistent, target_is_directory=True)

    # Workers explicitly commit the v2 mount after each complete checkpoint.
    env = dict(os.environ, DLAKD_AUTO_RESUME="1", DLAKD_REPO_REVISION=revision,
               DLAKD_MODAL_RUN_ROOT=str(root), DLAKD_MODAL_SETUP_MARKER=str(root / "setup-complete"),
               DLAKD_MODAL_VOLUME_PATH=VOLUME_PATH)
    if interval is not None:
        env["DLAKD_RESUME_SAVE_INTERVAL"] = str(interval)
        print(f"DeepSpeed resume interval: {interval} optimizer steps", flush=True)
    subprocess.run(["bash", SCRIPT, *SCRIPT_ARGS], cwd=REPO_DIR, env=env, check=True)
    # Mark success only after training and the existing HF upload finish.
    volume.commit()
    _atomic_write(root / "finished", "ok\n")
    volume.commit()


@app.local_entrypoint()
def main(run_id: str = "", resume_save_interval: Optional[int] = None):
    # Same ID is passed to every automatic retry; use --run-id to manually
    # reopen a stopped job. Omit it for a new independent experiment.
    if resume_save_interval is not None and resume_save_interval <= 0:
        raise ValueError("resume-save-interval must be positive")
    run_id = run_id or uuid4().hex[:12]
    print("Run ID:", run_id, flush=True)
    job = run.spawn(run_id, resume_save_interval)
    print("Job ID:", job.object_id, flush=True)
    job.get()
