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

GPU = "A100-80GB"
SUPPORTED_GPUS = (
    "A100", "A100-40GB", "A100-80GB", "H100", "H100!", "H200",
    "RTX-PRO-6000", "B200", "L40S", "A10", "L4",
)
CPU = 4
RAM_GB = 24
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
hf_secret = modal.Secret.from_name("huggingface-secret")
retry_config = modal.Retries(initial_delay=0.0, max_retries=MAX_RETRIES)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python=PYTHON_VERSION)
    .entrypoint([])
    .apt_install("git", "wget", "curl")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "torchaudio==2.7.1",
                 index_url="https://download.pytorch.org/whl/cu128")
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


def _wasd_recipe(run_id, model_size, batch_size=None, grad_accum=None, run_name=""):
    """Select a single-GPU WASD Table 3 recipe without changing DLAKD defaults."""
    if model_size not in ("0.1B", "0.3B"):
        raise ValueError("--wasd-size must be 0.1B or 0.3B")
    # Match the 0.1B reproduction run and retain the conservative 0.3B batch.
    if batch_size is None and grad_accum is None:
        batch_size, grad_accum = 8, 4
    elif batch_size is None:
        batch_size = 32 // grad_accum if grad_accum > 0 else 0
    elif grad_accum is None:
        grad_accum = 32 // batch_size if batch_size > 0 else 0
    if batch_size <= 0 or grad_accum <= 0 or batch_size * grad_accum != 32:
        raise ValueError("WASD requires batch-size * grad-accum = 32 on one GPU")
    folder = "gpt2-xl-to-base" if model_size == "0.1B" else "gpt2-xl-to-medium"
    name = run_name or f"wasd_modal_{run_id}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("--run-name must contain only letters, digits, hyphens or underscores")
    return "run_all_wasd.sh", [model_size], {
        "WASD_AUTO_RESUME": "1",
        "WASD_SKIP_SETUP": "0",
        "WASD_GPU_NUM": "1",
        "WASD_BATCH_SIZE": str(batch_size),
        "WASD_GRAD_ACC": str(grad_accum),
        "WASD_EVAL_BATCH_SIZE": "64" if model_size == "0.1B" else "32",
        "WASD_MASTER_PORT": "2012" if model_size == "0.1B" else "2014",
        "WASD_RUN_NAME": name,
        "WASD_HF_REPO_ID": "vohuutridung/DLA-KD",
        "WASD_HF_FOLDER": f"{folder}/{name}",
    }


def _recipe(run_id, wasd_size, batch_size, grad_accum, run_name=""):
    if wasd_size:
        return _wasd_recipe(run_id, wasd_size, batch_size, grad_accum, run_name)
    if batch_size is not None or grad_accum is not None or run_name:
        raise ValueError("--batch-size, --grad-accum and --run-name require --wasd-size")
    return SCRIPT, SCRIPT_ARGS, {}


def _select_gpu(gpu=""):
    """Validate a single BF16-capable GPU supported by the CUDA 12.8 image."""
    selected = gpu.strip().upper() or GPU
    if selected == "T4":
        raise ValueError("T4 lacks native BF16 support required by the training recipe")
    if selected in ("B300", "B200+"):
        raise ValueError("B300 (including B200+ upgrades) requires CUDA 13.1+, not the current CUDA 12.8 image")
    if selected not in SUPPORTED_GPUS:
        raise ValueError(f"--gpu must select one supported GPU: {', '.join(SUPPORTED_GPUS)}")
    return selected


@app.function(
    image=image,
    gpu=GPU,
    cpu=CPU,
    memory=RAM_GB * 1024,
    timeout=TIMEOUT_HOURS * 3600,
    secrets=[hf_secret],
    volumes={VOLUME_PATH: volume},
    retries=retry_config,
    single_use_containers=True,
)
def run(run_id: str, resume_save_interval: Optional[int] = None,
        wasd_size: str = "", batch_size: Optional[int] = None,
        grad_accum: Optional[int] = None, run_name: str = "", gpu: str = ""):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run_id):
        raise ValueError("run-id must contain only letters, digits, hyphens or underscores")
    script, script_args, recipe_env = _recipe(run_id, wasd_size, batch_size, grad_accum, run_name)
    selected_gpu = _select_gpu(gpu)
    root = Path(VOLUME_PATH) / "runs" / run_id
    root.mkdir(parents=True, exist_ok=True)
    metadata_path = root / "run.json"
    config = {"repo": REPO_URL, "branch": BRANCH, "script": script,
              "script_args": script_args, "gpu": selected_gpu, "python": PYTHON_VERSION}
    if recipe_env:
        config["env"] = recipe_env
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
    if wasd_size and (not (Path(REPO_DIR) / script).is_file()
                      or "WASD_AUTO_RESUME" not in (Path(REPO_DIR) / "scripts/gpt2/wasd/train.sh").read_text()
                      or "Reusing WASD setup from Modal Volume" not in (Path(REPO_DIR) / script).read_text()):
        raise RuntimeError("Remote repo lacks resumable WASD support; commit and push the updated branch first")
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
    env.update(recipe_env)
    if interval is not None:
        env["DLAKD_RESUME_SAVE_INTERVAL"] = str(interval)
        print(f"DeepSpeed resume interval: {interval} optimizer steps", flush=True)
    subprocess.run(["bash", script, *script_args], cwd=REPO_DIR, env=env, check=True)
    # Mark success only after training and the existing HF upload finish.
    volume.commit()
    _atomic_write(root / "finished", "ok\n")
    volume.commit()


@app.local_entrypoint()
def main(run_id: str = "", resume_save_interval: Optional[int] = None,
         wasd_size: str = "", batch_size: Optional[int] = None,
         grad_accum: Optional[int] = None, run_name: str = "", gpu: str = ""):
    # Same ID is passed to every automatic retry; use --run-id to manually
    # reopen a stopped job. Omit it for a new independent experiment.
    if resume_save_interval is not None and resume_save_interval <= 0:
        raise ValueError("resume-save-interval must be positive")
    run_id = run_id or uuid4().hex[:12]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run_id):
        raise ValueError("run-id must contain only letters, digits, hyphens or underscores")
    # Validate locally before scheduling a paid GPU.
    _, _, recipe_env = _recipe(run_id, wasd_size, batch_size, grad_accum, run_name)
    selected_gpu = _select_gpu(gpu)
    print("Run ID:", run_id, flush=True)
    print("GPU:", selected_gpu, flush=True)
    if recipe_env:
        print("WASD recipe:", wasd_size, "batch", recipe_env["WASD_BATCH_SIZE"],
              "grad accum", recipe_env["WASD_GRAD_ACC"], flush=True)
        print("HF destination:", recipe_env["WASD_HF_REPO_ID"] + "/" + recipe_env["WASD_HF_FOLDER"], flush=True)
    # Preserve all resource, retry and storage settings when overriding the GPU.
    worker = run if selected_gpu == GPU else run.with_options(
        gpu=selected_gpu, cpu=CPU, memory=RAM_GB * 1024,
        timeout=TIMEOUT_HOURS * 3600, secrets=[hf_secret],
        volumes={VOLUME_PATH: volume}, retries=retry_config,
    )
    job = worker.spawn(run_id, resume_save_interval, wasd_size, batch_size,
                       grad_accum, run_name, selected_gpu)
    print("Job ID:", job.object_id, flush=True)
    job.get()
