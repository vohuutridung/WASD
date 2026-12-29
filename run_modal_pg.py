"""Train PG (GPT-2 XL -> base) on Modal with the code in this folder; nothing is cloned or pushed.

    modal run run_modal_pg.py                          # short check on a GPU, no upload
    HF_SECRET=huggingface-secret modal run --detach run_modal_pg.py --full
    HF_SECRET=huggingface-secret modal run run_modal_pg.py --upload-only --run-id RUN   # upload later

Models and data are downloaded once, on a CPU machine, to the Volume "wasd-pg".
To download only: MODAL_GPU= modal run run_modal_pg.py::setup
Each run writes to runs/<run-id> on that Volume. HF_SECRET is the name of a Modal
secret that holds HF_TOKEN. With it a full run uploads its best checkpoint at the
end, from a CPU machine; without it the results stay on the Volume.
Modal may interrupt and restart a GPU function. Training then continues from the
last checkpoint, saved after each epoch. To continue a run that has stopped,
start it again with the same --run-id and options; the code must be the same.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

import modal

GPU = os.environ.get("MODAL_GPU", "A100-80GB")
STORAGE = Path("/storage")
DATA = STORAGE / "data"
REPO = Path("/root/WASD")
HERE = Path(__file__).resolve().parent

app = modal.App("wasd-pg")
volume = modal.Volume.from_name("wasd-pg", create_if_missing=True, version=2)
downloader = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub==1.9.0")
# DeepSpeed needs a CUDA toolkit at import. Same base as run_modal.py on the dlakd branch.
trainer = modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11").entrypoint([])
if modal.is_local():
    # Code only: no .git, notebooks, notes or results.
    code = ~modal.FilePatternMatcher("**/*.py", "**/*.sh", "configs/**", "requirements.txt")
    trainer = (trainer.pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
               .pip_install_from_requirements(str(HERE / "requirements.txt"))
               .add_local_dir(str(HERE), str(REPO), ignore=code))
    uploader = downloader.add_local_dir(str(HERE / "tools"), str(REPO / "tools"), ignore=code)
else:
    uploader = downloader
HF_SECRET = os.environ.get("HF_SECRET", "")
# Always one secret: a function must declare the same number of objects here and in its container.
secret = modal.Secret.from_name(HF_SECRET) if HF_SECRET else modal.Secret.from_dict({})

# (repo, type, files, folder under DATA). Same sources as scripts/gpt2/dlakd/setup.sh.
DOWNLOADS = (
    ("MiniLLM/teacher-gpt2-1.5B", "model", ["*.bin", "*.json", "merges.txt"], "sft/gpt2-xlarge"),
    ("MiniLLM/init-gpt2-120M", "model", ["*.safetensors", "*.json", "merges.txt"], "init/gpt2-base"),
    ("MiniLLM/dolly-processed", "dataset", ["full/gpt2/*"], "dolly"),
    ("MiniLLM/openwebtext-processed", "dataset", None, "openwebtext"),
)


@app.function(image=downloader, volumes={str(STORAGE): volume}, cpu=4, memory=8192, timeout=3600)
def setup():
    from huggingface_hub import snapshot_download
    done = DATA / "complete"
    if done.exists():
        return print("Data already on the Volume", flush=True)
    for repo, kind, files, folder in DOWNLOADS:
        start = time.time()
        snapshot_download(repo, repo_type=kind, allow_patterns=files, local_dir=DATA / folder)
        volume.commit()
        print(f"{repo}: {time.time() - start:.0f}s", flush=True)
    done.write_text("ok\n")
    volume.commit()


@app.function(image=uploader, volumes={str(STORAGE): volume}, cpu=2, memory=4096, timeout=3600, secrets=[secret])
def upload(run_id: str):
    volume.reload()
    run = STORAGE / "runs" / run_id
    if not (run / "finished").exists():
        raise RuntimeError(f"{run_id} has not finished training")
    (folder,) = [p for p in run.iterdir() if p.name.startswith("main_amid_pg_")]
    tag = folder.name.split("_lr0.0001_", 1)[1]
    subprocess.run([sys.executable, "tools/upload_best_ckpt.py", str(folder), "--repo-id", "sonspeed/DLA-KD",
                    "--hf-folder", f"gpt2-xl-to-base/pg/20epochs_amid_t2_{tag}"], cwd=REPO, check=True)


def link(path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target, target_is_directory=True)


@app.function(image=trainer, gpu=GPU or None, cpu=6, memory=32768, volumes={str(STORAGE): volume},
              timeout=12 * 3600, single_use_containers=True,
              retries=modal.Retries(max_retries=8, initial_delay=5.0))
def train(run_id: str, env: dict, flags: list, info: dict, interrupt_at: int = 0):
    run = STORAGE / "runs" / run_id
    if (run / "finished").exists():
        return "finished"
    recipe = dict(env=env, flags=flags, code=info["code"], gpu_type=info["gpu_type"])
    if (run / "run.json").exists():
        if json.loads((run / "run.json").read_text())["recipe"] != recipe:
            print("The code or options differ from this run's first attempt; use a new run-id", flush=True)
            return "refused"
    run.mkdir(parents=True, exist_ok=True)
    latest = lambda: max((int(p.parent.name[5:]) for p in run.glob("*/.ds_resume/step-*/complete.json")), default=0)
    first = latest()
    history = run / "attempts.jsonl"
    attempts = [json.loads(line) for line in history.read_text().splitlines()] if history.exists() else []
    starts = [a["start"] for a in attempts if a["launch"] == info["launch"]]
    if starts[-2:] == [first, first]:
        # Two attempts without a new checkpoint: an error, not bad luck. Do not keep paying for retries.
        print(f"No progress since step {first} in two attempts; stopping", flush=True)
        return "stuck"
    with history.open("a") as handle:
        handle.write(json.dumps(dict(start=first, launch=info["launch"], time=time.time())) + "\n")
    print(f"Attempt {len(attempts) + 1}, last checkpoint: step {first}", flush=True)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
    if not (run / "run.json").exists():
        (run / "run.json").write_text(json.dumps(dict(info, gpu=gpu, recipe=recipe), indent=2))
    volume.commit()
    print(run_id, "|", gpu, flush=True)

    # OpenWebText is read at random during training, so keep it on the local disk.
    start = time.time()
    local = Path("/tmp/openwebtext")
    shutil.copytree(DATA / "openwebtext", local, ignore=shutil.ignore_patterns(".cache"))
    print(f"OpenWebText copied in {time.time() - start:.0f}s", flush=True)
    link(REPO / "processed_data/openwebtext/gpt2/512/10M", local)
    link(REPO / "processed_data/dolly", DATA / "dolly")
    link(REPO / "results/gpt2/train/sft", DATA / "sft")
    link(REPO / "results/gpt2/train/init", DATA / "init")
    link(REPO / "results/gpt2/train/0.1B_1.5B#dlakd", run)

    env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false", DLAKD_AUTO_RESUME="1",
               DLAKD_RESUME_SAVE_INTERVAL="1000000",  # with each epoch's checkpoint only
               DLAKD_REPO_REVISION=info["code"], DLAKD_MODAL_RUN_ROOT=str(run),
               DLAKD_MODAL_VOLUME_PATH=str(STORAGE), **env)
    subprocess.run([sys.executable, "tools/test_probability_gradient.py"], cwd=REPO, env=env, check=True)
    peak, start = 0, time.time()
    job = subprocess.Popen(["bash", "scripts/gpt2/pg/train.sh", *flags], cwd=REPO, env=env, start_new_session=True)
    while job.poll() is None:
        used = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
        peak = max(peak, int(used.split()[0]))
        if interrupt_at and not first and latest() >= interrupt_at:
            time.sleep(8)  # a few updates past the checkpoint
            os.killpg(job.pid, signal.SIGKILL)
            raise RuntimeError("Interrupted on purpose, to check that the next attempt continues")
        time.sleep(2)
    print(f"Launcher exit {job.returncode} after {(time.time() - start) / 60:.1f} min, peak GPU memory {peak} MiB", flush=True)
    volume.commit()
    if job.returncode:
        raise RuntimeError(f"Training failed; its log is in runs/{run_id} on the Volume")
    (run / "finished").write_text("ok\n")
    volume.commit()
    if info["upload"]:
        try:
            upload.remote(run_id)
        except Exception as error:  # the checkpoint is safe on the Volume
            return f"finished, but the upload failed: {error!r}. Repeat it with --upload-only"
    return "finished"


@app.local_entrypoint()
def main(full: bool = False, upload_only: bool = False, run_id: str = "", interrupt_at: int = 0, rule: str = "tangent", direction: str = "amid", reduction: str = "token", ab: str = ""):
    if upload_only:
        if not HF_SECRET or not run_id:
            raise ValueError("--upload-only needs HF_SECRET and --run-id")
        return upload.remote(run_id)
    name = f"{rule}_{direction}{'_ab' if ab else ''}_{reduction}"
    run_id = run_id or f"{name}_{'full' if full else 'check'}_{time.strftime('%m%d-%H%M%S')}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", run_id):
        raise ValueError("run-id may contain only letters, digits, '.', '-' and '_'")
    env = dict(PG_RULES=rule, PG_DIRECTION=direction, PG_REDUCTION=reduction, PG_HF_REPO="")
    if ab:  # e.g. --ab "0.2 0.7"
        env["PG_AB"] = ab
    flags = []
    if not full:
        # Exercise training, student generation, evaluation and saving within 60 updates.
        flags = ["--total-iters", "60", "--dev-num", "128", "--init-threshold", "0.5",
                 "--eval-interval", "30", "--save-interval", "30"]
    git = lambda *a: subprocess.check_output(["git", *a], cwd=HERE, text=True)
    sent = [p for p in sorted(HERE.rglob("*")) if p.is_file() and not code(p.relative_to(HERE)) and p != Path(__file__).resolve()]
    digest = hashlib.sha256(b"".join(str(p.relative_to(HERE)).encode() + p.read_bytes() for p in sent)).hexdigest()[:16]
    info = dict(code=digest, launch=time.time(), upload=bool(full and HF_SECRET), gpu_type=GPU, commit=git("rev-parse", "HEAD").strip(), uncommitted=git("diff", "HEAD", "--", "*.py", "*.sh"))
    print(f"Run ID: {run_id} | GPU {GPU} | upload: {'yes' if full and HF_SECRET else 'no'}", flush=True)
    setup.remote()
    job = train.spawn(run_id, env, flags, info, interrupt_at)
    print("Modal call:", job.object_id, flush=True)
    print("Result:", job.get(), flush=True)
