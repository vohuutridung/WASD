import modal
import subprocess

# ==================== CONFIG ====================

APP_NAME = "dlakd"
PYTHON_VERSION = "3.11"

GPU = "A100-80GB"
CPU = 8
RAM_GB = 32
TIMEOUT_HOURS = 24

REPO_URL = "https://github.com/vohuutridung/WASD.git"
BRANCH = "dlakd"
REPO_DIR = "/root/WASD"

SCRIPT = "run_all.sh"
SCRIPT_ARGS = []

# ==================== MODAL ====================

app = modal.App(APP_NAME)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python=PYTHON_VERSION)
    .entrypoint([])
    .apt_install("git", "wget", "curl")
    .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install_from_requirements("requirements.txt")
)

@app.function(
    image=image,
    gpu=GPU,
    cpu=CPU,
    memory=RAM_GB * 1024,
    timeout=TIMEOUT_HOURS * 3600,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run():
    subprocess.run(
        ["git", "clone", "-b", BRANCH, REPO_URL, REPO_DIR],
        check=True
    )

    subprocess.run(
        ["bash", SCRIPT, *SCRIPT_ARGS],
        cwd=REPO_DIR,
        check=True
    )

@app.local_entrypoint()
def main():
    job = run.spawn()
    print("Job ID:", job.object_id)