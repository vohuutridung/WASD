import modal
import subprocess

# ==================== CONFIG ====================

APP_NAME = "dlakd"
PYTHON_VERSION = "3.10"

GPU = "A100-80GB"
CPU = 8
RAM_GB = 32
TIMEOUT_HOURS = 12

REPO_URL = "https://github.com/vohuutridung/WASD.git"
BRANCH = "dlakd"
REPO_DIR = "/root/WASD"

SCRIPT = "run_all.sh"
SCRIPT_ARGS = []

# ==================== MODAL ====================

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .apt_install("git", "wget", "curl")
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
    run.remote()