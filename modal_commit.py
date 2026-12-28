"""Persist a Modal Volume v2 from a training/setup subprocess.

Outside Modal this is a no-op. Modal v2 supports `sync <mountpoint>` as
an explicit, synchronous commit without needing the Python SDK in workers.
"""
import os
from pathlib import Path
import subprocess
from uuid import uuid4


def atomic_text(path, content):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def request_commit():
    mount = os.environ.get("DLAKD_MODAL_VOLUME_PATH")
    if mount:
        subprocess.run(["sync", mount], check=True)
        print("Modal Volume checkpoint committed", flush=True)


if __name__ == "__main__":
    request_commit()
