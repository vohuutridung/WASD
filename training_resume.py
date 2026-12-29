"""Opt-in DeepSpeed training-state checkpoints (separate from HF exports).

Only a fully written checkpoint with a completion manifest may be resumed.
Each rank stores its own Python/NumPy/Torch RNG state and replay buffer.
The current LM datasets and collator are deterministic, so their iterators can
be reconstructed by sampler epoch and consumed-batch cursor.
"""
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch
import torch.distributed as dist

from modal_commit import atomic_text, request_commit

SCHEMA = 1
LOG_FILES = ("log.txt", "dla_metrics.jsonl", "checkpoint_metrics.jsonl")


def capture_rng():
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def iterator_at(loader, consumed, *, preserve_rng=False):
    if not 0 <= consumed <= len(loader):
        raise ValueError(f"Invalid data cursor {consumed}/{len(loader)}")
    rng = capture_rng() if preserve_rng else None
    try:
        iterator = iter(loader)
        for _ in range(consumed):
            next(iterator)
        return iterator
    finally:
        if rng is not None:
            restore_rng(rng)


def gmd_snapshot(state):
    if state is None:
        return None
    return {"sigma": state.sigma, "median_distance": state.median_distance,
            "source": state.source, **{name: None if getattr(state, name) is None else getattr(state, name).get_state()
               for name in ("generator", "weight_generator")}}


def restore_gmd(state, snapshot, device):
    if snapshot is None:
        return
    if state is None:
        raise ValueError("Checkpoint has GMD state but this run does not use GMD")
    state.sigma = snapshot["sigma"]
    state.median_distance = snapshot["median_distance"]
    state.source = snapshot["source"]
    device = torch.device("cuda", device) if isinstance(device, int) else device
    for name, rng in (("generator", state.rng), ("weight_generator", state.weight_rng)):
        if snapshot[name] is not None:
            rng(device).set_state(snapshot[name])


def replay_snapshot(buffer):
    # Generation is a dynamically constructed namedtuple; serialize plain
    # rows, cloning slices so a row does not retain the whole batch storage.
    return [tuple(x.detach().cpu().clone() for x in row) for row in buffer.replay_memory]


def restore_replay(buffer, rows):
    if len(rows) > buffer.replay_memory.maxlen:
        raise ValueError("Checkpoint replay buffer exceeds current capacity")
    buffer.replay_memory.clear()
    buffer.replay_memory.extend(buffer.data(*row) for row in rows)


def recipe_fingerprint(args):
    ignored = {"rank", "local_rank"}
    recipe = {key: val for key, val in vars(args).items() if key not in ignored}
    recipe["torch_version"] = str(torch.__version__)
    for package in ("deepspeed", "transformers", "numpy"):
        try:
            recipe[f"{package}_version"] = version(package)
        except PackageNotFoundError:
            recipe[f"{package}_version"] = None
    recipe["repo_revision"] = os.environ.get("DLAKD_REPO_REVISION")
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, default=str).encode()).hexdigest()


def _manifest(tag_dir):
    marker = tag_dir / "complete.json"
    if not marker.is_file():
        return None
    try:
        data = json.loads(marker.read_text())
        if data["schema"] != SCHEMA or tag_dir.name != f"step-{data['step']:012d}":
            raise ValueError("Invalid checkpoint marker")
        files = data["files"]
        if not files or any(not (tag_dir / name).is_file() or (tag_dir / name).stat().st_size != size
                            for name, size in files.items()):
            return None  # interrupted/incomplete snapshot; try older checkpoint
        return data
    except (OSError, KeyError, TypeError, ValueError):
        return None


class TrainingResume:
    def __init__(self, args):
        self.save = Path(args.save).resolve()
        self.root = self.save / ".ds_resume"
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.fingerprint = recipe_fingerprint(args)
        persistent_root = os.environ.get("DLAKD_MODAL_RUN_ROOT")
        if persistent_root and not self.save.is_relative_to(Path(persistent_root).resolve()):
            raise ValueError("Auto-resume --save must be located inside the persistent run Volume")
        if self.rank == 0:
            self.root.mkdir(parents=True, exist_ok=True)
            recipe_path = self.root / "recipe.json"
            if recipe_path.exists():
                if json.loads(recipe_path.read_text()) != {"schema": SCHEMA, "fingerprint": self.fingerprint}:
                    raise ValueError("Auto-resume recipe changed; use a new run directory/ID")
            else:
                if any(p.is_dir() and p.name.isdigit() for p in self.save.iterdir()):
                    raise ValueError("Existing legacy checkpoints found; use a fresh run directory for DeepSpeed resume")
                atomic_text(recipe_path, json.dumps({"schema": SCHEMA, "fingerprint": self.fingerprint}))
        dist.barrier()

    def candidates(self):
        candidates = []
        for path in self.root.glob("step-*"):
            data = _manifest(path)
            if data is not None:
                if data["fingerprint"] != self.fingerprint or data["world_size"] != self.world_size:
                    raise ValueError("Checkpoint recipe/world size differs; refusing to resume")
                candidates.append((data["step"], path, data))
        return sorted(candidates, key=lambda x: x[0], reverse=True)

    def load(self, model):
        candidates = self.candidates()
        if not candidates:
            if any(self.root.glob("step-*/complete.json")):
                raise RuntimeError("No complete, valid checkpoint remains; refusing to silently restart training")
            if self.rank == 0:
                self.rollback_artifacts(0, {})
            dist.barrier()
            return None
        _, path, manifest = candidates[0]
        load_path, client = model.load_checkpoint(str(self.root), tag=path.name,
                                                 load_module_strict=True, load_optimizer_states=True,
                                                 load_lr_scheduler_states=True)
        if not load_path or not client or client.get("resume_step") != manifest["step"]:
            raise RuntimeError(f"DeepSpeed failed to restore {path}")
        # This file was written by this same trusted training run; Python and
        # NumPy RNG state contains objects not supported by weights_only=True.
        local = torch.load(path / f"rank-{self.rank:05d}.pt", map_location="cpu", weights_only=False)
        if local["step"] != manifest["step"] or local["rank"] != self.rank:
            raise ValueError("Rank checkpoint is inconsistent with its manifest")
        model.micro_steps = local["engine_micro_steps"]
        if self.rank == 0:
            self.rollback_artifacts(manifest["step"], manifest["log_sizes"])
        dist.barrier()
        return local

    def rollback_artifacts(self, step, log_sizes):
        for name in LOG_FILES:
            path = self.save / name
            size = log_sizes.get(name, 0)
            if path.exists():
                if path.stat().st_size < size:
                    raise RuntimeError(f"Incomplete persisted log: {path}")
                with path.open("r+b") as handle:
                    handle.truncate(size)
            elif size:
                raise RuntimeError(f"Missing persisted log: {path}")
        # Only our run's numeric HF exports newer than the durable DS state.
        for path in self.save.iterdir():
            if path.is_dir() and path.name.isdigit() and int(path.name) > step:
                shutil.rmtree(path)

    def save_checkpoint(self, model, step, local):
        tag = f"step-{step:012d}"
        path = self.root / tag
        if self.rank == 0:
            # A retry may encounter a partially written tag; never overwrite a
            # committed tag. Remove only incomplete state for this same step.
            if path.exists():
                if _manifest(path) is not None:
                    raise RuntimeError(f"Refusing to overwrite completed {path}")
                shutil.rmtree(path)
            path.mkdir()
        dist.barrier()
        rng = capture_rng()
        try:
            local = dict(local, step=step, rank=self.rank, rng=rng, engine_micro_steps=model.micro_steps)
            ok = model.save_checkpoint(str(self.root), tag=tag,
                                       client_state={"resume_step": step}, save_latest=False)
            if ok is False:
                raise RuntimeError(f"DeepSpeed failed to save {tag}")
            rank_file = path / f"rank-{self.rank:05d}.pt"
            torch.save(local, rank_file)
            dist.barrier()
            if self.rank == 0:
                files = {str(p.relative_to(path)): p.stat().st_size for p in path.rglob("*") if p.is_file()}
                if any(f"rank-{rank:05d}.pt" not in files for rank in range(self.world_size)):
                    raise RuntimeError("Missing rank-local training state")
                if not any(name.endswith("model_states.pt") for name in files) or sum(
                        name.endswith("optim_states.pt") for name in files) < self.world_size:
                    raise RuntimeError("Missing DeepSpeed model/optimizer state")
                log_sizes = {name: (self.save / name).stat().st_size for name in LOG_FILES if (self.save / name).exists()}
                manifest = {"schema": SCHEMA, "step": step, "fingerprint": self.fingerprint,
                            "world_size": self.world_size, "files": files, "log_sizes": log_sizes}
                # Commit the data first, then publish the completion marker.
                # A background commit/preemption cannot expose a marker before
                # the underlying checkpoint and logs have been persisted.
                request_commit()
                atomic_text(path / "complete.json", json.dumps(manifest))
                request_commit()
                # Only now can we prune older training-state checkpoints.
                for _, old, _ in self.candidates()[2:]:
                    shutil.rmtree(old)
                print(f"DeepSpeed resume checkpoint ready: {path}", flush=True)
            dist.barrier()
        finally:
            # Checkpoint IO must not advance training RNGs.
            restore_rng(rng)
