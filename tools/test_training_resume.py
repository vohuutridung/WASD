"""CPU test of the real DLAKD loop, simulating DeepSpeed's checkpoint API.

The integration test compares uninterrupted training with a fresh process
restoring a mid-epoch checkpoint. CUDA/real DeepSpeed/Modal require a GPU test.
"""
from collections import deque, namedtuple
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import training_resume as resume
import modal_commit
from test_gmd_pipeline import TinyDataset, TinyEngine, load_training_functions


class FakeDist:
    get_world_size = staticmethod(lambda: 1)
    get_rank = staticmethod(lambda: 0)
    barrier = staticmethod(lambda: None)
    all_reduce = staticmethod(lambda *args, **kwargs: None)
    ReduceOp = types.SimpleNamespace(SUM=None)


class CheckpointEngine(TinyEngine):
    def __init__(self, model, optimizer, scheduler, accumulation, crash_at=None):
        super().__init__(model, optimizer, accumulation)
        self.scheduler = scheduler
        self.crash_at = crash_at

    @property
    def micro_steps(self):
        return self.microsteps

    @micro_steps.setter
    def micro_steps(self, value):
        self.microsteps = value

    def step(self):
        old = self.updates
        super().step()
        if self.updates != old:
            self.scheduler.step()
            if self.updates == self.crash_at:
                raise InterruptedError("simulated preemption after optimizer step")

    def save_checkpoint(self, root, tag, client_state, save_latest):
        self.assert_tag = tag
        path = Path(root) / tag
        torch.save({"model": self.module.state_dict(), "client": client_state}, path / "fake_model_states.pt")
        torch.save({"optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                    "updates": self.updates}, path / "fake_optim_states.pt")
        return True

    def load_checkpoint(self, root, tag, **options):
        assert options == {"load_module_strict": True, "load_optimizer_states": True, "load_lr_scheduler_states": True}
        path = Path(root) / tag
        model = torch.load(path / "fake_model_states.pt", weights_only=True)
        optim = torch.load(path / "fake_optim_states.pt", weights_only=True)
        self.module.load_state_dict(model["model"])
        self.optimizer.load_state_dict(optim["optimizer"])
        self.scheduler.load_state_dict(optim["scheduler"])
        self.updates = optim["updates"]
        return str(path), model["client"]


class Replay:
    data = namedtuple("Generation", ["input_ids", "label"])

    def __init__(self, args):
        self.replay_memory = deque(maxlen=args.capacity)
        self.bs = args.batch_size

    def __len__(self):
        return len(self.replay_memory)

    def move_to_memory(self, model_batch, labels):
        self.replay_memory.extend(self.data(x, y) for x, y in zip(model_batch["input_ids"], labels["label"]))

    def sample(self):
        rows = random.sample(list(self.replay_memory), self.bs)
        return {"input_ids": torch.stack([x.input_ids for x in rows])}, {"label": torch.stack([x.label for x in rows])}

    def move_to_device(self, model_batch, labels, device):
        return model_batch, labels


class Generator:
    def __init__(self, *args):
        pass

    def run_sample(self, model, gen_data):
        ids = (gen_data["ids"] + torch.randint(0, 23, gen_data["ids"].shape)) % 23
        labels = ids.roll(-1, dims=1)
        labels[:, :2] = -100
        labels[:, -1] = -100
        return {"input_ids": ids, "no_model_batch": labels}


class ResumeDataset(TinyDataset):
    def collate(self, rows):
        batch, labels, _ = super().collate(rows)
        return batch, labels, {"ids": batch["input_ids"]}


def evaluate(args, tokenizer, model, dataset, split, epoch, device, adaptive_threshold=None, checkpoint_step=None):
    if checkpoint_step is not None:
        assert (Path(args.save) / str(checkpoint_step) / "config.json").exists()
        with (Path(args.save) / "checkpoint_metrics.jsonl").open("a") as f:
            f.write(json.dumps({"step": checkpoint_step, "rougeL": float(torch.rand(()))}) + "\n")
    # Validation can consume global RNGs; its result also affects the threshold.
    return float(epoch + 1 + np.random.rand() + random.random())


class ResumeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.addCleanup(patch.stopall)
        patch.object(resume, "dist", FakeDist).start()
        patch.object(torch.cuda, "synchronize", return_value=None).start()
        self.trainer = load_training_functions(
            dist=FakeDist, SampleGenerator=Generator, ReplayBuffer=Replay,
            evaluate=evaluate, **{name: getattr(resume, name) for name in (
                "TrainingResume", "restore_rng", "iterator_at", "gmd_snapshot", "restore_gmd",
                "replay_snapshot", "restore_replay")})

    def run_training(self, directory, crash_at=None, auto_resume=True):
        random.seed(111)
        np.random.seed(111)
        torch.manual_seed(111)
        config = dict(vocab_size=23, n_positions=16, n_head=2, bos_token_id=0, eos_token_id=1)
        teacher = GPT2LMHeadModel(GPT2Config(n_embd=16, n_layer=2, **config))
        student = GPT2LMHeadModel(GPT2Config(n_embd=8, n_layer=1, **config))
        optimizer = torch.optim.AdamW(student.parameters(), lr=.001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
        engine = CheckpointEngine(student, optimizer, scheduler, 2, crash_at)
        datasets = {"train": ResumeDataset(), "dev": ResumeDataset(2), "pt_train": ResumeDataset(6)}
        args = types.SimpleNamespace(
            auto_resume=auto_resume, deepspeed=True, type="adaptive-amid-dlakd", teacher_model_path="tiny",
            model_parallel=False, amid_div_order="pr", amid_alpha=-5., amid_lam=.5, amid_div_name="fkl",
            batch_size=2, num_workers=0, lm_data_dir="tiny", lm_coef=1., seed=10,
            dla_objective="gmd", dla_geo_weight=1., dla_eps=1e-8,
            gmd_sigma=None, gmd_bandwidth="adaptive", gmd_sigma_scale=.25, gmd_num_samples=4,
            gmd_context_chunk_size=2, gmd_vocab_chunk_size=0, gmd_estimator="chain",
            save=str(directory), gradient_accumulation_steps=2, student_temp=2., kd_ratio=1.,
            init_threshold=.8, replay_ratio="decreasing", student_gen=True, capacity=4, model_type="gpt2",
            loss_eps=.1, total_iters=5, epochs=3, mid_log_num=-1, log_interval=3, save_interval=2, eval_interval=2,
        )
        tokenizer = types.SimpleNamespace(save_pretrained=lambda path: None)
        self.trainer(args, tokenizer, engine, optimizer, scheduler, datasets, torch.device("cpu"), teacher_model=teacher)
        return engine

    def test_interrupted_training_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, interrupted = Path(tmp) / "baseline", Path(tmp) / "interrupted"
            baseline.mkdir(); interrupted.mkdir()
            base = self.run_training(baseline)
            with self.assertRaises(InterruptedError):
                self.run_training(interrupted, crash_at=3)
            tag = interrupted / ".ds_resume" / "step-000000000002"
            self.assertTrue((tag / "complete.json").exists())
            state = torch.load(tag / "rank-00000.pt", weights_only=False)
            self.assertEqual((state["next_epoch"], state["next_batch"]), (0, 4))
            self.assertGreater(len(state["replay"]), 0)
            self.assertIsNotNone(state["gmd"]["generator"])
            self.assertNotEqual(state["prev_avg_loss"], 0)
            # Simulate artifacts written after the last durable checkpoint.
            (interrupted / "3").mkdir()
            with (interrupted / "checkpoint_metrics.jsonl").open("a") as f:
                f.write('{"step":3,"rougeL":99}\n')
            # An incomplete newer tag must not displace the last complete one.
            (interrupted / ".ds_resume" / "step-000000000003").mkdir()
            current = self.run_training(interrupted)
            self.assertFalse((interrupted / "3").exists())
            for name, param in base.module.state_dict().items():
                torch.testing.assert_close(param, current.module.state_dict()[name], rtol=0, atol=0, msg=name)
            self.assertEqual(base.scheduler.state_dict(), current.scheduler.state_dict())
            self.assertEqual(current.updates, 5)
            self.assertEqual(current.micro_steps, 10)
            for name in ("dla_metrics.jsonl", "checkpoint_metrics.jsonl"):
                self.assertEqual((baseline / name).read_text(), (interrupted / name).read_text(), name)
            # Retry after all training finished must do no more optimizer updates.
            done = self.run_training(interrupted)
            self.assertEqual(done.updates, 5)
            self.assertEqual(done.micro_steps, 10)
            for name, param in base.module.state_dict().items():
                torch.testing.assert_close(param, done.module.state_dict()[name], rtol=0, atol=0, msg=name)
            self.assertEqual((baseline / "dla_metrics.jsonl").read_text(), (interrupted / "dla_metrics.jsonl").read_text())
            self.assertEqual(len([p for p in (interrupted / ".ds_resume").glob("step-*") if (p / "complete.json").exists()]), 2)

    def test_recipe_mismatch_and_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resume.TrainingResume(types.SimpleNamespace(save=tmp, seed=1))
            with self.assertRaisesRegex(ValueError, "recipe changed"):
                resume.TrainingResume(types.SimpleNamespace(save=tmp, seed=2))
        with tempfile.TemporaryDirectory() as tmp:
            self.run_training(Path(tmp), auto_resume=False)
            self.assertFalse((Path(tmp) / ".ds_resume").exists())

    def test_commit_is_opt_in(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(modal_commit.subprocess, "run") as command:
            modal_commit.request_commit()
            command.assert_not_called()
            with patch.dict(os.environ, {"DLAKD_MODAL_VOLUME_PATH": "/storage"}):
                modal_commit.request_commit()
            command.assert_called_once_with(["sync", "/storage"], check=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
