"""CPU integration smoke test of the real training loop, without DeepSpeed/CUDA.

Uses tiny GPT-2 models and a test engine that implements accumulation and
optimizer updates. Validation is stubbed; the real loss dispatch, teacher
hooks, bandwidth calibration, auxiliary LM loss, logging and local model
checkpoint are exercised.
"""
import ast
import importlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import GPT2Config, GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[1]
pkg = types.ModuleType("_gmd_pipeline_test")
pkg.__path__ = [str(ROOT / "distillm")]
sys.modules[pkg.__name__] = pkg
dla = importlib.import_module("_gmd_pipeline_test.dlakd")
gmd = importlib.import_module("_gmd_pipeline_test.dla_gmd")
metrics = importlib.import_module("_gmd_pipeline_test.dla_metrics")


class TinyDataset(Dataset):
    def __init__(self, count=12):
        self.rows = torch.randint(0, 23, (count, 6))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]

    def collate(self, rows):
        ids = torch.stack(rows)
        labels = ids.roll(-1, dims=1)
        labels[:, :2] = -100
        labels[:, -1] = -100
        return {"input_ids": ids}, {"label": labels}, {}

    def move_to_device(self, model_batch, no_model_batch, gen_data, device):
        pass  # already CPU tensors


class TinyEngine:
    def __init__(self, model, optimizer, accumulation):
        self.module = model
        self.optimizer = optimizer
        self.accumulation = accumulation
        self.microsteps = self.updates = 0

    def __call__(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def train(self):
        self.module.train()

    def backward(self, loss):
        (loss / self.accumulation).backward()

    def step(self):
        self.microsteps += 1
        if self.microsteps % self.accumulation == 0:
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.updates += 1


def load_training_functions(**overrides):
    # Extract only the actual three functions (no DeepSpeed imports or main).
    # Their implementation remains sourced from finetune.py, not a duplicate.
    tree = ast.parse((ROOT / "finetune.py").read_text())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name in {"finetune", "get_distil_loss", "pt_loss"}]
    preamble = ast.parse("from __future__ import annotations").body
    source = ast.Module(body=preamble + selected, type_ignores=[])

    def save_rank(message, path):
        with open(path, "a") as handle:
            handle.write(message + "\n")

    def evaluate(args, tokenizer, model, dataset, split, epoch, device,
                 adaptive_threshold=None, checkpoint_step=None):
        if checkpoint_step is not None:
            assert (Path(args.save) / str(checkpoint_step) / "config.json").is_file()
            save_rank(json.dumps({"step": checkpoint_step, "rougeL": 1.0}),
                      Path(args.save) / "checkpoint_metrics.jsonl")
        return 1.0

    namespace = dict(globals())
    namespace.update(
        dist=types.SimpleNamespace(get_world_size=lambda: 1, get_rank=lambda: 0,
                                   all_reduce=lambda *a, **k: None, barrier=lambda: None,
                                   ReduceOp=types.SimpleNamespace(SUM=None)),
        print_rank=lambda *args, **kwargs: None, save_rank=save_rank, evaluate=evaluate,
        SampleGenerator=lambda *args: None, ReplayBuffer=lambda args: [],
        dlakd=dla.dlakd, teacher_forward_with_dla=dla.teacher_forward_with_dla,
        dla_gmd=gmd.dla_gmd, check_fine_weight=gmd.check_fine_weight,
        check_kl_weight=gmd.check_kl_weight, KLWeight=gmd.KLWeight, GMDState=gmd.GMDState, GMDWindow=metrics.GMDWindow,
        DLAWindow=metrics.DLAWindow,
    )
    namespace.update(overrides)
    exec(compile(source, str(ROOT / "finetune.py"), "exec"), namespace)
    return namespace["finetune"]


class PipelineTests(unittest.TestCase):
    def test_gmd_main_accumulation_cap_checkpoint_and_logging(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        config = dict(vocab_size=23, n_positions=16, n_head=2, bos_token_id=0, eos_token_id=1)
        trainer = load_training_functions()
        for accumulation, bandwidth, interp, reverse, fine, weight in (
                (1, "fixed", 1., 0., 0., "none"), (2, "fixed", .5, 0., 0., "none"), (1, "adaptive", 1., 0., 0., "none"),
                (2, "adaptive", .5, 0., 0., "none"), (1, "adaptive", 0., 0., 0., "none"), (2, "fixed", 1., 1., 0., "none"),
                (1, "fixed", .5, .5, 0., "none"), (2, "adaptive", 1., 0., 1., "none"),
                (2, "fixed", 0., 0., 0., "geo"), (1, "adaptive", 0., 0., 0., "geo"),
                (1, "fixed", 0., 0., 0., "token"), (2, "fixed", 0., 0., 0., "kl")):
            with self.subTest(accumulation=accumulation, bandwidth=bandwidth, interp=interp, reverse=reverse, fine=fine, weight=weight), tempfile.TemporaryDirectory() as save:
                teacher = GPT2LMHeadModel(GPT2Config(n_embd=16, n_layer=2, **config))
                student = GPT2LMHeadModel(GPT2Config(n_embd=8, n_layer=1, **config))
                optimizer = torch.optim.SGD(student.parameters(), lr=.001)
                engine = TinyEngine(student, optimizer, accumulation)
                before = student.get_output_embeddings().weight.detach().clone()
                args = types.SimpleNamespace(
                    type="adaptive-amid-dlakd", teacher_model_path="tiny", model_parallel=False,
                    amid_div_order="pr", amid_alpha=-5., amid_lam=.5, amid_div_name="fkl",
                    batch_size=2, num_workers=0, lm_data_dir="tiny", lm_coef=1.,
                    seed=10, dla_objective="gmd", dla_geo_weight=1., dla_eps=1e-8,
                    gmd_sigma=None, gmd_bandwidth=bandwidth,
                    gmd_sigma_scale=.5 if bandwidth == "adaptive" else .25,
                    gmd_num_samples=16 if bandwidth == "adaptive" else 4,
                    gmd_context_chunk_size=2, gmd_vocab_chunk_size=0, gmd_estimator="chain",
                    gmd_interp=interp, gmd_reverse_weight=reverse, gmd_fine_weight=fine,
                    gmd_kl_weight=weight, gmd_kl_weight_gamma=2., gmd_kl_weight_scale=.5, gmd_kl_weight_samples=4,
                    save=save, gradient_accumulation_steps=accumulation, student_temp=2.,
                    kd_ratio=1., init_threshold=0., replay_ratio="decreasing",
                    student_gen=True, capacity=10, model_type="gpt2", loss_eps=.1,
                    total_iters=2, epochs=3, mid_log_num=1, log_interval=1,
                    save_interval=2, eval_interval=2,
                )
                tokenizer = types.SimpleNamespace(save_pretrained=lambda path: None)
                datasets = {"train": TinyDataset(), "dev": TinyDataset(2), "pt_train": TinyDataset()}
                scheduler = types.SimpleNamespace(get_last_lr=lambda: [.001])
                with patch.object(torch.cuda, "synchronize", return_value=None):
                    trainer(args, tokenizer, engine, optimizer, scheduler, datasets,
                            torch.device("cpu"), teacher_model=teacher)
                self.assertEqual(engine.updates, 2)
                self.assertEqual(engine.microsteps, 2 * accumulation)
                self.assertFalse(torch.equal(before, student.get_output_embeddings().weight))
                self.assertTrue(all(p.grad is None for p in teacher.parameters()))
                records = [json.loads(x) for x in (Path(save) / "dla_metrics.jsonl").read_text().splitlines()]
                self.assertEqual([r["global_step"] for r in records], [1, 2])
                self.assertEqual([r["micro_step"] for r in records], [accumulation, 2*accumulation])
                self.assertEqual([r["micro_batches_per_rank"] for r in records], [accumulation]*2)
                self.assertTrue(all(r["gmd_bandwidth"] == bandwidth for r in records))
                if bandwidth == "fixed":
                    self.assertTrue(all(r["gmd_sigma_source"] == "calibrated" for r in records))
                    self.assertEqual(records[0]["gmd_sigma"], records[1]["gmd_sigma"])
                else:
                    self.assertTrue(all(r["gmd_sigma_source"] == "adaptive" for r in records))
                    self.assertTrue(all(r["gmd_sigma_std"] > 0 for r in records))
                    self.assertTrue(all(r["gmd_num_samples"] == 16 and r["gmd_sigma_scale"] == .5 for r in records))
                    self.assertTrue(all(r["gmd_sigma_fallback_fraction"] == 0 for r in records))
                for r in records:
                    self.assertTrue(math.isfinite(r["gmd_loss"]))
                    self.assertTrue(math.isfinite(r["gmd_grad_kd_rms"]))
                    self.assertEqual(r["dla_target"], "amid")
                    self.assertEqual(r["gmd_interp"], None if fine else interp)
                    self.assertEqual(r["gmd_fine_weight"], fine)
                    self.assertEqual(r["gmd_reverse_weight"], reverse)
                    self.assertEqual(r["gmd_kl_weight"], weight)
                    if weight == "none":
                        self.assertAlmostEqual(r["gmd_loss"], r["gmd_discrete_fkl"] + (fine or -interp)*r["gmd_posterior_kl"], places=5)
                        self.assertNotIn("gmd_omega_mean", r)
                    else:
                        self.assertGreater(r["gmd_omega_mean"], 0.)
                        self.assertGreater(r["gmd_loss"], r["gmd_discrete_fkl"])
                        self.assertLess(r["gmd_loss"], 3*r["gmd_discrete_fkl"])
                        self.assertTrue(-1. <= r["gmd_omega_kl_corr"] <= 1.)
                    self.assertAlmostEqual(r["gmd_geometry_ratio"], r["gmd_posterior_kl"]/r["gmd_discrete_fkl"])
                self.assertTrue((Path(save) / "2" / "config.json").exists())
                checkpoints = [json.loads(x) for x in (Path(save) / "checkpoint_metrics.jsonl").read_text().splitlines()]
                self.assertEqual(checkpoints, [{"step": 2, "rougeL": 1.0}])


if __name__ == "__main__":
    unittest.main(verbosity=2)
