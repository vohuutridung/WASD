"""CPU reference checks for PG, including the GPT-2 launcher and training loop."""
import argparse
import importlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

if __package__:
    from . import test_gmd_pipeline as pipeline
else:
    import test_gmd_pipeline as pipeline

ROOT = pipeline.ROOT
pg = importlib.import_module("_gmd_pipeline_test.probability_gradient")


def dense_loss(p, r, ab=None):
    """KL(p || r), or the AB divergence as written in losses.amid, for each token."""
    if ab is None:
        return (p * (p.log() - r.log())).sum(-1)
    a, b = ab
    return -((p**a * r**b).sum(-1) - a / (a + b) * (p**(a + b)).sum(-1)
             - b / (a + b) * (r**(a + b)).sum(-1)) / (a * b)


def amid_gradient(student, teacher, temperature, lam, ab=None):
    """d loss / d student for each token, from dense autograd (alpha=-5 is power 3)."""
    with torch.enable_grad():
        z = student.detach().clone().requires_grad_()
        p, q = teacher.detach().softmax(-1), (z / temperature).softmax(-1)
        r = F.normalize((lam * p**3 + (1 - lam) * q**3)**(1/3), p=1, dim=-1)
        return torch.autograd.grad(dense_loss(p, r, ab).sum(), z)[0]


@torch.no_grad()
def dense_weights(student, teacher, labels, rule, temperature=2., amid_lam=None, ab=None):
    """Independent small-batch oracle using the full token cosine matrix."""
    valid = labels != -100
    rows = valid.nonzero()[:, 0]
    groups = (rows[:, None] == rows.unique()).to(student)
    sizes = groups.sum(0)
    if len(sizes) < 2 or rule == "uniform":
        return valid.to(student)
    if amid_lam is None:
        direction = (student[valid] / temperature).softmax(-1) - teacher[valid].softmax(-1)
    else:
        direction = amid_gradient(student[valid], teacher[valid], temperature, amid_lam, ab)
    unit = F.normalize(direction, dim=-1)
    affinities = (unit @ unit.T) @ (groups / sizes)
    if rule == "pairwise":
        w = valid.to(student)
        if len(sizes) < 3:
            return w
        for i, a in enumerate(rows.unique()):
            x = affinities[rows == a][:, torch.arange(len(sizes)) != i]
            if len(x) > 1:
                diff = x[:, None] - x[None, :]
                var, mean = torch.var_mean(diff, dim=-1, unbiased=False)
                c = mean / (mean.square() + var).sqrt().clamp_min(1e-12)
                w[a, valid[a]] += .5 * c.sum(1) / (len(x) - 1)
        return w
    others = affinities * (1 - groups)
    score = others.sum(1) / (len(sizes) - 1)

    def center_of(x):
        return groups @ ((groups.T @ x) / sizes)

    if rule == "mean":
        score = (others @ sizes) / ((1 - groups) @ sizes)
    elif rule == "center":
        score = score - center_of(score)
    elif rule == "tangent":
        own = (affinities * groups).sum(1)
        score = score - own * center_of(score) / center_of(own).clamp_min(1e-12)
    tilt = torch.tanh(score / (score.square().mean().sqrt() + 1e-12))
    w = torch.zeros_like(labels, dtype=student.dtype)
    w[valid] = 1 + .5 * (tilt - center_of(tilt))
    return w


class PGTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)
        self.z, self.t = [torch.randn(4, 5, 13, dtype=torch.double, requires_grad=True) for _ in range(2)]
        self.y = torch.tensor([[1, 2, -100, 3, 4], [-100]*5, [3, 4, -100, -100, -100], [1, 2, 3, -100, -100]])

    def test_rules_match_dense_gram_and_preserve_row_mass(self):
        for rule in ("uniform", "mean", "doc", "center", "tangent", "pairwise"):
            for chunk in (1, 3, 128):
                w = pg.probability_weights(self.z, self.t, self.y, rule=rule, chunk_size=chunk)
                torch.testing.assert_close(w, dense_weights(self.z, self.t, self.y, rule))
                torch.testing.assert_close(w.sum(1), self.y.ne(-100).sum(1).double())
                self.assertFalse(w.requires_grad)
                self.assertTrue(((w >= 0) & (w <= 2)).all())

    def test_amid_direction_matches_the_training_gradient(self):
        for rule in ("uniform", "mean", "doc", "center", "tangent"):
            for temp in (1., 2.):
                for chunk in (1, 3, 128):
                    w = pg.probability_weights(self.z, self.t, self.y, rule=rule, chunk_size=chunk,
                                               student_temp=temp, direction="amid", amid_lam=.5)
                    torch.testing.assert_close(
                        w, dense_weights(self.z, self.t, self.y, rule, temp, amid_lam=.5))
                    torch.testing.assert_close(w.sum(1), self.y.ne(-100).sum(1).double())
                    self.assertFalse(w.requires_grad)
                    self.assertTrue(((w >= 0) & (w <= 2)).all())

    def test_amid_direction_against_residual(self):
        def weights(**kwargs):
            return pg.probability_weights(self.z, self.t, self.y, **kwargs)
        # The default is unchanged, and ignores the AMiD settings.
        torch.testing.assert_close(weights(direction="residual", amid_lam=.5), weights(), rtol=0, atol=0)
        # Without the teacher in the mixture both are the gradient of KL(p || q).
        torch.testing.assert_close(weights(direction="amid", amid_lam=0.), weights(), rtol=0, atol=0)
        self.assertGreater((weights(direction="amid", amid_lam=.5) - weights()).abs().max().item(), .01)
        # r=p does not depend on the student.
        torch.testing.assert_close(weights(direction="amid", amid_lam=1.), self.y.ne(-100).double())

    def test_amid_direction_ignores_rounding_error(self):
        for dtype in (torch.float32, torch.float64):
            # Zero true gradient for every token.
            t = self.t.detach().to(dtype)
            w = pg.probability_weights(t * 2, t, self.y, direction="amid", amid_lam=.5)
            torch.testing.assert_close(w, self.y.ne(-100).to(dtype), rtol=0, atol=0)

    def test_amid_direction_with_masked_vocabulary(self):
        z, t = self.z.detach().float(), self.t.detach().float()
        z[..., -2:] = t[..., -2:] = -torch.inf
        w = pg.probability_weights(z, t, self.y, direction="amid", amid_lam=.5)
        self.assertTrue(w.isfinite().all())
        torch.testing.assert_close(w, pg.probability_weights(
            z[..., :-2], t[..., :-2], self.y, direction="amid", amid_lam=.5))

    def test_amid_direction_loss_uses_its_own_weights(self):
        for reduction in ("sample", "token"):
            w = dense_weights(self.z, self.t, self.y, "tangent", 2., amid_lam=.5)
            n = self.y.ne(-100).sum(1, keepdim=True)
            if reduction == "sample":
                w = w * n.sum() / (n.gt(0).sum() * n.clamp_min(1))
            expected = pipeline.dla.dlakd(self.z, self.t, self.y, beta=0, student_temp=2.,
                                          amid_lam=.5, token_weights=w)
            actual, _ = pg.pg_loss(self.z, self.t, self.y, chunk_size=2, amid_lam=.5,
                                   reduction=reduction, direction="amid")
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(*[torch.autograd.grad(x, self.z)[0] for x in (actual, expected)])

    def test_ab_loss_weights_and_gradient_against_dense_autograd(self):
        for ab in ((.2, .7), (.5, .5), (1., .3)):
            for lam in (0., .1, .5):
                for direction in ("residual", "amid"):
                    for temp in (1., 2.):
                        w = dense_weights(self.z, self.t, self.y, "tangent", temp,
                                          amid_lam=lam if direction == "amid" else None, ab=ab)
                        kwargs = dict(chunk_size=2, student_temp=temp, amid_lam=lam, direction=direction, ab=ab)
                        torch.testing.assert_close(pg.probability_weights(self.z, self.t, self.y, **kwargs), w)
                        p, q = self.t.detach().softmax(-1), (self.z / temp).softmax(-1)
                        r = F.normalize((lam * p**3 + (1 - lam) * q**3)**(1/3), p=1, dim=-1)
                        expected = (w * dense_loss(p, r, ab)).sum() / self.y.ne(-100).sum()
                        actual, _ = pg.pg_loss(self.z, self.t, self.y, reduction="token", **kwargs)
                        torch.testing.assert_close(actual, expected)
                        torch.testing.assert_close(*[torch.autograd.grad(x * 8, self.z)[0] for x in (actual, expected)])

    def test_ab_edge_cases(self):
        kwargs = dict(rule="uniform", reduction="token", amid_lam=.5)
        # alpha -> 1, beta -> 0 is KL(p || r).
        kl = pg.pg_loss(self.z, self.t, self.y, **kwargs)[0]
        near = pg.pg_loss(self.z, self.t, self.y, ab=(1., 1e-6), **kwargs)[0]
        torch.testing.assert_close(near, kl, rtol=1e-4, atol=1e-6)
        kwargs = dict(reduction="token", amid_lam=.5, direction="amid", ab=(.2, .7))
        # Equal distributions: no loss, no gradient, uniform weights.
        t = self.t.detach().float()
        z = (t * 2).requires_grad_()
        loss, stats = pg.pg_loss(z, t, self.y, **kwargs)
        self.assertAlmostEqual(loss.item(), 0., places=5)
        self.assertLess(torch.autograd.grad(loss, z)[0].abs().max().item(), 1e-6)
        self.assertAlmostEqual(stats[3].item(), 0., places=6)
        # Tokens with no mass on either side do not count.
        z, t = self.z.detach().float(), self.t.detach().float()
        z[..., -2:] = t[..., -2:] = -torch.inf
        z.requires_grad_()
        loss, _ = pg.pg_loss(z, t, self.y, **kwargs)
        torch.testing.assert_close(loss, pg.pg_loss(z[..., :-2], t[..., :-2], self.y, **kwargs)[0])
        self.assertTrue(torch.autograd.grad(loss, z)[0].isfinite().all())
        for bad in ((0., .7), (.2, float("nan")), (.2, -1.)):
            with self.assertRaises(ValueError):
                pg.pg_loss(self.z, self.t, self.y, ab=bad)

    def test_kl_and_gradient_against_dense_autograd(self):
        for lam in (0., .5):
            for reduction in ("sample", "token"):
                for temp in (1., 2.):
                    w = dense_weights(self.z, self.t, self.y, "tangent", temp)
                    p, q = self.t.detach().softmax(-1), (self.z / temp).softmax(-1)
                    # AMiD alpha=-5 gives power 3.
                    r = F.normalize((lam * p**3 + (1 - lam) * q**3)**(1/3), p=1, dim=-1)
                    weighted = w * (p * (p.log() - r.log())).sum(-1)
                    n = self.y.ne(-100).sum(1)
                    expected = ((weighted.sum(1)[n > 0] / n[n > 0]).mean() if reduction == "sample"
                                else weighted.sum() / n.sum())
                    actual, stats = pg.pg_loss(self.z, self.t, self.y, chunk_size=2, student_temp=temp,
                                               amid_lam=lam, reduction=reduction)
                    torch.testing.assert_close(actual, expected)
                    grad = torch.autograd.grad(actual * 8, (self.z, self.t), allow_unused=True)
                    torch.testing.assert_close(grad[0], torch.autograd.grad(expected * 8, self.z)[0])
                    self.assertIsNone(grad[1])
                    self.assertEqual(stats[:2].tolist(), [9, 3])

    def test_pairwise_token_amid_and_gradient(self):
        w = dense_weights(self.z, self.t, self.y, "pairwise")
        self.assertTrue(((w[self.y != -100] >= .5) & (w[self.y != -100] <= 1.5)).all())
        self.assertGreater(w[self.y != -100].std().item(), 0.)
        p, q = self.t.detach().softmax(-1), (self.z / 2).softmax(-1)
        r = F.normalize((.5 * p**3 + .5 * q**3)**(1/3), p=1, dim=-1)
        expected = (w * (p * (p.log() - r.log())).sum(-1)).sum() / self.y.ne(-100).sum()
        actual, _ = pg.pg_loss(self.z, self.t, self.y, rule="pairwise", reduction="token",
                               student_temp=2., amid_alpha=-5., amid_lam=.5, chunk_size=2)
        torch.testing.assert_close(actual, expected)
        dz, dt = torch.autograd.grad(actual, (self.z, self.t), allow_unused=True)
        torch.testing.assert_close(dz, torch.autograd.grad(expected, self.z)[0])
        self.assertIsNone(dt)

    def test_pairwise_ties_single_token_and_too_few_peers(self):
        y = self.y.clone()
        y[2, 1:] = -100
        w = pg.probability_weights(self.z, self.t, y, rule="pairwise")
        self.assertEqual(w[2, 0].item(), 1.)
        torch.testing.assert_close(w, dense_weights(self.z, self.t, y, "pairwise"))
        ties = pg.probability_weights(2 * self.t, self.t, y, rule="pairwise")
        torch.testing.assert_close(ties, y.ne(-100).double())
        y[2] = -100
        w = pg.probability_weights(self.z, self.t, y, rule="pairwise")
        torch.testing.assert_close(w, y.ne(-100).double())

    def test_uniform_token_matches_existing_amid_kl(self):
        base = pipeline.dla.dlakd(self.z, self.t, self.y, beta=0, student_temp=2., amid_lam=.5)
        loss, _ = pg.pg_loss(self.z, self.t, self.y, alpha=0, reduction="token", amid_lam=.5)
        torch.testing.assert_close(loss, base)
        torch.testing.assert_close(torch.autograd.grad(loss, self.z)[0], torch.autograd.grad(base, self.z)[0])

    def test_empty_singleton_and_zero_error(self):
        y = self.y.clone()
        torch.testing.assert_close(pg.probability_weights(self.t * 2, self.t, y), y.ne(-100).double())
        y[1:] = -100
        torch.testing.assert_close(pg.probability_weights(self.z, self.t, y), y.ne(-100).double())
        y[:] = -100
        loss, stats = pg.pg_loss(self.z, self.t, y)
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(self.z.grad.abs().sum().item(), 0)
        self.assertEqual(stats.sum().item(), 0)

    def test_bfloat16_and_masked_nan(self):
        z = self.z.detach().bfloat16()
        z[self.y == -100] = torch.nan
        z.requires_grad_()
        for direction in ("residual", "amid"):
            z.grad = None
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss, _ = pg.pg_loss(z, self.t.bfloat16(), self.y, amid_lam=.5, direction=direction)
            loss.backward()
            self.assertTrue(loss.isfinite() and z.grad.isfinite().all())
            self.assertEqual(z.grad[self.y == -100].abs().sum().item(), 0)

    def test_invalid_config(self):
        for kwargs in (dict(alpha=.51), dict(rule="bad"), dict(chunk_size=0),
                       dict(student_temp=0), dict(reduction="bad"), dict(direction="bad"),
                       dict(direction="amid", amid_lam=1.5), dict(direction="amid", amid_alpha=float("nan"))):
            with self.assertRaises(ValueError):
                pg.pg_loss(self.z, self.t, self.y, **kwargs)
        with self.assertRaises(ValueError):
            pg.pg_loss(self.z, self.t[:, :, :-1], self.y)

    def test_train_loop(self):
        for direction, ab in (("residual", None), ("amid", None), ("amid", [.2, .7])):
            with self.subTest(direction=direction, ab=ab):
                self.check_train_loop(direction, ab)

    def check_train_loop(self, direction, ab):
        config = dict(vocab_size=23, n_positions=16, n_head=2, bos_token_id=0, eos_token_id=1)
        teacher = pipeline.GPT2LMHeadModel(pipeline.GPT2Config(n_embd=16, n_layer=2, **config))
        student = pipeline.GPT2LMHeadModel(pipeline.GPT2Config(n_embd=8, n_layer=1, **config))
        optimizer = torch.optim.SGD(student.parameters(), lr=.001)
        engine = pipeline.TinyEngine(student, optimizer, 2)
        trainer = pipeline.load_training_functions()
        trainer.__globals__.update(pg_loss=pg.pg_loss, PGWindow=pg.PGWindow,
                                   teacher_forward_with_dla=unittest.mock.Mock(side_effect=AssertionError))
        with tempfile.TemporaryDirectory() as save:
            args = types.SimpleNamespace(
                type="adaptive-amid-dlakd", teacher_model_path="tiny", model_parallel=False,
                amid_div_order="pr", amid_alpha=-5., amid_lam=.5, amid_div_name="fkl",
                batch_size=3, num_workers=0, lm_data_dir="tiny", lm_coef=1.,
                dla_objective="pg", dla_geo_weight=1., pg_alpha=.5, pg_rule="tangent",
                pg_direction=direction, pg_ab=ab,
                pg_reduction="sample", pg_chunk_size=2, student_temp=2.,
                save=save, gradient_accumulation_steps=2, kd_ratio=1., init_threshold=0.,
                replay_ratio="decreasing", student_gen=True, capacity=10, model_type="gpt2",
                loss_eps=.1, total_iters=1, epochs=1, mid_log_num=-1, log_interval=4,
                save_interval=1, eval_interval=1,
            )
            tokenizer = types.SimpleNamespace(save_pretrained=lambda path: None)
            datasets = {name: pipeline.TinyDataset() for name in ("train", "dev", "pt_train")}
            scheduler = types.SimpleNamespace(get_last_lr=lambda: [.001])
            with patch.object(torch.cuda, "synchronize", return_value=None):
                trainer(args, tokenizer, engine, optimizer, scheduler, datasets,
                        torch.device("cpu"), teacher_model=teacher)
            record = json.loads((Path(save) / "dla_metrics.jsonl").read_text())
            self.assertEqual(engine.updates, 1)
            self.assertEqual(record["pg_valid_samples"], 6)
            self.assertEqual(record["supervised_tokens"], 18)
            self.assertEqual(record["pg_reduction"], "sample")
            self.assertEqual((record["pg_direction"], record["pg_ab"]), (direction, ab))
            self.assertAlmostEqual(record["pg_weight_mean"], 1., places=5)
            self.assertGreater(record["pg_weight_std"], 0.)
            self.assertGreater(record["kd_loss"], 0.)
            self.assertTrue(record["partial_window"])
            self.assertTrue((Path(save) / "1/config.json").exists())
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_train_script(self):
        # The default keeps the names of the earlier runs.
        for direction, ab, tag in ((None, None, ""), ("amid", None, "_amidgrad"),
                                   ("amid", "0.2 0.7", "_amidgrad_ab0.2-0.7")):
            with self.subTest(direction=direction, ab=ab):
                self.check_train_script(direction, ab, tag)

    def check_train_script(self, direction, ab, tag):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "scripts").symlink_to(ROOT / "scripts")
            for name in ("torchrun", "python"):
                script = root / name
                script.write_text('#!/bin/bash\necho "$@" >> ' + name + '.log\n')
                script.chmod(0o755)
            env = dict(os.environ, PATH=f"{folder}:{os.environ['PATH']}", PG_RULES="tangent mean",
                       PG_ALPHA="0.5", PG_REDUCTION="sample", DLA_SETTING="main")
            env.pop("PG_DIRECTION", None)
            env.pop("PG_AB", None)
            bad = subprocess.run(["bash", "scripts/gpt2/pg/train.sh"], cwd=root, capture_output=True,
                                 env=dict(env, PG_DIRECTION="bad"))
            self.assertEqual(bad.returncode, 2)
            self.assertFalse((root / "torchrun.log").exists())
            if direction:
                env["PG_DIRECTION"] = direction
            if ab:
                env["PG_AB"] = ab
            env.pop("PG_HF_REPO", None)
            # A local-only run with extra flags does not upload.
            subprocess.run(["bash", "scripts/gpt2/pg/train.sh", "--total-iters", "60"], cwd=root,
                           env=dict(env, PG_HF_REPO="", PG_RULES="tangent"), check=True, capture_output=True)
            self.assertIn("--total-iters 60", (root / "torchrun.log").read_text())
            self.assertFalse((root / "python.log").exists())
            (root / "torchrun.log").unlink()
            subprocess.run(["bash", "scripts/gpt2/pg/train.sh"], cwd=root, env=env,
                           check=True, capture_output=True, text=True)
            with patch.dict(sys.modules, deepspeed=types.ModuleType("deepspeed")):
                args = runpy.run_path(str(ROOT / "arguments.py"))
            parser = args["add_dla_args"](argparse.ArgumentParser())
            runs = (root / "torchrun.log").read_text().splitlines()
            uploads = (root / "python.log").read_text().splitlines()
            self.assertEqual((len(runs), len(uploads)), (2, 2))
            for rule, cmd, upload in zip(("tangent", "mean"), runs, uploads):
                parsed, _ = parser.parse_known_args(cmd.split())
                self.assertEqual((parsed.dla_objective, parsed.pg_rule, parsed.pg_reduction), ("pg", rule, "sample"))
                self.assertEqual(parsed.pg_direction, direction or "residual")
                self.assertEqual(parsed.pg_ab, [.2, .7] if ab else None)
                self.assertIn(f"_{rule}{tag}_a0.5_sample ", cmd)
                for flag in ("--student-temp 2.0", "--type adaptive-amid-dlakd", "--epochs 20",
                             "--batch-size 16", "--lr 0.0001", "--gradient-accumulation-steps 2",
                             "--amid-alpha -5 --amid-lam 0.5", "main_amid_pg_"):
                    self.assertIn(flag, cmd)
                self.assertIn("--repo-id sonspeed/DLA-KD", upload)
                self.assertIn(f"--path-in-repo gpt2-xl-to-base/pg/20epochs_amid_t2_{rule}{tag}_a0.5_sample", upload)


    def test_medium_student_changes_only_the_student(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "scripts").symlink_to(ROOT / "scripts")
            for name in ("torchrun", "python"):
                stub = root / name
                stub.write_text('#!/bin/bash\necho "$@" >> ' + name + '.log\n')
                stub.chmod(0o755)
            env = dict(os.environ, PATH=f"{folder}:{os.environ['PATH']}", PG_RULES="tangent", PG_AB="0.2 0.7",
                       PG_DIRECTION="amid", PG_ALPHA="0.5", PG_REDUCTION="token", DLA_SETTING="main")
            for name in ("PG_HF_REPO", "PG_STUDENT", "DLA_STUDENT"):
                env.pop(name, None)
            launch = lambda **extra: subprocess.run(["bash", "scripts/gpt2/pg/train.sh"], cwd=root,
                                                    env=dict(env, **extra), capture_output=True).returncode
            self.assertEqual(launch(PG_STUDENT="0.2B"), 2)
            self.assertFalse((root / "torchrun.log").exists())
            self.assertEqual((launch(), launch(PG_STUDENT="0.3B")), (0, 0))
            base, medium = (root / "torchrun.log").read_text().splitlines()
            self.assertIn("results/gpt2/train/init/gpt2-medium --ckpt-name gpt2-medium", medium)
            self.assertEqual(medium, base.replace("gpt2-base", "gpt2-medium").replace("0.1B_1.5B#", "0.3B_1.5B#")
                             .replace("--eval-batch-size 64", "--eval-batch-size 32"))
            base, medium = (root / "python.log").read_text().splitlines()
            self.assertIn("gpt2-xl-to-medium/pg/20epochs_amid_t2_tangent_amidgrad_ab0.2-0.7_a0.5_token", medium)
            self.assertEqual(medium, base.replace("xl-to-base", "xl-to-medium").replace("0.1B_1.5B#", "0.3B_1.5B#"))

    def test_pairwise_launcher_matches_tangent_token(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "scripts").symlink_to(ROOT / "scripts")
            for name in ("torchrun", "python"):
                stub = root / name
                stub.write_text('#!/bin/bash\necho "$@" >> ' + name + '.log\n')
                stub.chmod(0o755)
            env = dict(os.environ, PATH=f"{folder}:{os.environ['PATH']}", PG_RULES="tangent",
                       PG_DIRECTION="residual", PG_ALPHA="0.5", PG_REDUCTION="token")
            env.pop("PG_HF_REPO", None)
            env.pop("PG_AB", None)
            for launcher in ("train.sh", "train_pairwise.sh"):
                subprocess.run(["bash", "scripts/gpt2/pg/" + launcher], cwd=root, env=env,
                               check=True, capture_output=True)
                env.update(PG_RULES="mean", PG_REDUCTION="sample", PG_DIRECTION="amid")
            for name in ("torchrun", "python"):
                a, b = (root / (name + ".log")).read_text().splitlines()
                self.assertEqual(b, a.replace("tangent", "pairwise"))
                self.assertIn("pairwise_a0.5_token", b)
            with patch.dict(sys.modules, deepspeed=types.ModuleType("deepspeed")):
                args = runpy.run_path(str(ROOT / "arguments.py"))
            parser = args["add_dla_args"](argparse.ArgumentParser())
            cmd = (root / "torchrun.log").read_text().splitlines()[1]
            parsed, _ = parser.parse_known_args(cmd.split())
            self.assertEqual((parsed.pg_rule, parsed.pg_reduction), ("pairwise", "token"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
