"""Offline checkpoint selection and post-training upload tests."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from find_best_ckpt import select_best_checkpoint

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_FILES = ("dla_metrics.jsonl", "checkpoint_metrics.jsonl", "log.txt", "args.json")


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_exact_pairs_ignore_old_checkpoints_and_initial_validation(self):
        for step in [10, 20, 30, 40]:
            (self.root / str(step)).mkdir()
        (self.root / "log.txt").write_text("dev | {'rougeL': 99}\n")
        (self.root / "checkpoint_metrics.jsonl").write_text(
            '{"step": 10, "rougeL": 25}\n{"step": 30, "rougeL": 35}\n'
            '{"step": 50, "rougeL": 100}\n'
        )
        self.assertEqual(select_best_checkpoint(self.root), (30, 35))

    def test_legacy_run(self):
        for step in [10, 20]:
            (self.root / str(step)).mkdir()
        (self.root / "log.txt").write_text(
            "dev | {'rougeL': 99}\ndev | {'rougeL': 30}\ndev | {'rougeL': 25}\n"
        )
        self.assertEqual(select_best_checkpoint(self.root), (10, 30))

    def test_empty_manifest_cannot_select_stale_checkpoint(self):
        (self.root / "10").mkdir()
        (self.root / "log.txt").write_text("dev | {'rougeL': 99}\n")
        (self.root / "checkpoint_metrics.jsonl").touch()
        with self.assertRaisesRegex(ValueError, "no saved checkpoints with validation"):
            select_best_checkpoint(self.root)

    def prepare_launcher(self):
        tools_dir = self.root / "tools"
        tools_dir.mkdir()
        for name in ["find_best_ckpt.py", "upload_best_ckpt.py"]:
            shutil.copy(ROOT / "tools" / name, tools_dir)
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        (bin_dir / "python").symlink_to(sys.executable)
        launcher = bin_dir / "torchrun"
        launcher.write_text(f"#!{sys.executable}\n" + r'''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
assert args[args.index("--nproc_per_node") + 1] == "2"
assert "--hf-repo-id" not in args
if os.environ.get("FAIL_TRAIN"):
    sys.exit(42)
run = Path(args[args.index("--save") + 1])
run.mkdir(parents=True, exist_ok=True)
(run / "mock_train_args.json").write_text(json.dumps(args))
for step in [100, 200]:
    p = run / str(step)
    p.mkdir(parents=True, exist_ok=True)
    (p / "config.json").touch()
    (p / "model.safetensors").touch()
(run / "log.txt").write_text("dev | {'rougeL': 31}\ndev | {'rougeL': 29}\n")
if not os.environ.get("LEGACY_TRAIN"):
    (run / "checkpoint_metrics.jsonl").write_text('{"step":100,"rougeL":31}\n{"step":200,"rougeL":29}\n')
    (run / "dla_metrics.jsonl").write_text('{"global_step":100,"dla_grad_ratio":0.5}\n{"global_step":200,"dla_grad_ratio":0.8}\n')
    (run / "args.json").write_text('{"dla_geo_weight":2.0,"epochs":1}\n')
(run / "unrelated.txt").write_text("Do not upload unrelated training files")
''')
        launcher.chmod(0o755)
        (self.root / "huggingface_hub.py").write_text('''
import json, os

class HfApi:
    def create_repo(self, **kwargs):
        with open(os.environ["MOCK_HF_CALLS"], "a") as f:
            f.write(json.dumps(["create", kwargs]) + "\\n")
    def upload_folder(self, **kwargs):
        with open(os.environ["MOCK_HF_CALLS"], "a") as f:
            f.write(json.dumps(["upload", kwargs]) + "\\n")
        if os.environ.get("FAIL_UPLOAD"):
            raise RuntimeError("simulated network failure")
        return "fake commit"
''')
        return dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}",
                    MOCK_HF_CALLS=str(self.root / "hf_calls.jsonl"))

    def run_launcher(self, env, *extra, nolm=False):
        script = "train_0.1B_1.5B_nolm.sh" if nolm else "train_0.1B_1.5B.sh"
        return subprocess.run([
            "bash", str(ROOT / "scripts/gpt2/dlakd" / script),
            str(self.root), "2012", "2", "2.0", "8", "0.0001", "test", *extra,
        ], env=env, capture_output=True, text=True)

    def test_main_uses_wasd_assistant_defaults_and_distinct_path(self):
        result = self.run_launcher(self.prepare_launcher())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = next(self.root.glob("results/gpt2/train/0.1B_1.5B#dlakd/main_amid_gmd_chain_sigmaauto0.25_m8*"))
        args = json.loads((run / "mock_train_args.json").read_text())
        def last(flag):
            return [args[i + 1] for i, value in enumerate(args) if value == flag][-1]
        self.assertEqual(last("--type"), "adaptive-amid-dlakd")
        self.assertEqual(last("--dla-objective"), "gmd")
        self.assertEqual(last("--amid-alpha"), "-5")
        self.assertEqual(last("--amid-lam"), "0.5")
        self.assertEqual(last("--amid-div-order"), "pr")
        self.assertIn("--student-gen", args)
        self.assertIn("--lm-data-dir", args)
        self.assertTrue(last("--model-path").endswith("results/gpt2/train/init/gpt2-base"))

    def test_main_assistant_parameters_can_be_overridden(self):
        run = self.root / "override"
        result = self.run_launcher(self.prepare_launcher(), "--save", str(run),
                                   "--amid-alpha", "-3", "--amid-lam", "0")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        args = json.loads((run / "mock_train_args.json").read_text())
        self.assertEqual([args[i + 1] for i, x in enumerate(args) if x == "--amid-alpha"][-1], "-3")
        self.assertEqual([args[i + 1] for i, x in enumerate(args) if x == "--amid-lam"][-1], "0")

    def test_nolm_remains_standalone(self):
        result = self.run_launcher(self.prepare_launcher(), nolm=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = next(self.root.glob("results/gpt2/train/0.1B_1.5B#dlakd/nolm_gmd_chain_sigmaauto0.25_m8*"))
        args = json.loads((run / "mock_train_args.json").read_text())
        self.assertEqual(args[args.index("--type") + 1], "dlakd")
        self.assertEqual(args[args.index("--dla-objective") + 1], "gmd")
        self.assertTrue(args[args.index("--model-path") + 1].endswith("checkpoints/gpt2-base"))
        for flag in ("--amid-alpha", "--amid-lam", "--student-gen", "--lm-data-dir"):
            self.assertNotIn(flag, args)

    def test_legacy_objective_preserves_old_run_naming(self):
        result = self.run_launcher(self.prepare_launcher(), "--dla-objective", "legacy")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = next(self.root.glob("results/gpt2/train/0.1B_1.5B#dlakd/main_amid_beta2.0*"))
        args = json.loads((run / "mock_train_args.json").read_text())
        self.assertEqual(args[args.index("--dla-objective") + 1], "legacy")
        self.assertEqual(args[args.index("--dla-geo-weight") + 1], "2.0")

    def test_gmd_overrides_are_forwarded_and_named(self):
        result = self.run_launcher(self.prepare_launcher(), "--gmd-sigma", "0.05",
                                   "--gmd-estimator=direct", "--gmd-num-samples", "16",
                                   "--gmd-vocab-chunk-size", "2000")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = next(self.root.glob("results/gpt2/train/0.1B_1.5B#dlakd/main_amid_gmd_direct_sigma0.05_m16*"))
        args = json.loads((run / "mock_train_args.json").read_text())
        self.assertEqual(args[args.index("--gmd-sigma") + 1], "0.05")
        self.assertIn("--gmd-estimator=direct", args)
        self.assertEqual(args[args.index("--gmd-num-samples") + 1], "16")
        self.assertEqual(args[args.index("--gmd-vocab-chunk-size") + 1], "2000")

    def test_pipeline_wrappers_select_matching_hf_folders(self):
        # Intercept just the inner bash commands: no setup, training or network.
        mock_bin = self.root / "mock-bin"
        mock_bin.mkdir()
        mock_bash = mock_bin / "bash"
        mock_bash.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            'print(json.dumps({"args": sys.argv[1:], "objective": os.environ["DLA_OBJECTIVE"]}))\n'
        )
        mock_bash.chmod(0o755)
        for objective, custom, expected in (
                ("gmd", "", "gpt2-xl-to-base/v5_20epochs_gmd_amid"),
                ("legacy", "", "gpt2-xl-to-base/v4_20epochs_beta2000_amid"),
                ("gmd", "test/new-folder", "test/new-folder")):
            env = dict(os.environ, DLA_OBJECTIVE=objective, DLA_HF_FOLDER=custom,
                       PATH=f"{mock_bin}:{os.environ['PATH']}")
            for name in ("train.sh", "eval.sh"):
                with self.subTest(objective=objective, script=name, custom=custom):
                    result = subprocess.run(["/bin/bash", str(ROOT / "scripts/gpt2/dlakd" / name)],
                                            cwd=self.root, env=env, text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    data = json.loads(result.stdout)
                    self.assertEqual(data["objective"], objective)
                    args = data["args"]
                    self.assertEqual(args[args.index("--hf-folder") + 1], expected)

    def test_upload_once_after_success(self):
        env = self.prepare_launcher()
        custom_run = self.root / "custom run"
        result = self.run_launcher(env, "--hf-repo-id", "org/model", "--save", str(custom_run),
                                   "--hf-path-in-repo", "experiment", "--epochs", "1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = [json.loads(line) for line in (self.root / "hf_calls.jsonl").read_text().splitlines()]
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], ["create", {"repo_id": "org/model", "repo_type": "model", "private": False, "exist_ok": True}])
        self.assertEqual(calls[1][0], "upload")
        self.assertEqual(calls[1][1]["folder_path"], str(custom_run / "100"))
        self.assertEqual(calls[1][1]["path_in_repo"], "experiment")
        checkpoint = custom_run / "100"
        for filename in ANALYSIS_FILES:
            # Preserve the entire training history, including steps later
            # than the selected best checkpoint.
            self.assertEqual((checkpoint / filename).read_bytes(), (custom_run / filename).read_bytes())
            self.assertFalse((custom_run / "200" / filename).exists())
        self.assertFalse((checkpoint / "unrelated.txt").exists())
        self.assertEqual(json.loads((checkpoint / "best_checkpoint.json").read_text()), {
            "best_step": 100, "validation_rougeL": 31.0,
            "analysis_scope": "full_training_run", "analysis_files": list(ANALYSIS_FILES),
            "missing_analysis_files": [],
        })
        self.assertIsNone(calls[1][1]["ignore_patterns"])

    def test_legacy_run_uploads_available_logs_only(self):
        env = self.prepare_launcher()
        env["LEGACY_TRAIN"] = "1"
        custom_run = self.root / "legacy"
        result = self.run_launcher(env, "--hf-repo-id", "user/model", "--save", str(custom_run))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        checkpoint = custom_run / "100"
        metadata = json.loads((checkpoint / "best_checkpoint.json").read_text())
        self.assertEqual(metadata["analysis_files"], ["log.txt"])
        self.assertTrue((checkpoint / "log.txt").is_file())
        self.assertFalse((checkpoint / "dla_metrics.jsonl").exists())
        calls = [json.loads(line) for line in (self.root / "hf_calls.jsonl").read_text().splitlines()]
        self.assertEqual(set(calls[1][1]["ignore_patterns"]), set(ANALYSIS_FILES) - {"log.txt"})
        self.assertIn("Analysis file not found", result.stderr)

    def test_failed_upload_preserves_checkpoint_and_logs_for_retry(self):
        env = self.prepare_launcher()
        env["FAIL_UPLOAD"] = "1"
        custom_run = self.root / "failed upload"
        result = self.run_launcher(env, "--hf-repo-id", "org/model", "--save", str(custom_run))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Retry without retraining", result.stderr)
        for name in (*ANALYSIS_FILES, "best_checkpoint.json", "model.safetensors"):
            self.assertTrue((custom_run / "100" / name).is_file())

    def test_no_upload_without_option(self):
        result = self.run_launcher(self.prepare_launcher())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.root / "hf_calls.jsonl").exists())

    def test_public_repo_with_nested_hf_folder(self):
        env = self.prepare_launcher()
        result = self.run_launcher(env, "--hf-repo-id", "org/model", "--hf-public",
                                   "--hf-folder", "gpt2-xl-to-base/beta2")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = [json.loads(line) for line in (self.root / "hf_calls.jsonl").read_text().splitlines()]
        self.assertFalse(calls[0][1]["private"])
        self.assertEqual(calls[1][1]["path_in_repo"], "gpt2-xl-to-base/beta2")

    def test_private_opt_in(self):
        env = self.prepare_launcher()
        result = self.run_launcher(env, "--hf-repo-id", "org/model", "--hf-private")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = [json.loads(line) for line in (self.root / "hf_calls.jsonl").read_text().splitlines()]
        self.assertTrue(calls[0][1]["private"])

    def test_no_upload_after_training_failure(self):
        env = self.prepare_launcher()
        env["FAIL_TRAIN"] = "1"
        result = self.run_launcher(env, "--hf-repo-id", "org/model")
        self.assertEqual(result.returncode, 42, result.stdout + result.stderr)
        self.assertFalse((self.root / "hf_calls.jsonl").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
