"""Offline integration tests for the WASD setup/train/upload runner."""
import ast
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from typing import Optional
from unittest.mock import Mock
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]


class WasdRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in (
            "run_all_wasd.sh",
            "scripts/gpt2/wasd/setup_0.1B.sh",
            "scripts/gpt2/wasd/setup_0.3B.sh",
            "scripts/gpt2/wasd/train.sh",
            "scripts/gpt2/wasd/train_0.1B_1.5B.sh",
            "scripts/gpt2/wasd/train_0.3B_1.5B.sh",
            "scripts/gpt2/dlakd/setup.sh",
            "scripts/gpt2/dlakd/setup_0.3B.sh",
            "tools/upload_best_ckpt.py",
            "tools/find_best_ckpt.py",
            "modal_commit.py",
        ):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, target)

        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        (bin_dir / "python").symlink_to(sys.executable)
        for name in ("python3", "hf"):
            command = bin_dir / name
            command.write_text('#!/bin/bash\necho "$(basename "$0") $*" >> setup.log\n')
            command.chmod(0o755)
        torchrun = bin_dir / "torchrun"
        torchrun.write_text(f"#!{sys.executable}\n" + '''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
if os.environ.get("FAIL_TRAIN"):
    sys.exit(42)
assert os.environ["DLAKD_AUTO_RESUME"] == os.environ.get("WASD_AUTO_RESUME", "0")
run = Path(args[args.index("--save") + 1])
run.mkdir(parents=True, exist_ok=True)
Path("train_args.json").write_text(json.dumps(args))
for step in (10, 20):
    checkpoint = run / str(step)
    checkpoint.mkdir()
    (checkpoint / "config.json").touch()
    (checkpoint / "pytorch_model.bin").touch()
(run / "checkpoint_metrics.jsonl").write_text(
    '{"step":10,"rougeL":30}\\n{"step":20,"rougeL":28}\\n')
(run / "log.txt").write_text("complete training log")
(run / "args.json").write_text("{}")
''')
        torchrun.chmod(0o755)
        (self.root / "huggingface_hub.py").write_text('''
import json, os
class HfApi:
    def create_repo(self, **kwargs):
        pass
    def upload_folder(self, **kwargs):
        with open("upload.jsonl", "a") as file:
            file.write(json.dumps(kwargs) + "\\n")
        if os.environ.get("FAIL_UPLOAD"):
            raise RuntimeError("upload failed")
        return "mock commit"
''')
        self.env = dict(
            {k: v for k, v in os.environ.items() if not k.startswith("WASD_")},
            PATH=f"{bin_dir}:{os.environ['PATH']}",
            PYTHONPATH=str(self.root),
            HF_TOKEN="offline-test-token",
            DLAKD_AUTO_RESUME="1",
            PYTHONDONTWRITEBYTECODE="1",
        )

    def run_pipeline(self, *args, **env):
        return subprocess.run(
            ["bash", str(self.root / "run_all_wasd.sh"), *args],
            cwd=self.root, env=dict(self.env, **env), capture_output=True, text=True,
        )

    def test_default_recipe_and_best_checkpoint_upload(self):
        result = self.run_pipeline()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        setup = (self.root / "setup.log").read_text()
        self.assertIn("MiniLLM/init-gpt2-340M", setup)
        self.assertIn("MiniLLM/openwebtext-processed", setup)
        args = json.loads((self.root / "train_args.json").read_text())
        expected = {
            "--type": "adaptive-amid", "--amid-div-name": "sink",
            "--amid-div-order": "pr", "--amid-alpha": "-5", "--amid-lam": "0.5",
            "--wd-cost-dim": "8", "--wd-epsilon": "0.001", "--wd-max-iter": "10",
            "--wd-lambda": "100", "--student-temp": "2",
            "--epochs": "20", "--batch-size": "8", "--gradient-accumulation-steps": "4",
        }
        for key, value in expected.items():
            self.assertEqual([args[i + 1] for i, item in enumerate(args) if item == key][-1], value)
        self.assertIn("--lm-data-dir", args)
        self.assertIn("--student-gen", args)
        calls = (self.root / "upload.jsonl").read_text().splitlines()
        self.assertEqual(len(calls), 1)
        upload = json.loads(calls[0])
        self.assertEqual(upload["repo_id"], "vohuutridung/DLA-KD")
        self.assertEqual(upload["path_in_repo"], "gpt2-xl-to-medium/wasd_20epochs")
        checkpoint = self.root / upload["folder_path"]
        self.assertEqual(checkpoint.name, "10")
        self.assertTrue((checkpoint / "log.txt").is_file())
        self.assertTrue((checkpoint / "args.json").is_file())

    def test_base_recipe_and_separate_upload_folder(self):
        result = self.run_pipeline("0.1B")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        setup = (self.root / "setup.log").read_text()
        self.assertIn("MiniLLM/init-gpt2-120M", setup)
        self.assertNotIn("MiniLLM/init-gpt2-340M", setup)
        args = json.loads((self.root / "train_args.json").read_text())
        expected = {
            "--ckpt-name": "gpt2-base", "--type": "adaptive-amid",
            "--amid-div-name": "sink", "--batch-size": "16",
            "--gradient-accumulation-steps": "2", "--eval-batch-size": "64",
            "--epochs": "20", "--wd-lambda": "100",
        }
        for key, value in expected.items():
            self.assertEqual([args[i + 1] for i, item in enumerate(args) if item == key][-1], value)
        upload = json.loads((self.root / "upload.jsonl").read_text())
        self.assertEqual(upload["path_in_repo"], "gpt2-xl-to-base/wasd_20epochs")
        self.assertIn("0.1B_1.5B#wasd", upload["folder_path"])
        self.assertEqual(Path(upload["folder_path"]).name, "10")

    def test_invalid_size_fails_before_setup_or_training(self):
        result = self.run_pipeline("0.2B")
        self.assertEqual(result.returncode, 2)
        self.assertFalse((self.root / "setup.log").exists())
        self.assertFalse((self.root / "train_args.json").exists())

    def test_skip_setup_and_batch_overrides(self):
        result = self.run_pipeline(WASD_SKIP_SETUP="1", WASD_BATCH_SIZE="32", WASD_GRAD_ACC="1",
                                   WASD_HF_FOLDER="medium/custom")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.root / "setup.log").exists())
        args = json.loads((self.root / "train_args.json").read_text())
        self.assertEqual(args[args.index("--batch-size") + 1], "32")
        self.assertEqual(json.loads((self.root / "upload.jsonl").read_text())["path_in_repo"], "medium/custom")

    def test_failed_training_never_uploads(self):
        result = self.run_pipeline(WASD_SKIP_SETUP="1", FAIL_TRAIN="1")
        self.assertEqual(result.returncode, 42, result.stdout + result.stderr)
        self.assertFalse((self.root / "upload.jsonl").exists())

    def test_modal_setup_marker_and_resume_opt_in(self):
        marker = self.root / "setup-complete"
        options = dict(WASD_AUTO_RESUME="1", DLAKD_MODAL_SETUP_MARKER=str(marker),
                       WASD_BATCH_SIZE="8", WASD_GRAD_ACC="4")
        first = self.run_pipeline("0.1B", FAIL_TRAIN="1", **options)
        self.assertEqual(first.returncode, 42, first.stderr)
        self.assertTrue(marker.is_file())
        setup = (self.root / "setup.log").read_text()
        self.assertEqual(setup.count("modal_commit.py"), 2)
        second = self.run_pipeline("0.1B", **options)
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertEqual((self.root / "setup.log").read_text(), setup)
        self.assertIn("Reusing WASD setup from Modal Volume", second.stdout)
        args = json.loads((self.root / "train_args.json").read_text())
        self.assertEqual([args[i + 1] for i, a in enumerate(args) if a == "--gradient-accumulation-steps"][-1], "4")

    def test_failed_upload_preserves_checkpoint_and_prints_retry(self):
        result = self.run_pipeline(WASD_SKIP_SETUP="1", FAIL_UPLOAD="1")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Retry without retraining", result.stderr)
        upload = json.loads((self.root / "upload.jsonl").read_text())
        self.assertTrue((self.root / upload["folder_path"] / "pytorch_model.bin").is_file())


class ModalRecipeTests(unittest.TestCase):
    def test_recipe_selection(self):
        # No Modal installation or remote GPU needed: exercise the actual
        # local/remote recipe functions from the launcher.
        tree = ast.parse((ROOT / "run_modal.py").read_text())
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in {"_recipe", "_wasd_recipe"}]
        namespace = {"SCRIPT": "run_all.sh", "SCRIPT_ARGS": [], "re": re}
        exec(compile(ast.Module(body=functions, type_ignores=[]), "run_modal.py", "exec"), namespace)
        recipe = namespace["_recipe"]
        self.assertEqual(recipe("test", "", None, None), ("run_all.sh", [], {}))
        script, args, env = recipe("test", "0.1B", None, None)
        self.assertEqual((script, args), ("run_all_wasd.sh", ["0.1B"]))
        self.assertEqual((env["WASD_BATCH_SIZE"], env["WASD_GRAD_ACC"]), ("8", "4"))
        self.assertEqual(env["WASD_AUTO_RESUME"], "1")
        self.assertEqual(env["WASD_HF_FOLDER"], "gpt2-xl-to-base/wasd_modal_test")
        _, _, env = recipe("two", "0.3B", 16, None)
        self.assertEqual((env["WASD_BATCH_SIZE"], env["WASD_GRAD_ACC"]), ("16", "2"))
        self.assertEqual(env["WASD_HF_FOLDER"], "gpt2-xl-to-medium/wasd_modal_two")
        for size, folder in (("0.1B", "gpt2-xl-to-base"), ("0.3B", "gpt2-xl-to-medium")):
            _, _, env = recipe("custom", size, 32, 1, "wasd_v2_20epochs")
            self.assertEqual(env["WASD_RUN_NAME"], "wasd_v2_20epochs")
            self.assertEqual(env["WASD_HF_FOLDER"], f"{folder}/wasd_v2_20epochs")
        for size, name in (("0.1B", "../invalid"), ("0.3B", "has space"), ("", "custom")):
            with self.assertRaises(ValueError):
                recipe("bad", size, None, None, name)
        for size, bs, ga in (("0.2B", None, None), ("0.1B", 7, 4), ("0.3B", None, 0),
                             ("", 8, 4)):
            with self.assertRaises(ValueError):
                recipe("bad", size, bs, ga)


class ModalGpuTests(unittest.TestCase):
    def setUp(self):
        # Execute the real CLI entrypoint offline; never allocate a GPU.
        tree = ast.parse((ROOT / "run_modal.py").read_text())
        names = {"_recipe", "_wasd_recipe", "_select_gpu", "main"}
        nodes = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in {
                    "GPU", "SUPPORTED_GPUS", "CPU", "RAM_GB", "TIMEOUT_HOURS",
                    "VOLUME_PATH", "SCRIPT", "SCRIPT_ARGS"
                } for target in node.targets
            ):
                nodes.append(node)
            elif isinstance(node, ast.FunctionDef) and node.name in names:
                node.decorator_list = []
                nodes.append(node)
        self.run = Mock()
        self.namespace = {"run": self.run, "re": re, "Optional": Optional,
                          "uuid4": uuid4, "volume": object(), "hf_secret": object(),
                          "retry_config": object()}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "run_modal.py", "exec"),
             self.namespace)
        self.main = self.namespace["main"]

    def test_default_gpu_unchanged(self):
        self.main(run_id="default")
        self.run.with_options.assert_not_called()
        self.run.spawn.assert_called_once_with("default", None, "", None, None, "", "A100-80GB")

    def test_gpu_override_preserves_resources_and_recipe(self):
        self.main(run_id="custom", wasd_size="0.3B", batch_size=32, grad_accum=1,
                  run_name="wasd_v2_20epochs", gpu="h200")
        ns = self.namespace
        self.run.with_options.assert_called_once_with(
            gpu="H200", cpu=ns["CPU"], memory=ns["RAM_GB"] * 1024,
            timeout=ns["TIMEOUT_HOURS"] * 3600, secrets=[ns["hf_secret"]],
            volumes={ns["VOLUME_PATH"]: ns["volume"]}, retries=ns["retry_config"],
        )
        self.run.spawn.assert_not_called()
        self.run.with_options.return_value.spawn.assert_called_once_with(
            "custom", None, "0.3B", 32, 1, "wasd_v2_20epochs", "H200")

    def test_reject_incompatible_or_multi_gpu_before_spawn(self):
        for gpu in ("T4", "B300", "B200+", "H200:2", "unknown"):
            with self.subTest(gpu=gpu), self.assertRaises(ValueError):
                self.main(run_id="bad", gpu=gpu)
        self.run.with_options.assert_not_called()
        self.run.spawn.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
