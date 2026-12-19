"""CLI/aggregation smoke tests without GPUs: python3 tools/test_eval_runner.py."""

from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
METHOD = "0.1B_1.5B#dlakd/pilot/100"
METRICS = ["dolly", "self_inst", "vicuna", "sinst_11_", "uinst_11_"]


class EvalRunnerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cwd = Path(self.temp.name)
        shutil.copytree(ROOT / "scripts/gpt2/eval", self.cwd / "scripts/gpt2/eval")
        shutil.copy(ROOT / "parse_result.py", self.cwd)
        (self.cwd / "tools").mkdir()
        for filename in ("resolve_eval_model.py", "find_best_ckpt.py"):
            shutil.copy(ROOT / "tools" / filename, self.cwd / "tools")
        (self.cwd / "results/gpt2/train" / METHOD).mkdir(parents=True)
        binary_dir = self.cwd / "bin"
        binary_dir.mkdir()
        (binary_dir / "python").symlink_to(sys.executable)
        # Simulate torchrun and record the actual per-benchmark CLI arguments.
        # Also generate realistic output logs so the real parser is tested.
        launcher = binary_dir / "torchrun"
        launcher.write_text(f"#!{sys.executable}\n" + '''
import json
import os
from pathlib import Path
import sys
args = sys.argv[1:]
def last(flag):
    return [args[i + 1] for i, arg in enumerate(args) if arg == flag][-1]
gpu = int(last("--nproc_per_node"))
assert str(gpu) == last("--n-gpu")
assert int(last("--eval-batch-size")) == int(os.environ.get("EXPECTED_EVAL_BATCH_SIZE", "16"))
seed = int(last("--seed"))
metric = last("--data-names")
parts = last("--ckpt-name").split("/")
name = "_".join(parts[:-1]) + "/" + parts[-1] if len(parts) > 1 and parts[-1].isdigit() else "_".join(parts)
assert Path(last("--model-path")).is_dir()
root = Path("results/gpt2/eval_main") / (metric + "-512") / name / str(seed)
root.mkdir(parents=True, exist_ok=True)
(root / "log.txt").write_text("test | {'rougeL': " + str(seed) + "}\\n")
with open("launches.jsonl", "a") as f:
    f.write(json.dumps([gpu, seed, metric]) + "\\n")
with open("models.jsonl", "a") as f:
    f.write(json.dumps([last("--ckpt-name"), last("--model-path")]) + "\\n")
''', encoding="utf-8")
        launcher.chmod(0o755)
        self.env = dict(os.environ, PATH=f"{binary_dir}:{os.environ['PATH']}")

    def run_eval(self, *args, success=True, checkpoint=METHOD):
        result = subprocess.run(
            ["bash", "scripts/gpt2/eval/run_eval.sh", *([checkpoint] if checkpoint is not None else []), *args],
            cwd=self.cwd, env=self.env, text=True, capture_output=True,
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def launches(self):
        path = self.cwd / "launches.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def assert_launches(self, gpu, seeds):
        self.assertEqual(self.launches(), [[gpu, s, m] for s in seeds for m in METRICS])

    def summary(self, suffix=""):
        return self.cwd / "results/gpt2/eval_main/_summary" / f"0.1B_1.5B#dlakd_pilot#100{suffix}.txt"

    def test_existing_defaults(self):
        self.run_eval()
        self.assert_launches(1, [10, 20, 30, 40, 50])
        self.assertIn("30.00 (14.14)", self.summary().read_text())

    def test_two_gpus_positional_two_seeds(self):
        self.run_eval("29500", "2", "2")
        self.assert_launches(2, [10, 20])
        self.assertIn("15.00 (5.00) | [10.0, 20.0]", self.summary("_seeds10-20").read_text())
        self.assertFalse(self.summary().exists())

    def test_named_one_seed(self):
        self.run_eval("--gpu-num", "2", "--num-seeds", "1")
        self.assert_launches(2, [10])
        self.assertIn("10.00 (0.00)", self.summary("_seeds10").read_text())

    def test_custom_eval_batch_size(self):
        self.env["EXPECTED_EVAL_BATCH_SIZE"] = "32"
        self.run_eval("--gpu-num", "2", "--num-seeds", "2", "--eval-batch-size", "32")
        self.assert_launches(2, [10, 20])

    def test_custom_seeds(self):
        self.run_eval("--gpu-num", "2", "--seeds", "30,50")
        self.assert_launches(2, [30, 50])
        self.assertIn("40.00 (10.00)", self.summary("_seeds30-50").read_text())

    def test_invalid_selection_fails_before_launch(self):
        self.run_eval("--gpu-num", "0", success=False)
        self.run_eval("--eval-batch-size", "0", success=False)
        self.run_eval("--eval-batch-size", "1.5", success=False)
        self.run_eval("--num-seeds", "6", success=False)
        self.run_eval("--seeds", "10,10", success=False)
        self.run_eval("--num-seeds", "2", "--seeds", "10,20", success=False)
        self.assertEqual(self.launches(), [])

    def make_run(self, name, scores, timestamp):
        run = self.cwd / "results/gpt2/train/0.1B_1.5B#dlakd" / name
        run.mkdir(parents=True, exist_ok=True)
        for step in scores:
            (run / str(step)).mkdir()
        manifest = run / "checkpoint_metrics.jsonl"
        manifest.write_text("\n".join(json.dumps({"step": step, "rougeL": score}) for step, score in scores.items()))
        os.utime(manifest, (timestamp, timestamp))
        return run

    def models(self):
        return [json.loads(line) for line in (self.cwd / "models.jsonl").read_text().splitlines()]

    def test_run_name_selects_best_validation_not_last_step(self):
        run = self.make_run("main_beta100_bs1_lr0.0001_pilot", {100: 32, 200: 29}, 100)
        self.run_eval("--run-name", "pilot", "--gpu-num", "2", "--num-seeds", "1", checkpoint=None)
        self.assert_launches(2, [10])
        self.assertTrue(all(Path(path) == (run / "100").resolve() for _, path in self.models()))

    def test_ambiguous_run_name_requires_latest(self):
        self.make_run("main_beta2_bs1_pilot", {100: 35}, 100)
        self.make_run("main_beta100_bs1_pilot", {100: 30}, 200)
        result = self.run_eval("--run-name", "pilot", checkpoint=None, success=False)
        self.assertIn("Multiple validated runs", result.stderr)
        self.assertIn("main_beta2", result.stderr)
        self.assertIn("main_beta100", result.stderr)
        self.assertEqual(self.launches(), [])

    def test_latest_resolves_newest_validated_run(self):
        self.make_run("main_beta2_bs1_pilot", {100: 35}, 100)
        run = self.make_run("main_beta100_bs1_pilot", {100: 30, 200: 28}, 200)
        self.make_run("main_beta500_invalid", {}, 300)
        self.run_eval("--latest", "--num-seeds", "1", checkpoint=None)
        self.assertTrue(all(Path(path) == (run / "100").resolve() for _, path in self.models()))

    def test_hf_folder_downloads_once_for_all_seeds_and_benchmarks(self):
        self.env["PYTHONPATH"] = str(self.cwd)
        (self.cwd / "huggingface_hub.py").write_text(r'''
from pathlib import Path
from types import SimpleNamespace
import json

class HfApi:
    def model_info(self, repo_id, revision):
        assert repo_id == "user/model"
        assert revision == "main"
        return SimpleNamespace(sha="a"*40, siblings=[SimpleNamespace(rfilename=name) for name in [
            "gpt2/beta100/config.json", "gpt2/beta100/model.safetensors", "gpt2/beta100/tokenizer.json",
            "gpt2/beta2/config.json", "gpt2/beta2/model.safetensors", "README.md"]])

def snapshot_download(**kwargs):
    with open("downloads.jsonl", "a") as f:
        f.write(json.dumps(kwargs) + "\n")
    root = Path("HF cache with spaces")
    for name in kwargs["allow_patterns"]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return str(root)
''')
        self.env["EXPECTED_EVAL_BATCH_SIZE"] = "64"
        self.run_eval("--hf-repo-id", "user/model", "--hf-folder", "gpt2/beta100",
                      "--hf-revision", "main", "--gpu-num", "2", "--num-seeds", "2",
                      "--eval-batch-size", "64", checkpoint=None)
        self.assert_launches(2, [10, 20])
        downloads = [json.loads(line) for line in (self.cwd / "downloads.jsonl").read_text().splitlines()]
        self.assertEqual(len(downloads), 1)
        self.assertEqual(downloads[0]["revision"], "a"*40)
        self.assertEqual(set(downloads[0]["allow_patterns"]), {
            "gpt2/beta100/config.json", "gpt2/beta100/model.safetensors", "gpt2/beta100/tokenizer.json",
        })
        models = self.models()
        name = models[0][0]
        self.assertTrue(name.startswith("hf-user-model-gpt2-beta100-"))
        self.assertTrue(all(x == [name, str(self.cwd.resolve() / "HF cache with spaces/gpt2/beta100")] for x in models))
        summary = self.cwd / "results/gpt2/eval_main/_summary" / f"{name}_seeds10-20.txt"
        self.assertIn("15.00 (5.00)", summary.read_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
