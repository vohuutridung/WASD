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
        (self.cwd / "results/gpt2/train" / METHOD).mkdir(parents=True)
        binary_dir = self.cwd / "bin"
        binary_dir.mkdir()
        (binary_dir / "python").symlink_to(sys.executable)
        # Simulate torchrun and record the actual per-benchmark CLI arguments.
        # Also generate realistic output logs so the real parser is tested.
        launcher = binary_dir / "torchrun"
        launcher.write_text(f"#!{sys.executable}\n" + '''
import json
from pathlib import Path
import sys
args = sys.argv[1:]
def last(flag):
    return [args[i + 1] for i, arg in enumerate(args) if arg == flag][-1]
gpu = int(last("--nproc_per_node"))
assert str(gpu) == last("--n-gpu")
seed = int(last("--seed"))
metric = last("--data-names")
prefix, step = last("--ckpt-name").rsplit("/", 1)
name = prefix.replace("/", "_") + "/" + step
root = Path("results/gpt2/eval_main") / (metric + "-512") / name / str(seed)
root.mkdir(parents=True, exist_ok=True)
(root / "log.txt").write_text("test | {'rougeL': " + str(seed) + "}\\n")
with open("launches.jsonl", "a") as f:
    f.write(json.dumps([gpu, seed, metric]) + "\\n")
''', encoding="utf-8")
        launcher.chmod(0o755)
        self.env = dict(os.environ, PATH=f"{binary_dir}:{os.environ['PATH']}")

    def run_eval(self, *args, success=True):
        result = subprocess.run(
            ["bash", "scripts/gpt2/eval/run_eval.sh", METHOD, *args],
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

    def test_custom_seeds(self):
        self.run_eval("--gpu-num", "2", "--seeds", "30,50")
        self.assert_launches(2, [30, 50])
        self.assertIn("40.00 (10.00)", self.summary("_seeds30-50").read_text())

    def test_invalid_selection_fails_before_launch(self):
        self.run_eval("--gpu-num", "0", success=False)
        self.run_eval("--num-seeds", "6", success=False)
        self.run_eval("--seeds", "10,10", success=False)
        self.run_eval("--num-seeds", "2", "--seeds", "10,20", success=False)
        self.assertEqual(self.launches(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
