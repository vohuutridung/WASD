"""Isolated legacy/GMD loss timing and incremental CUDA memory, no model downloads.

Use --vocab 50257 --hidden 1600 --components 97 for GPT-2 XL-size
teacher attribution tensors. This measures the loss only, not training throughput.
"""
import argparse
import importlib
import json
from pathlib import Path
import statistics
import sys
import time
import types

import torch

pkg = types.ModuleType("_dla_benchmark")
pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "distillm")]
sys.modules[pkg.__name__] = pkg
dla = importlib.import_module("_dla_benchmark.dlakd")
gmd = importlib.import_module("_dla_benchmark.dla_gmd")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bf16", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--contexts", type=int, default=16)
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--components", type=int, default=25)
    parser.add_argument("--sigma", type=float)
    parser.add_argument("--bandwidth", choices=("fixed", "adaptive"), default="fixed")
    parser.add_argument("--sigma-scale", type=float, default=.25)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--context-chunk", type=int, default=8)
    parser.add_argument("--vocab-chunk", type=int, default=0)
    parser.add_argument("--legacy-chunk", type=int, default=128)
    parser.add_argument("--beta", type=float, default=2000.)
    parser.add_argument("--amid-lam", type=float, default=.5)
    parser.add_argument("--student-temp", type=float, default=2.)
    parser.add_argument("--estimator", choices=("chain", "direct"), default="chain")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.contexts, args.vocab, args.hidden, args.components, args.repeats) <= 0 or args.warmup < 0:
        parser.error("dimensions and repeats must be positive, warmup nonnegative")
    device = torch.device(args.device)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    torch.manual_seed(19)
    torch.set_num_threads(4)
    n, v, d, r = args.contexts, args.vocab, args.hidden, args.components
    components = tuple(torch.randn(n, d, device=device, dtype=dtype) for _ in range(r))
    features = dla.DLAFeatures(components, sum(components), torch.ones(d, device=device, dtype=dtype),
                               1e-5, True, torch.randn(v, d, device=device, dtype=dtype))
    teacher = torch.randn(n, v, device=device, dtype=dtype)
    student = torch.randn_like(teacher).requires_grad_()
    labels = torch.zeros(n, device=device, dtype=torch.long)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    state = gmd.GMDState(args.sigma, args.sigma_scale, seed=19, bandwidth=args.bandwidth)
    sync()
    start = time.perf_counter()
    sigma = state.resolve(teacher, labels, features, 1e-8)
    sync()
    calibration_seconds = time.perf_counter() - start
    common = dict(student_temp=args.student_temp, amid_alpha=-5., amid_lam=args.amid_lam)

    def measure(fn):
        records = []
        for i in range(args.warmup + args.repeats):
            student.grad = None
            sync()
            if device.type == "cuda":
                before = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            loss = fn()
            sync()
            forward = time.perf_counter() - start
            start = time.perf_counter()
            loss.backward()
            sync()
            backward = time.perf_counter() - start
            peak = ((torch.cuda.max_memory_allocated(device) - before) / (1024**2)
                    if device.type == "cuda" else None)
            if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(student.grad).all()):
                raise RuntimeError("Nonfinite benchmark loss/gradient")
            records.append((forward, backward, peak, loss.item()))
            del loss
        records = records[args.warmup:]
        return {
            "forward_seconds_median": statistics.median(x[0] for x in records),
            "backward_seconds_median": statistics.median(x[1] for x in records),
            "incremental_peak_cuda_mib_max": max(x[2] for x in records) if device.type == "cuda" else None,
            "loss_mean": statistics.mean(x[3] for x in records),
        }

    legacy = measure(lambda: dla.dlakd(student, teacher, labels, features, beta=args.beta,
                                       chunk_size=args.legacy_chunk, return_grad_stats=True, **common)[0])
    new = measure(lambda: gmd.dla_gmd(student, teacher, labels, features, sigma=sigma,
                                     num_samples=args.num_samples, context_chunk=args.context_chunk,
                                     vocab_chunk=args.vocab_chunk, estimator=args.estimator,
                                     adaptive_scale=args.sigma_scale if args.bandwidth == "adaptive" else None,
                                     generator=state.rng(device), return_stats=True, **common)[0])
    print(json.dumps({
        "note": "Synthetic loss-only benchmark; excludes model forward, network backward, optimizer and rollout.",
        "configuration": vars(args), "resolved_sigma": sigma, "calibration_seconds": calibration_seconds,
        "legacy": legacy, "gmd": new,
    }, indent=2))


if __name__ == "__main__":
    main()
