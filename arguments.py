# coding=utf-8
# Copyright 2020 The OpenBMB team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import os
import deepspeed
import numpy as np


def add_model_args(parser: argparse.ArgumentParser):
    """Model arguments"""

    group = parser.add_argument_group('model', 'model configuration')
    group.add_argument('--model-path', type=str, help='model path')
    group.add_argument("--ckpt-name", type=str)
    group.add_argument("--model-type", type=str, default="gpt2")
    group.add_argument("--teacher-model-type", type=str, default=None)
    group.add_argument("--n-gpu", type=int, default=1)
    group.add_argument("--n-nodes", type=int, default=1)
    group.add_argument("--teacher-model-path", type=str)
    group.add_argument("--teacher-ckpt-name", type=str)
    group.add_argument("--teacher-model-fp16", action="store_true")
    group.add_argument("--model-parallel", action="store_true")
    group.add_argument("--model-parallel-size", type=int, default=None)
    group.add_argument("--no-value", action="store_true")
    group.add_argument("--dropout-path-rate", type=float, default=None)
    group.add_argument("--fp32", action="store_true")
    return parser


def add_runtime_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('runtime', 'runtime configurations')

    group.add_argument("--type", type=str, default=None)
    group.add_argument("--do-train", action="store_true")
    group.add_argument("--do-valid", action="store_true")
    group.add_argument("--do-eval", action="store_true")
    group.add_argument('--base-path', type=str, default=None, help='Path to the project base directory.')
    group.add_argument('--load', type=str, default=None,
                       help='Path to a directory containing a model checkpoint.')
    group.add_argument("--auto-resume", action="store_true",
                       default=os.getenv("DLAKD_AUTO_RESUME") == "1",
                       help="Opt in to full DeepSpeed training-state checkpoint/resume.")
    group.add_argument("--resume-save-interval", type=int,
                       default=os.getenv("DLAKD_RESUME_SAVE_INTERVAL", "50"),
                       help="DeepSpeed resume checkpoint interval in optimizer steps (auto-resume only).")
    group.add_argument('--resume-step', type=int, default=0,
                       help='Resume training after this completed global optimizer step.')
    group.add_argument('--resume-prev-avg-loss', type=float, default=None,
                       help='Adaptive-threshold previous validation loss when resuming.')
    group.add_argument('--save', type=str, default=None,
                       help='Output directory to save checkpoints to.')
    group.add_argument("--log-interval", type=int, default=10)
    group.add_argument("--mid-log-num", type=int, default=4)
    group.add_argument('--save-interval', type=int, default=1000,
                       help='number of iterations between saves')
    group.add_argument("--eval-interval", type=int, default=1000)
    group.add_argument('--local_rank', type=int, default=None,
                       help='local rank passed from distributed launcher')
    group.add_argument("--save-additional-suffix", type=str, default="")
    group.add_argument("--save-rollout", action="store_true")
    group.add_argument("--eb-sample-times", type=int, default=3)
    return parser


def add_data_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('data', 'data configurations')
    group.add_argument("--data-dir", type=str, default=None)
    group.add_argument("--processed-data-dir", type=str, default=None)
    group.add_argument("--force-process", action="store_true")
    group.add_argument("--force-process-demo", action="store_true")
    group.add_argument("--data-process-workers", type=int, default=-1)
    group.add_argument("--train-num", type=int, default=-1)
    group.add_argument("--train-ratio", type=float, default=1)
    group.add_argument("--dev-num", type=int, default=-1)
    group.add_argument("--dev-ratio", type=float, default=1)
    group.add_argument("--gen-num", type=int, default=-1)
    group.add_argument("--data-names", type=str, default=None)
    group.add_argument("--prompt-type", type=str, default=None)
    group.add_argument("--num-workers", type=int, default=1)
    group.add_argument("--max-prompt-length", type=int, default=512)
    group.add_argument("--min-prompt-length", type=int, default=128)
    group.add_argument("--json-data", action="store_true")
    group.add_argument("--bin-data", action="store_true")
    group.add_argument("--txt-data", action="store_true")

    group.add_argument("--prompt-data-dir", type=str)
    group.add_argument("--lm-data-dir", type=str)
    group.add_argument("--eval-ppl", action="store_true")
    group.add_argument("--eval-rw", action="store_true")
    group.add_argument("--eval-gen", action="store_true")

    group.add_argument("--only-prompt", action="store_true")
    return parser


def add_hp_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("hp", "hyper parameter configurations")
    group.add_argument('--batch-size', type=int, default=32,
                       help='Data Loader batch size')
    group.add_argument('--eval-batch-size', type=int, default=32,
                       help='Data Loader batch size')
    group.add_argument('--clip-grad', type=float, default=1.0,
                       help='gradient clipping')
    group.add_argument('--total-iters', type=int, default=None,
                       help='total number of iterations')
    group.add_argument('--train-iters-per-epoch', type=int, default=-1,
                       help='total number of iterations per epoch')
    group.add_argument('--max-length', type=int, default=1024,
                       help='max length of input')
    group.add_argument('--seed', type=int, default=1234,
                       help='random seed for reproducibility')
    group.add_argument("--seed-order", type=int, default=42)
    group.add_argument("--seed-data", type=int, default=42)
    group.add_argument("--seed-ppo", type=int, default=42)
    group.add_argument("--seed-lm", type=int, default=7)
    group.add_argument('--epochs', type=int, default=None,
                       help='total number of epochs to train over all training runs')
    group.add_argument('--training-epochs', type=int, default=10000)
    group.add_argument("--gradient-accumulation-steps", type=int, default=1)
    group.add_argument("--gradient-checkpointing", action="store_true")
    group.add_argument("--attn-dtype", default=None)

    group.add_argument('--lr', type=float, help='initial learning rate')
    group.add_argument("--lr-min", type=float, default=0.0000001)
    group.add_argument('--weight-decay', type=float, default=1.0e-2,
                       help='weight-decay')
    group.add_argument('--loss-scale', type=float, default=65536,
                       help='loss scale')
    group.add_argument("--kd-ratio", type=float, default=None)

    group.add_argument('--warmup-iters', type=int, default=0,
                       help='percentage of data to warmup on (.01 = 1% of all '
                            'training iters). Default 0.01')
    group.add_argument('--lr-decay-iters', type=int, default=None,
                       help='number of iterations to decay LR over,'
                            ' If None defaults to `--train-iters`*`--epochs`')
    group.add_argument('--lr-decay-style', type=str, default='noam',
                       choices=['constant', 'linear', 'cosine', 'exponential', 'noam'],
                       help='learning rate decay function')
    group.add_argument("--scheduler-name", type=str, default="constant_trm")

    group.add_argument("--student-temp", type=float, default=1.0,
                       help="temperature applied to the student logits in the distillation loss")

    return parser


def add_ppo_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('ppo', 'ppo configurations')

    group.add_argument("--reward-scaling", type=float, default=None)
    group.add_argument("--cliprange-reward", type=float, default=1)
    group.add_argument("--ppo-epochs", type=int, default=None)
    group.add_argument("--num-rollouts", type=int, default=256)
    group.add_argument("--num-rollouts-per-device", type=int, default=None)
    group.add_argument("--cliprange", type=float, default=0.2)
    group.add_argument("--chunk-size", type=int, default=None)
    group.add_argument("--gamma", type=float, default=0.95)

    return parser


def add_minillm_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('minillm', 'minillm configurations')

    group.add_argument("--length-norm", action="store_true")
    group.add_argument("--single-step-reg", action="store_true")
    group.add_argument("--teacher-mixed-alpha", type=float, default=None)
    group.add_argument("--lm-coef", type=float, default=1)

    return parser


def add_distillm_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('distillm', 'distillm configurations')

    # skew kld
    group.add_argument("--skew-alpha", type=float, default=0.1)

    # student generation
    group.add_argument("--student-gen", action="store_true")
    group.add_argument("--gen-top-p", type=float, default=1.0)
    group.add_argument("--gen-num-beams", type=int, default=2)

    # adaptive threshold
    group.add_argument("--mixed-alpha", type=float, default=0.5)
    group.add_argument("--loss-eps", type=float, default=0.1)
    group.add_argument("--init-threshold", type=float, default=0.0)

    # off-policy
    group.add_argument("--capacity", type=int, default=1000)
    group.add_argument("--replay-ratio", type=str, default="decreasing")
    # group.add_argument("--time", action="store_true")
    return parser


def add_ab_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('ab', 'ab configurations')

    group.add_argument("--ab_alpha", type=float, default=0.5)
    group.add_argument("--ab_beta", type=float, default=0.5)

    return parser


def add_gen_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('generation', 'generation configurations')

    group.add_argument("--top-k", type=int, default=0)
    group.add_argument("--top-p", type=float, default=1.0)
    group.add_argument("--do-sample", action="store_true")
    group.add_argument("--no-repeat-ngram-size", type=int, default=6)
    group.add_argument("--repetition-penalty", type=float, default=None)
    group.add_argument("--num-beams", type=int, default=1)
    group.add_argument("--temperature", type=float, default=1)

    return parser


def add_peft_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('generation', 'generation configurations')

    group.add_argument("--peft", type=str, default=None)
    group.add_argument("--peft-lora-r", type=int, default=16)
    group.add_argument("--peft-lora-alpha", type=int, default=64)
    group.add_argument("--peft-lora-dropout", type=float, default=0.1)
    group.add_argument("--peft-name", type=str, default=None)
    group.add_argument("--peft-path", type=str, default=None)
    group.add_argument("--teacher-peft-name", type=str, default=None)
    group.add_argument("--teacher-peft-path", type=str, default=None)
    return parser

def add_amid_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('amid', 'amid configurations')

    group.add_argument("--amid-div-name", type=str, default="fkl")
    group.add_argument("--amid-div-order", type=str, default="pr")
    group.add_argument("--amid-alpha", type=float, default=0.5)
    group.add_argument("--amid-lam", type=float, default=0.5)

    return parser


def add_wd_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('wd', 'WASD configurations')

    # transport cost
    group.add_argument("--wd-cost-type", type=str, default="cos", choices=["cos", "L2"],
                       help="distance between token embeddings used as the transport cost")
    group.add_argument("--wd-cost-emb", type=str, default="teacher", choices=["teacher", "student"],
                       help="whose token embeddings define the cost")
    group.add_argument("--wd-cost-dim", type=int, default=8,
                       help="number of nearest neighbors kept per token (sparse cost)")
    group.add_argument("--wd-cost-dir", type=str, default="cost_matrix",
                       help="directory (relative to --base-path) caching the sparse cost matrix")
    group.add_argument("--wd-block-size", type=int, default=1024,
                       help="row block size used when building the cost matrix")
    # Sinkhorn
    group.add_argument("--wd-epsilon", type=float, default=0.001,
                       help="entropy regularization coefficient")
    group.add_argument("--wd-max-iter", type=int, default=10,
                       help="number of Sinkhorn / fixed-point iterations")
    group.add_argument("--wd-tol", type=float, default=1e-6,
                       help="early-stopping tolerance of the scaling iterations")
    group.add_argument("--wd-sinkhorn-chunk", type=int, default=1024,
                       help="positions processed per chunk in the scaling iterations (memory knob)")
    # objective
    group.add_argument("--wd-lambda", type=float, default=100.,
                       help="weight of the WASD loss")

    return parser


def add_dla_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("dla", "DLA-KD configurations (standalone or with AMiD)")
    group.add_argument("--dla-objective", choices=["gmd", "legacy", "pg"], default="gmd",
                       help="GMD, legacy FKL + beta_geo * MMD, or Probability Gradient weighted FKL")
    group.add_argument("--pg-rule", choices=["tangent", "mean", "doc", "center", "uniform", "pairwise"], default="tangent",
                       help="PG alignment rule computed within each local microbatch")
    group.add_argument("--pg-direction", choices=["residual", "amid"], default="residual",
                       help="PG token direction: q-p, or the gradient of the AMiD loss at the student logits")
    group.add_argument("--pg-ab", type=float, nargs=2, default=None, metavar=("ALPHA", "BETA"),
                       help="replace the weighted KL by the AB divergence of ABKD/AMiD (AMiD uses 0.2 0.7)")
    group.add_argument("--pg-alpha", type=float, default=0.5, help="PG weight strength in [0, 0.5]")
    group.add_argument("--pg-reduction", choices=["sample", "token"], default="sample",
                       help="average KL over nonempty samples or over all supervised tokens")
    group.add_argument("--pg-chunk-size", type=int, default=128,
                       help="maximum supervised positions per full-vocabulary PG/KL chunk")
    group.add_argument("--gmd-estimator", choices=["chain", "direct"], default="chain",
                       help="KL chain-rule variance reduction or direct Monte Carlo estimate")
    group.add_argument("--gmd-interp", type=float, default=1.0,
                       help="s in (1-s) * KL + s * GMD, in [0, 1] (1 = pure GMD, 0 = KL on the selected distribution)")
    group.add_argument("--gmd-reverse-weight", type=float, default=0.0,
                       help="direction in [0, 1]: 0 = KL(teacher||student) (forward), 1 = KL(student||teacher) (reverse), else a weighted sum")
    group.add_argument("--gmd-fine-weight", type=float, default=0.0,
                       help="c >= 0: if positive, train on KL(p||r) + c * posterior KL = coarse + (1+c) * fine (0 = off)")
    group.add_argument("--gmd-kl-weight", choices=["none", "geo", "token", "kl"], default="none",
                       help="train on (1 + gamma * omega) * KL per position (needs --gmd-interp 0). omega: geo = teacher rejection "
                            "probability of the token smoothed over DLA geometry; controls: token = the same without geometry, "
                            "kl = 1 - exp(-KL)")
    group.add_argument("--gmd-kl-weight-gamma", type=float, default=2.0,
                       help="gamma >= 0 in the KL weight 1 + gamma * omega (0 = plain KL)")
    group.add_argument("--gmd-kl-weight-scale", type=float, default=0.5,
                       help="bandwidth of the geo weight, as a multiple of the same median DLA distance as --gmd-sigma-scale")
    group.add_argument("--gmd-kl-weight-samples", type=int, default=16,
                       help="Gaussian samples per supervised position for the geo weight")
    group.add_argument("--gmd-bandwidth", choices=["fixed", "adaptive"], default="fixed",
                       help="fixed run-wide bandwidth (v5) or teacher top-token median per context (v6)")
    group.add_argument("--gmd-sigma", type=float, default=None,
                       help="explicit fixed Gaussian bandwidth (fixed mode only; otherwise auto-calibrate)")
    group.add_argument("--gmd-sigma-scale", type=float, default=0.25,
                       help="multiply the global (fixed) or per-context (adaptive) median DLA distance by this factor")
    group.add_argument("--gmd-num-samples", type=int, default=8,
                       help="teacher Gaussian-mixture samples per supervised position")
    group.add_argument("--gmd-context-chunk-size", type=int, default=8,
                       help="supervised positions per FP32 GMD chunk")
    group.add_argument("--gmd-vocab-chunk-size", type=int, default=0,
                       help="tokens per vocabulary chunk (0 = full vocabulary fast path; no truncation)")
    group.add_argument("--dla-geo-weight", type=float, default=1.0,
                       help="beta_geo in FKL + beta_geo * centered DLA geometry (0 = FKL on the selected distribution)")
    group.add_argument("--dla-eps", type=float, default=1e-8,
                       help="smoothing in the geometric normalization denominator")
    group.add_argument("--dla-chunk-size", type=int, default=128,
                       help="supervised token positions per FP32 DLA geometry chunk")
    return parser


def get_args():
    parser = argparse.ArgumentParser()
    parser = add_model_args(parser)
    parser = add_runtime_args(parser)
    parser = add_data_args(parser)
    parser = add_hp_args(parser)
    parser = add_ppo_args(parser)
    parser = add_minillm_args(parser)
    parser = add_distillm_args(parser)
    parser = add_gen_args(parser)
    parser = add_peft_args(parser)
    parser = deepspeed.add_config_arguments(parser)
    parser = add_ab_args(parser)
    parser = add_amid_args(parser)
    parser = add_wd_args(parser)
    parser = add_dla_args(parser)

    args, unknown = parser.parse_known_args()

    assert all(["--" not in x for x in unknown]), unknown

    args.local_rank = int(os.getenv("LOCAL_RANK", "0"))

    args.n_gpu = args.n_gpu * args.n_nodes

    if args.type == "eval_main":
        ckpt_name = None
        if args.ckpt_name is not None:
            ckpt_name = args.ckpt_name
        if args.peft_name is not None:
            ckpt_name = args.peft_name

        if ckpt_name is not None:
            tmp = ckpt_name.split("/")
            if tmp[-1].isdigit():
                ckpt_name = "_".join(tmp[:-1]) + "/" + tmp[-1]
            else:
                ckpt_name = "_".join(tmp)

        save_path = os.path.join(
            args.save,
            f"{args.data_names}-{args.max_length}" + (
                f"-mp{args.model_parallel_size}" if args.model_parallel > 0 else ""),
            ckpt_name,
            f"{args.seed}",
        )
        args.save = save_path
    elif args.type == "lm":
        save_path = os.path.join(
            args.save,
            (f"{args.ckpt_name}" + f"-{args.peft_name}" if args.peft_name is not None else ""),
            (
                f"e{args.epochs}-bs{args.batch_size}-lr{args.lr}-G{args.gradient_accumulation_steps}-N{args.n_gpu}-NN{args.n_nodes}") + \
            (f"-mp{args.model_parallel_size}" if args.model_parallel > 0 else "") + \
            (
                f"-lora-{args.peft_lora_r}-{args.peft_lora_alpha}-{args.peft_lora_dropout}" if args.peft == "lora" else "") + \
            args.save_additional_suffix
        )
        args.save = save_path
    elif args.type == "kd":
        save_path = os.path.join(
            args.save,
            (f"{args.ckpt_name}" + f"-{args.peft_name}" if args.peft_name is not None else "" + \
                                                                                           f"-{args.teacher_ckpt_name}" + f"-{args.teacher_peft_name}" if args.teacher_peft_name is not None else ""),
            (
                f"e{args.epochs}-bs{args.batch_size}-lr{args.lr}-G{args.gradient_accumulation_steps}-N{args.n_gpu}-NN{args.n_nodes}-kd{args.kd_ratio}") + \
            (f"-mp{args.model_parallel_size}" if args.model_parallel > 0 else "") + \
            (
                f"-lora-{args.peft_lora_r}-{args.peft_lora_alpha}-{args.peft_lora_dropout}" if args.peft == "lora" else "") + \
            args.save_additional_suffix
        )
        args.save = save_path
    elif args.type == "gen":
        save_path = os.path.join(
            args.save,
            (f"{args.ckpt_name}"),
            (f"t{args.temperature}-l{args.max_length}"),
        )
        args.save = save_path
    elif args.type == "minillm":
        ppo_prefix = f"pe{args.ppo_epochs}" + \
                     (f"_rs{args.reward_scaling}" if args.ppo_epochs is not None else "") + \
                     (f"_nr{args.num_rollouts}" if args.num_rollouts is not None else "") + \
                     (f"_ln" if args.length_norm else "") + \
                     (f"_sr" if args.single_step_reg else "") + \
                     (f"_tm{args.teacher_mixed_alpha}" if args.teacher_mixed_alpha is not None else "")
        save_path = os.path.join(
            args.save,
            (f"{args.ckpt_name}" + f"-{args.peft_name}" if args.peft_name is not None else "" + \
                                                                                           f"-{args.teacher_ckpt_name}" + f"-{args.teacher_peft_name}" if args.teacher_peft_name is not None else ""),
            (
                        f"bs{args.batch_size}-lr{args.lr}-G{args.gradient_accumulation_steps}-N{args.n_gpu}-NN{args.n_nodes}-lm{args.lm_coef}-len{args.max_length}" + \
                        (f"-mp{args.model_parallel_size}" if args.model_parallel > 0 else "")) + \
            (
                f"-lora-{args.peft_lora_r}-{args.peft_lora_alpha}-{args.peft_lora_dropout}" if args.peft == "lora" else ""),
            ppo_prefix + args.save_additional_suffix
        )
        args.save = save_path
        args.num_rollouts_per_device = args.num_rollouts // args.n_gpu

        if args.warmup_iters > 0:
            assert args.scheduler_name is not None

    return args
