# WASD: Wasserstein-based Knowledge Distillation for Large Language Models (WASD) (NeurIPS 2026)

| [paper](https://arxiv.org/abs/2610.07706) | [code](https://github.com/aailab-kaist/WASD) |

--------------------

This repository contains the official implementation of **"WASD: Wasserstein-based Knowledge Distillation for Large Language Models"** in **[NeurIPS 2026](https://neurips.cc/Conferences/2026)**.

**[Byeonghu Na](https://sites.google.com/view/byeonghu-na), [Donghyeok Shin](https://sdh0818.github.io/), [Yeongmin Kim](https://sites.google.com/view/yeongmin-space/), [Mina Kang](https://aai.kaist.ac.kr/bbs/board.php?bo_table=sub2_1&wr_id=25), and [Il-Chul Moon](https://aai.kaist.ac.kr)**

**KAIST, summary.ai**

--------------------

**Wasserstein-based Knowledge Distillation (WASD)** is a knowledge distillation objective for large language models that incorporates token-level semantic information through the Sinkhorn divergence with a transport cost derived from token embeddings. The dual potentials of the transport problem are computed by matrix scaling iterations, and the resulting gradient-equivalent objective is optimized without additional networks or backpropagation through the transport solver.

<img src="./assets/overview.png" width="1000" title="overview">

--------------------

## Requirements

We tested the code in the following environment:

- CUDA 12.8
- Python 3.10
- PyTorch 2.7.1
- NVIDIA RTX PRO 6000 GPU

### Installation

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The same steps are provided in `install.sh` (`bash install.sh`).

## Datasets

We conduct the GPT-2 instruction-following experiments on [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) with [OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext) as the pretraining data, and evaluate on Dolly, Self-Instruct, Vicuna, Super NI, and UnNI, following the same setup as [MiniLLM](https://github.com/microsoft/LMOps/tree/main/minillm) and [AMiD](https://github.com/aailab-kaist/AMiD).

The evaluation data can be downloaded from MiniLLM:

```bash
hf download MiniLLM/dolly --repo-type dataset --local-dir ./data/dolly/
hf download MiniLLM/self-inst --repo-type dataset --local-dir ./data/self-inst/
hf download MiniLLM/Vicuna --repo-type dataset --local-dir ./data/vicuna/
hf download MiniLLM/sinst --repo-type dataset --local-dir ./data/sinst/
hf download MiniLLM/uinst --repo-type dataset --local-dir ./data/uinst/
```

The processed training data can also be downloaded from MiniLLM:

```bash
hf download MiniLLM/dolly-processed --repo-type dataset --local-dir ./processed_data/dolly/
hf download MiniLLM/openwebtext-processed --repo-type dataset --local-dir ./processed_data/openwebtext/gpt2/512/10M/
```

## Models

The pretrained GPT-2 checkpoints are downloaded from the [Hugging Face Hub](https://huggingface.co/models) into `checkpoints/`:

```bash
hf download gpt2 --repo-type model --local-dir ./checkpoints/gpt2-base
hf download gpt2-medium --repo-type model --local-dir ./checkpoints/gpt2-medium
hf download gpt2-xl --repo-type model --local-dir ./checkpoints/gpt2-xlarge
```

## Training Pipeline

Our codebase is built upon [AMiD](https://github.com/aailab-kaist/AMiD), which in turn follows [MiniLLM](https://github.com/microsoft/LMOps/blob/main/minillm/README.md), [DistiLLM](https://github.com/jongwooko/distillm), and [ABKD](https://github.com/ghwang-s/abkd).
For detailed argument descriptions and the baseline methods, please refer to these repositories.

WASD is applied in Step 3 (distillation) as the divergence between the teacher and the assistant distribution of AMiD (`--amid-div-name sink`).

We provide example commands for GPT-2 XL (1.5B) → GPT-2 Base (0.1B). All scripts are run from the repository root with `${BASE_PATH} ${MASTER_PORT} ${GPU_NUM}` as the first three arguments.


### Step 1: Teacher Fine-Tuning (SFT)

```bash
bash ./scripts/gpt2/sft/sft_xlarge.sh ./ 2010 1
```

or download the fine-tuned teacher from MiniLLM:

```bash
hf download MiniLLM/teacher-gpt2-1.5B --repo-type model --local-dir ./results/gpt2/train/sft/gpt2-xlarge
```


### Step 2: Student Initialization

The checkpoint with the best validation loss is used.

```bash
bash ./scripts/gpt2/init/init_base.sh ./ 2011 1
```

or download from MiniLLM:

```bash
hf download MiniLLM/init-gpt2-120M --repo-type model --local-dir ./results/gpt2/train/init/gpt2-base
```


### Step 3: Distillation with WASD

```bash
bash ./scripts/gpt2/wasd/train_0.1B_1.5B.sh ${BASE_PATH} ${MASTER_PORT} ${GPU_NUM} ${amid_alpha} ${amid_lam} ${batch_size} ${lr} ${save_name} "${additional_arguments}"
```

* Main setting (with the pretraining data and on-policy student generation):

  ```bash
  bash ./scripts/gpt2/wasd/train_0.1B_1.5B.sh ./ 2012 1
  ```

* Divergence comparison setting (no pretraining data, no on-policy generation, the student is initialized from the original `gpt2` checkpoint in `checkpoints/gpt2-base`, and the student distribution is used as the assistant):

  ```bash
  bash ./scripts/gpt2/wasd/train_0.1B_1.5B_nolm.sh ./ 2013 1
  ```

* GPT-2 Medium (0.3B) student:

  ```bash
  bash ./scripts/gpt2/wasd/train_0.3B_1.5B.sh ./ 2014 1
  ```

  To reproduce either WASD baseline on a single GPU and automatically
  upload the best validation checkpoint and training logs to Hugging Face:

  ```bash
  # Set HF_TOKEN to a token with write access before running.
  bash run_all_wasd.sh 0.1B
  bash run_all_wasd.sh 0.3B
  # Omitting the size retains the original 0.3B runner default.
  ```

  This uses the same models and data as DLAKD and calls the original
  WASD launcher (adaptive AMiD + Sinkhorn, with the auxiliary LM data).
  Both run for 20 epochs with the original WASD hyperparameters and an
  effective training batch size of 32 on one GPU.

  | Student | Batch size | Grad. accumulation | Eval batch size | Folder in `vohuutridung/DLA-KD` |
  | --- | ---: | ---: | ---: | --- |
  | 0.1B | 16 | 2 | 64 | `gpt2-xl-to-base/wasd_20epochs` |
  | 0.3B | 8 | 4 | 32 | `gpt2-xl-to-medium/wasd_20epochs` |

  Set `WASD_SKIP_SETUP=1` if the dependencies and data are already available.
  Set `WASD_BATCH_SIZE=32 WASD_GRAD_ACC=1` for a single-GPU batch of 32.
  Other optional environment variables are `WASD_GPU_NUM`,
  `WASD_EVAL_BATCH_SIZE`, `WASD_MASTER_PORT`, `WASD_RUN_NAME`,
  `WASD_HF_REPO_ID`, and `WASD_HF_FOLDER`.
  Use a new run name for a separate experiment. DeepSpeed auto-resume is off
  by default for this runner; Modal enables it with `WASD_AUTO_RESUME=1`.

On the first run, the sparse cost matrix is built from the teacher token embeddings and cached under `cost_matrix/`, and subsequent runs reuse it. One checkpoint is saved per epoch under `results/gpt2/train/<run>/<step>/`, and the validation ROUGE-L of every epoch is logged in `results/gpt2/train/<run>/log.txt`.


#### Key Arguments

- `--amid-div-name`: divergence (`sink`: Sinkhorn divergence (WASD), `wass`: entropy-regularized Wasserstein distance without the self-transport correction)
- `--amid-alpha`, `--amid-lam`: assistant distribution hyperparameters of AMiD ($\alpha$, $\lambda$)
- `--wd-cost-type`: distance between token embeddings used as the transport cost (`cos` or `L2`)
- `--wd-cost-emb`: whose token embeddings define the cost (`teacher` or `student`)
- `--wd-cost-dim`: truncation hyperparameter $k$ (nearest-$k$ neighbors kept in the sparse cost matrix)
- `--wd-epsilon`: entropy regularization hyperparameter ($\varepsilon$)
- `--wd-max-iter`: number of Sinkhorn / fixed-point iterations
- `--wd-lambda`: weight of the WASD loss
- `--student-temp`: temperature applied to the student logits during training
- `--wd-sinkhorn-chunk`: number of positions processed per chunk in the scaling iterations (lower it if you run out of GPU memory)

Extra arguments are appended as the last (quoted) argument of the script, e.g. the entropy-regularized Wasserstein ablation:

```bash
bash ./scripts/gpt2/wasd/train_0.1B_1.5B.sh ./ 2012 1 -5 0.5 32 0.0001 abl_wass "--amid-div-name wass"
```

## DLA-GMD (default DLA objective, experimental)

Both DLA launchers now default to **DLA-induced Gaussian mixture divergence
(GMD)**. The existing `--type dlakd` (standalone/no-LM) and
`--type adaptive-amid-dlakd` (main/AMiD) continue to select the training
framework, not the divergence. Pass `--dla-objective legacy` to recover the
unchanged FKL + geometric MMD baseline described below. The positional
`BETA_GEO` argument has been removed. Only legacy runs use the named
`--dla-geo-weight` flag; GMD needs neither beta nor the legacy chunk size.

At each supervised position, use the existing normalized, centered teacher
DLA signatures `phi_v = (W B P)[v,:] / sqrt(S)`. In DLA space, each vocabulary
token is represented by `K(z|v) = N(z; phi_v, sigma² I)`. The teacher and
comparison distribution (student q or the AMiD assistant r) induce mixtures
`P(z) = sum_v p_v K(z|v)` and `Q(z) = sum_v r_v K(z|v)`. GMD is
`KL(P||Q)`, a single divergence, not a sum of additional KD terms.

Samples are drawn by `v ~ Categorical(p), z = phi_v + sigma * noise`, with
standard normal noise. The default estimator uses the KL chain rule:

```
rho_p(v|z) = p_v K(z|v)/P(z)
rho_r(v|z) = r_v K(z|v)/Q(z)
GMD_hat = KL(p||r) - mean_z KL(rho_p(.|z)||rho_r(.|z))
gradient_wrt_comparison_logits = r - p + mean_z(rho_p - rho_r)
```

This is an unbiased estimator of the *same* mixture KL, not an additional
FKL loss or a tunable regularizer. With small bandwidth it reduces sampling
noise and at p=r its stochastic gradient vanishes. Variance reduction is
not guaranteed for every bandwidth. `--gmd-estimator direct` selects the
plain log-mixture-ratio estimator. If the discrete KL is infinite due to
support mismatch, the chain estimator falls back to the direct estimator
for those contexts. Finite-M estimates can be negative; they are not clamped.

### Default bandwidth, memory and sampling

| Flag | Default | Meaning |
| --- | --- | --- |
| `--dla-objective` | `gmd` | `legacy` restores original FKL + MMD |
| `--gmd-estimator` | `chain` | KL chain-rule or `direct` Monte Carlo |
| `--gmd-bandwidth` | `fixed` | `adaptive` selects a separate teacher-only bandwidth per supervised context |
| `--gmd-sigma` | auto | Explicit fixed positive bandwidth (fixed mode only) |
| `--gmd-sigma-scale` | 0.25 | Multiplier of the global (fixed) or local (adaptive) median distance |
| `--gmd-num-samples` | 8 | Independent teacher mixture samples per supervised position |
| `--gmd-context-chunk-size` | 8 | Contexts per FP32 computation chunk |
| `--gmd-vocab-chunk-size` | 0 | Full vocabulary fast path; positive value streams vocabulary in two passes |

Fixed-mode auto calibration projects only the teacher's top 8 tokens for up to 64
evenly spaced supervised contexts per rank, pools positive finite pairwise
DLA distances across ranks, and fixes sigma to the configured scale times their median on
the first informative batch. If there are no positive distances, calibration
remains pending (the temporary sigma 0.01 is logged until resolution; useful
for empty/degenerate batches). This is an initial heuristic, not a tuned
bandwidth. The realized bandwidth and median are logged in `dla_metrics.jsonl`.
An independent rank-seeded generator does not perturb the rollout RNG.

For the adaptive v6 experiment, use `--gmd-bandwidth adaptive`
`--gmd-sigma-scale 0.5 --gmd-num-samples 16`. Each supervised context
uses its own median of positive finite pairwise DLA distances among its
teacher top 8 tokens, multiplied by the sigma scale. That scalar is shared
by every kernel in both mixtures and is not differentiated. Zero or
nonfinite distances are ignored; if none remain, the globally calibrated
sigma (or temporary 0.01 while calibration is pending) is used. The top 8
only determine bandwidth, never truncate the vocabulary. No multi-scale
objective or AMiD/LM changes are made. Fixed/v5 defaults and shell launchers
remain unchanged.

The implementation in `distillm/dla_gmd.py` computes Gaussian log kernels
using matrix products, stable logsumexp, and a common sample-dependent
shift that cancels in the density ratio. It never constructs a
`[contexts, samples, vocabulary, components]` broadcast tensor.
With context chunk C, vocabulary V, R components and M samples, the full
path uses `[C,V,R]` and `[C,M,V]` temporaries; optional vocabulary
chunking bounds those temporaries by the requested vocabulary chunk size,
but requires a second projection pass for the posterior moments. Every
token contributes to both mixture densities (no top-k truncation).
The custom backward saves only the supervised-position gradient `[N,V]`
and positions, with the appropriate AMiD and student-temperature chain rule.

Unlike the legacy factorized first-moment loss, GMD still requires
O(V d R) signature computation and O(M V R) kernel computation per
supervised context; chunking limits memory, not total FLOPs. Benchmark
runtime and peak GPU memory on the actual training GPU before committing
to a long run. The default sigma, sample count and chunk sizes have not
been tuned on the real model.

### Running GMD or the preserved baseline

```bash
# Default GMD, main/AMiD setting
bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh ./ 2012 1 8 0.0001 gmd_pilot

# Default GMD, standalone/no-LM setting
bash scripts/gpt2/dlakd/train_0.1B_1.5B_nolm.sh ./ 2012 1 8 0.0001 gmd_pilot

# Fixed bandwidth (illustrative, not a recommended tuned value), direct estimator
bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh ./ 2012 1 8 0.0001 gmd_direct \
  --gmd-sigma 0.03 --gmd-estimator direct --gmd-num-samples 16

# v6: adaptive bandwidth with 16 samples and scale 0.5
bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh ./ 2012 1 16 0.0001 v6_adaptive_m16_s05 \
  --gradient-accumulation-steps 2 --epochs 20 \
  --gmd-bandwidth adaptive --gmd-num-samples 16 --gmd-sigma-scale 0.5 \
  --hf-repo-id vohuutridung/DLA-KD \
  --hf-folder gpt2-xl-to-base/v6_20epochs_gmd_amid_adaptive_m16_s05

# Legacy FKL + geometric MMD (main/AMiD)
bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh ./ 2012 1 16 0.0001 legacy \
  --dla-objective legacy --dla-geo-weight 2000
```

Both launchers now accept
`BASE_PATH MASTER_PORT GPU_NUM BATCH_SIZE LR SAVE_NAME [extra flags...]`.
GMD is the Python default, so no objective-specific flags are required.
Default GMD local names include a `gmd` tag instead of a beta tag. Use a
distinct `SAVE_NAME` or `--save` for separate GMD experiments, and pass
`--dla-objective legacy --dla-geo-weight BETA` to run the legacy loss.
The current `train.sh` uploads to `gpt2-xl-to-base/v5_20epochs_gmd_amid`.
Evaluation is currently commented out in `run_all.sh`; its separate
`eval.sh` still points to the legacy v4 folder. If evaluating GMD, pass the
v5 folder to `scripts/gpt2/eval/run_eval.sh`. The HF_TOKEN placeholder in
`run_all.sh` must be replaced or the authenticated launcher run directly.

GMD uses the existing `dla_metrics.jsonl` and `log.txt` so checkpoint
upload continues to include diagnostics. The JSONL records token-weighted
GMD loss, direct MC estimate, discrete KL and posterior KL diagnostics,
estimated per-context MC variance of the sample mean (both estimators),
negative-estimate fraction, support mismatches, gradient norm RMS, and
realized bandwidth/configuration. The discrete KL and posterior KL are
diagnostics of the chain-rule estimator, not additional objectives. Undefined
or nonfinite diagnostics are serialized as null. The ordinary training
`kd_loss` retains the existing rank/microbatch averaging convention.
Bandwidth diagnostics include token-weighted mean, standard deviation,
min/max, p10/p50/p90, and fallback count/fraction. Quantiles pool actual
supervised contexts across ranks per logging window. In adaptive mode
`gmd_sigma` is the window mean, and `gmd_fallback_sigma` records the global
reference. `gmd_geometry_ratio` is the ratio of pooled posterior KL to
pooled discrete KL (not a gradient ratio).

CPU reference/gradient tests (including AMiD, fixed samples, streaming
vocabulary, mask and limiting-behavior checks):

```bash
python tools/test_dla_gmd.py
python tools/test_dlakd.py
python tools/test_dla_metrics.py
python tools/test_gmd_pipeline.py
python tools/test_hf_upload.py
```

Optional loss-only synthetic benchmark on the target GPU (no downloads,
training, model forward or actual student parameter updates):

```bash
python tools/benchmark_dla_gmd.py --device cuda --vocab 50257 --hidden 1600 \
  --components 97 --contexts 32 --num-samples 16 --context-chunk 8 \
  --bandwidth adaptive --sigma-scale 0.5
```

It reports median forward/backward times and incremental peak allocated
CUDA memory for both objectives. Increase the context count to a realistic
microbatch only after a successful smaller run. The numbers are not total
model training runtime or total GPU memory.

For an actual short GPU training stress test, after the normal setup has
downloaded the models and datasets, keep the production microbatch size
and GMD parameters but cap training at two optimizer updates. Save and
validate a local checkpoint at the end, without HF upload:

```bash
STRESS_DIR="./results/gpt2/stress/gmd-$(date +%Y%m%d-%H%M%S)"
bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
  ./ 2012 1 16 0.0001 stress \
  --gradient-accumulation-steps 2 --epochs 1 --total-iters 2 \
  --train-num 64 --dev-num 8 --eval-batch-size 4 \
  --gmd-estimator chain --gmd-bandwidth adaptive --gmd-num-samples 16 --gmd-sigma-scale 0.5 \
  --gmd-context-chunk-size 8 --gmd-vocab-chunk-size 0 \
  --save-interval 2 --eval-interval 2 --log-interval 1 --mid-log-num 2 \
  --save "$STRESS_DIR"
```

Expect two optimizer updates (four training microbatches), two
`dla_metrics.jsonl` records, and a local checkpoint at `$STRESS_DIR/2`
with a matching validation entry in `checkpoint_metrics.jsonl`.

## DLA-KD legacy (experimental baseline)

The original loss, selected with `--dla-objective legacy`, is an independent distillation objective, usable
with or without AMiD and without Sinkhorn iterations or a static token-cost matrix. At each supervised
next-token position, let `p` and `q` be the teacher and student softmax
distributions. `B` contains the teacher's embedding/initial residual,
attention updates, and MLP updates after applying the frozen final normalization
statistics. `W` is the teacher LM head and `P = I - 11ᵀ/R` centers the `R`
component axis. The objective is

```
FKL(p, q) + beta_geo * ||P Bᵀ Wᵀ (p - q)||² / S
S = (||B P||_F² + eps) * (||W||_F² / V)
```

The implementation in `distillm/dlakd.py` collects only positions with
`label != -100` and performs the factorized projections in FP32 chunks. Its
custom backward uses the analytic first-order gradient of the actual scalar
objective; the frozen teacher and its hooks are not part of the backward graph.
It requires identical token IDs/vocabulary between teacher and student, not
identical depth or hidden size. Teacher residual extraction supports GPT-2
(LayerNorm) and Llama, Qwen2/Qwen3, and Mistral-style dense pre-norm decoders
(RMSNorm); other architectures fail explicitly. There is no inference overhead.

### Pilot experiment without AMiD, pretraining data, or on-policy rollouts

Use the same original student checkpoint and teacher checkpoint as the WASD
`nolm` comparison. The launcher accepts
`BASE_PATH MASTER_PORT GPU_NUM BATCH_SIZE LR SAVE_NAME [extra flags...]`:

```bash
# Standalone DLA-KD: beta_geo=1 (initial value, not tuned)
bash scripts/gpt2/dlakd/train_0.1B_1.5B_nolm.sh ./ 2012 1 8 0.0001 pilot --dla-objective legacy --dla-geo-weight 1

# Matched pure FKL baseline, with no DLA hooks
bash scripts/gpt2/dlakd/train_0.1B_1.5B_nolm.sh ./ 2013 1 8 0.0001 fkl --dla-objective legacy --dla-geo-weight 0

# Sweep geometric weight / reduce temporary geometry memory
bash scripts/gpt2/dlakd/train_0.1B_1.5B_nolm.sh ./ 2014 1 8 0.0001 beta100 --dla-objective legacy --dla-geo-weight 100 --dla-chunk-size 64
```

`--type dlakd` selects the standalone training setting; `--dla-objective legacy` selects this loss. `--dla-geo-weight` defaults to
1, `--dla-eps` to `1e-8`, and `--dla-chunk-size` to 128. Both GPT-2 DLA-KD
launchers default to student temperature 2, matching the existing WASD script.
Use `--student-temp 1` to reproduce the earlier temperature-1 setting. Geometry weight still
needs validation: the normalization can make its magnitude substantially smaller
than KL. Logs include `dla_fkl`, `dla_geo`, and `dla_weighted_geo`. The reported
FKL is the true KL, unlike the legacy `forward_kl` implementation, which reports
cross-entropy (the difference is the teacher's entropy, constant for the same
batch and teacher).

### DLA-KD training diagnostics

Every `--log-interval` optimizer steps (default 4 in the launchers), the training
run writes the DLA loss and gradient diagnostics to `log.txt` and appends one
JSON record to `dla_metrics.jsonl` in the same run directory. The final partial
window is also written. Use `--log-interval 1` for finer-grained logging. The
JSONL is reset when a new training run starts in the same directory.

| Field | Meaning |
| --- | --- |
| `dla_fkl`, `dla_geo`, `dla_weighted_geo` | Mean local microbatch losses, averaged across ranks and the window; weighted geo is `beta * geo` |
| `dla_loss_ratio` | Weighted geo loss / FKL loss |
| `dla_grad_fkl_rms`, `dla_grad_geo_rms` | Root mean squared L2 norm of the individual logit gradients over supervised tokens (unweighted) |
| `dla_grad_weighted_geo_rms` | `beta * dla_grad_geo_rms` |
| `dla_grad_ratio` | Weighted geo gradient RMS / FKL gradient RMS |
| `dla_grad_cosine` | Cosine between concatenated FKL and geo token-logit gradients |
| `dla_grad_kd_rms` | RMS of the combined FKL + weighted geo logit gradient |

For each supervised token, these are gradients of its individual loss w.r.t.
the student's logits (including the student temperature derivative), before
batch mean reduction. Sums of squared norms and dot products are pooled across
all ranks and microbatches before computing ratios/cosine, avoiding an average
of per-batch ratios. The raw sums, token count, overall training and KD losses,
beta, learning rate, epoch, step counters, world size, student temperature,
KD ratio, DLA target, AMiD alpha/lambda, and accumulation settings are also stored for
offline analysis. These are **not** parameter gradients; auxiliary LM loss,
backpropagation through the student network, gradient accumulation/averaging,
AMP scaling and clipping are not included. The statistics reuse the analytic
gradient calculations without any extra teacher forward or backward. Undefined
metrics are JSON `null` (including uncomputed unweighted geo terms at beta=0).
When HF checkpoint publication is enabled, these diagnostics are included
alongside the selected checkpoint, so they survive deletion of the training
instance.

### Main setting: DLA-KD with AMiD

`train_0.1B_1.5B.sh` (without `_nolm`) uses the original main training setup
with student SFT initialization, adaptive student rollouts, replay buffer and
OpenWebText auxiliary LM loss. It selects `--type adaptive-amid-dlakd`, using
WASD's assistant-distribution defaults `--amid-alpha -5 --amid-lam 0.5`
and order `pr`. For alpha < 1, the assistant is the normalized power mean:

```
a = (1 - alpha) / 2
r(v) ∝ [lambda * p(v)^a + (1 - lambda) * q(v)^a]^(1/a)
L_KD = FKL(p, r) + beta_geo * ||P Bᵀ Wᵀ (p - r)||² / S
```

For alpha >= 1 the assistant follows the repo's AMiD geometric-mean branch.
Both loss terms differentiate through `r` to the student logits; the teacher
remains frozen. Only the comparison distribution changes, not the DLA
geometry/normalization or the auxiliary LM loss. No WASD sparse cost matrix
or Sinkhorn solver is used. Beta=0 in main is AMiD FKL(p,r), rather than
ordinary FKL(p,q). Pass `--amid-lam 0` to reproduce the previous main pipeline
without the mixture, or override alpha/lambda using the existing AMiD flags.
Main checkpoints now use `main_amid_...` run names to avoid reusing the old
standalone `main_...` run paths. The `_nolm` launcher remains standalone.

```bash
bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh ./ 2012 1 16 0.0001 amid_pilot \
  --dla-objective legacy --dla-geo-weight 2000 --gradient-accumulation-steps 2 --amid-alpha -5 --amid-lam 0.5
```

Batch size 8 is deliberately
conservative because storing residual updates at supervised positions still has
a memory cost. Chunking limits FP32 intermediates, not the stored teacher
components or vocabulary-sized student gradients. Actual training speed and
peak GPU memory must be measured on the target machine.

Run the CPU math, mask, gradient, and tiny-model checks with:

```bash
python tools/test_dlakd.py
```

### Upload the best checkpoint to Hugging Face

Add `--hf-repo-id username/model-name` to either DLA-KD launcher to upload
the saved checkpoint with the highest validation ROUGE-L after successful
training. No upload is performed by default. Authenticate first with a
write-scoped `HF_TOKEN` environment variable (e.g. from Kaggle Secrets) or
`hf auth login`.

```bash
bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh ./ 2012 2 8 0.0001 gmd_pilot \
  --hf-repo-id username/dlakd-gmd-gpt2-pilot
```

The selected model checkpoint folder (weights, config, tokenizer) is
uploaded, once after all training workers exit, together with the following
analysis files copied from the training run into that same checkpoint folder:

| File | Contents |
| --- | --- |
| `dla_metrics.jsonl` | Full training history of DLA-KD losses and logit-gradient diagnostics |
| `checkpoint_metrics.jsonl` | Validation ROUGE-L for each saved checkpoint |
| `log.txt` | Training and validation text logs |
| `args.json` | Training arguments and hyperparameters |
| `best_checkpoint.json` | Selected checkpoint step, validation ROUGE-L, and analysis file manifest |

Logs cover the full training run, not just the steps up to the best checkpoint.
Older runs missing some analysis files are supported with a warning; no
placeholder logs are generated. Other checkpoints, generated responses, and
unrelated run files are not copied into the upload. Wait for `Upload complete`
before deleting an ephemeral GPU instance. The later five-benchmark evaluation
produces its own results and is not part of this training-time upload.

Newly created model repositories
are public by default; `--hf-private` opts into a new private repository. An
existing repository keeps its current visibility. Use a distinct repo per run
or `--hf-folder experiment-name` (alias: `--hf-path-in-repo`) to upload into a
subfolder instead of overwriting matching filenames at the root. For example,
to store a run in an existing public model repository:

```bash
bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh ./ 2012 2 8 0.0001 pilot \
  --dla-objective legacy --dla-geo-weight 2.0 --hf-repo-id username/dlakd-checkpoints --hf-folder gpt2-xl-to-base/beta2
```

Both evaluation and upload use `tools/find_best_ckpt.py`, which reads exact
checkpoint/validation pairs from `checkpoint_metrics.jsonl` for new training
runs (and falls back to the original log-based selection for older runs).
Keep checkpoint and validation intervals aligned, as only saved checkpoints
with validation ROUGE-L are eligible. If upload fails, local checkpoints are
preserved; retry without training again:

```bash
python tools/upload_best_ckpt.py \
  'results/gpt2/train/0.1B_1.5B#dlakd/main_amid_beta2.0_bs8_lr0.0001_pilot' \
  --repo-id username/dlakd-gpt2-pilot --hf-folder gpt2-xl-to-base/beta2
```

## Evaluation

Our evaluation scripts are directly adapted from [AMiD](https://github.com/aailab-kaist/AMiD) and [MiniLLM](https://github.com/microsoft/LMOps/tree/main/minillm).

Run the evaluation from the repository root with either a checkpoint directory (`results/gpt2/train/<run>/<step>`) or a run directory (`results/gpt2/train/<run>`). For a run directory the checkpoint with the best validation ROUGE-L is selected automatically. Both absolute paths and paths relative to `results/gpt2/train/` are accepted.

```bash
bash ./scripts/gpt2/eval/run_eval.sh ${CKPT_OR_RUN} ${MASTER_PORT}
```

You can also use a named training run or a Hugging Face model folder without
constructing the configuration-specific checkpoint path:

```bash
# Latest locally saved and validated run; choose its best validation ROUGE-L
bash scripts/gpt2/eval/run_eval.sh --latest --gpu-num 2 --num-seeds 2

# Match the SAVE_NAME argument of the training launcher (e.g. pilot)
bash scripts/gpt2/eval/run_eval.sh --run-name pilot --gpu-num 2 --num-seeds 2

# If multiple configurations share that name, explicitly select the newest
bash scripts/gpt2/eval/run_eval.sh --run-name pilot --latest --gpu-num 2 --num-seeds 2

# Evaluate the best checkpoint previously uploaded to a public HF model repo
bash scripts/gpt2/eval/run_eval.sh --hf-repo-id username/DLA-KD \
  --hf-folder gpt2-xl-to-base/beta2 --gpu-num 2 --num-seeds 2
```

Local discovery searches `results/gpt2/train/` for runs with saved, validated
checkpoints. `--latest` refers to the most recently updated validation record,
not necessarily a finished run; an ambiguous name without `--latest` fails
with the matching candidates. Explicit checkpoint/run paths remain supported.
HF evaluation downloads only direct files in the selected folder using the Hub
cache. Omit `--hf-folder` for a model stored at the repo root, and optionally
pass `--hf-revision <branch/tag/commit>`. All evaluations share the same pinned
commit; their output name includes the source and commit to avoid collisions
with other models. Public HF repos do not require a token. Both sources still
require the five evaluation datasets under `data/` as described above.

By default this evaluates the five benchmarks (Dolly, Self-Instruct, Vicuna,
Super NI, UnNI) with five seeds (`10 20 30 40 50`) on one GPU per evaluation.
It writes the outputs to `results/gpt2/eval_main/` and summarizes the mean and
standard deviation of ROUGE-L over the selected seeds. Use multiple GPUs to
distribute examples within each benchmark/seed, or reduce the seed count for
a quick pilot:

```bash
# Positional: checkpoint, master port, GPU count, seed count
bash ./scripts/gpt2/eval/run_eval.sh "${CKPT_OR_RUN}" 29500 2 3

# Equivalent named options; seeds 10, 20, 30 (15 evaluations total)
bash ./scripts/gpt2/eval/run_eval.sh "${CKPT_OR_RUN}" --gpu-num 2 --num-seeds 3

# Explicit seed list (10 evaluations total)
bash ./scripts/gpt2/eval/run_eval.sh "${CKPT_OR_RUN}" --gpu-num 2 --seeds 10,30

# Batch size 32 per GPU (64 examples per distributed batch on two GPUs)
bash ./scripts/gpt2/eval/run_eval.sh --latest --gpu-num 2 --num-seeds 2 --eval-batch-size 32
```

`--num-seeds` accepts 1–5 and takes the first N standard seeds. The default
evaluation batch size is 16 per GPU; override it with `--eval-batch-size N`
for either local or HF evaluation. Nonstandard seed selections use a summary
filename suffixed with `_seeds10-20-30` (for example), leaving the canonical
five-seed summary untouched. As generation uses rank-dependent RNG, keep the
GPU count and evaluation batch size fixed when comparing sampled results across methods.


## Acknowledgements

This codebase builds upon and is inspired by:

- **AMiD**: https://github.com/aailab-kaist/AMiD
- **CSD**: https://github.com/aailab-kaist/CSD
- **MiniLLM**: https://github.com/microsoft/LMOps/tree/main/minillm
- **DistiLLM**: https://github.com/jongwooko/distillm
- **ABKD**: https://github.com/ghwang-s/abkd


## Citation

```bibtex
@inproceedings{
na2026wasd,
title={{WASD}: Wasserstein-based Knowledge Distillation for Large Language Models},
author={Byeonghu Na and Donghyeok Shin and Yeongmin Kim and Mina Kang and Il-Chul Moon},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
}
```

## Modal: persistent, resumable DLAKD / WASD training (opt-in)

`run_modal.py` enables full DeepSpeed training-state checkpoints in a Modal
Volume v2 (`dlakd-storage-v2`). The ordinary Vast.ai workflow is unchanged:
`bash run_all.sh` still creates only its original Hugging Face checkpoints,
unless `--auto-resume` or `DLAKD_AUTO_RESUME=1` is explicitly selected.

Commit and push the updated `dlakd` branch **before** starting the Modal job;
the launcher clones the remote repository. Start a new run with:

```bash
modal run --detach run_modal.py
```

Record the printed run ID (different from the Modal job ID). Automatic
retries use this same ID and the same Git commit. If the job is no longer
retrying, manually reopen it with:

```bash
modal run --detach run_modal.py --run-id YOUR_RUN_ID
```

### Reproduce WASD Table 3 on Modal

The same launcher also supports the original WASD + AMiD (with LM) runner,
with no changes to the original loss, 20 epochs, LR, seed, or evaluation
hyperparameters. The default single A100-80GB configuration uses batch size 8
and accumulation 4 for either student (effective batch size 32).

```bash
# Use the same microbatch/accumulation as the previous 0.1B reproduction.
modal run --detach run_modal.py --wasd-size 0.1B
# Or reproduce the medium student.
modal run --detach run_modal.py --wasd-size 0.3B
# Optional: select another factorization and name the output folder.
modal run --detach run_modal.py --wasd-size 0.1B --batch-size 16 --grad-accum 2 --run-name wasd_v2_20epochs
# Choose a larger GPU and the original batch size.
modal run --detach run_modal.py --gpu H200 --wasd-size 0.3B --batch-size 32 --grad-accum 1 --run-name wasd_v2_20epochs
```

The optional `--gpu` flag also works for DLAKD. It defaults to `A100-80GB`
and accepts one GPU: `A100`, `A100-40GB`, `A100-80GB`, `H100`,
`'H100!'`, `H200`, `RTX-PRO-6000`, `B200`, `L40S`, `A10`, or `L4`.
These GPU names do not guarantee a given recipe fits in memory. T4 lacks
native BF16 support, while B300 and B200+ upgrades require a newer CUDA
image; these are not accepted. See [Modal GPU documentation](https://modal.com/docs/guide/gpu)
and [pricing](https://modal.com/pricing).

Only one of `--batch-size` and `--grad-accum` is necessary: the other is
inferred to preserve effective batch size 32. Larger microbatches can
exhaust GPU memory. For a manual retry, pass the same run ID, model size and
(if changed) GPU, batch/accumulation and run-name arguments:

```bash
modal run --detach run_modal.py --wasd-size 0.1B --run-id YOUR_RUN_ID
```

WASD uses the same `huggingface-secret` (with `HF_TOKEN`), persistent volume,
automatic retries, and resume cadence (50 optimizer steps by default).
Each run uploads the best validation checkpoint to
`vohuutridung/DLA-KD/gpt2-xl-to-base/wasd_modal_<run-id>` or
`vohuutridung/DLA-KD/gpt2-xl-to-medium/wasd_modal_<run-id>`, so previous Vast.ai
results are not overwritten by default. With `--run-name`, the given name
replaces `wasd_modal_<run-id>` in both local training and HF output paths.
Choose a unique name to avoid overwriting an existing HF experiment.
A fresh container rebuilds the teacher-based
sparse cost kernel rather than trusting a potentially partial cache.
Use the original command without `--wasd-size` for DLAKD. These are separate
recipes and must not share a run ID. As with DLAKD, validate on real CUDA and
DeepSpeed before relying on resumability for long jobs.

Do not run two live jobs with the same run ID. To try another recipe, use a
new ID (the default). Each run has isolated `results`, `processed_data`,
`data`, and `checkpoints` directories under `/storage/runs/<run-id>`; data is
reused on retries of that run, not shared across different run IDs. The
successful setup marker prevents repeating the setup stage in `run_all.sh`.

Resume checkpoints are stored in `.ds_resume/step-*` inside each training
output directory, separately from the numeric Hugging Face exports used for
best-checkpoint selection. All ranks call DeepSpeed's checkpoint APIs, and
rank-local sidecars contain RNG state (Python, NumPy, Torch CPU/CUDA and GMD),
AMiD adaptive threshold, validation loss, replay buffer, data-loader cursors,
and in-flight logging statistics. A completion manifest is published only
after syncing the underlying files to the v2 Volume. A second sync persists
the manifest; the two newest complete DeepSpeed checkpoints are retained.
By default, DeepSpeed resume checkpoints are saved every **50 optimizer steps**
(after gradient accumulation), plus at HF-export boundaries and the final step.
The existing epoch-sized HF checkpoint and validation intervals stay unchanged.
To change the cadence for a new Modal run:

```bash
modal run --detach run_modal.py --resume-save-interval 100
```

Alternatively set `RESUME_SAVE_INTERVAL` in `run_modal.py`, or pass
`--resume-save-interval 100` directly to an auto-resume training launcher.
The interval is part of the run configuration; automatic and manual retries
reuse it. Runs pinned to the previous implementation retain their old cadence.

A retry skips an already finished training loop and retries the existing HF
upload if needed. Logs and newer numeric model exports are rolled back to
the selected durable checkpoint to prevent duplicate/stale metrics.
The run's configuration (including GPU count, batch size, accumulation,
DeepSpeed configuration, dependencies and Git revision) must stay compatible.
Do not reuse a run ID for a different experiment. This is ordinary ZeRO-1
resume, not elastic training across a different world size or guaranteed
bitwise equality across GPU hardware/configurations. Data-loader cursor
reconstruction assumes the current deterministic LM dataset and collator.

Offline verification (real DLAKD loop + simulated DeepSpeed API, no GPU):

```bash
python tools/test_training_resume.py
python tools/test_gmd_pipeline.py
python tools/test_hf_upload.py
```

For production use, first verify a short real CUDA/DeepSpeed run with a
checkpoint and a forced restart. `modal volume ls dlakd-storage-v2` lists
the persistent data. The volume also retains HF exports and model/data
files; remove unwanted run directories explicitly after preserving any
needed artifacts.
