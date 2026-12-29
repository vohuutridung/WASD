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

## Probability Gradient (PG)

Run from the repository root after the same setup as GMD. Each completed run uploads
its best checkpoint and logs to `sonspeed/DLA-KD` under
`gpt2-xl-to-base/pg/20epochs_amid_t2_<rule>_a<alpha>_<reduction>`.

```bash
# Default: tangent, alpha 0.5, equal weight per nonempty sample
bash scripts/gpt2/pg/train.sh

# Matched controls, one training run per rule
PG_RULES="uniform mean doc center" bash scripts/gpt2/pg/train.sh

# Pairwise Consensus with the same token mean as pg_tangent_token (A)
bash scripts/gpt2/pg/train_pairwise.sh

# Optional baseline with equal weight per token, matching the old KL reduction
PG_RULES=uniform PG_REDUCTION=token bash scripts/gpt2/pg/train.sh

# Take token directions from the gradient of the AMiD loss (adds _amidgrad to the names)
PG_DIRECTION=amid PG_REDUCTION=token bash scripts/gpt2/pg/train.sh

# Replace the KL by the AB divergence with AMiD's exponents (adds _ab0.2-0.7 to the names)
PG_AB="0.2 0.7" PG_DIRECTION=amid PG_REDUCTION=token bash scripts/gpt2/pg/train.sh

# The same with the GPT-2 Medium (0.3B) student, uploaded under gpt2-xl-to-medium/pg
hf download MiniLLM/init-gpt2-340M --local-dir results/gpt2/train/init/gpt2-medium
PG_STUDENT=0.3B PG_AB="0.2 0.7" PG_DIRECTION=amid PG_REDUCTION=token bash scripts/gpt2/pg/train.sh
```

The launcher reuses GPT-2 XL → base, Dolly, OpenWebText, adaptive generation,
AMiD (alpha −5, lambda 0.5), batch size 16 on one GPU, accumulation 2,
learning rate 1e−4, 20 epochs and seed 10. It selects `--dla-objective pg`.
The default GMD launcher stays unchanged. PG needs a shared vocabulary with
identical token IDs and uses no DLA hooks or bandwidth calibration.

For each supervised position, normalize `softmax(student / 2) - softmax(teacher)`
to a unit vector before AMiD. This is `PG_DIRECTION=residual`, the default, and is
the gradient of KL(teacher || student). `PG_DIRECTION=amid` instead normalizes the
gradient of KL(teacher || AMiD assistant) with respect to the student logits, which
is the gradient used by the training loss. Each row of the local microbatch is one sample.
Scoring excludes ignored labels and empty samples. Accumulation does not combine
reference sets. The reference excludes the current sample in every alignment rule.

| PG_RULES | Score |
| --- | --- |
| uniform | Always use weight one |
| mean | Dot product with the mean direction of all other tokens |
| doc | Dot product with the average of the other sample means |
| center | Subtract the within-sample mean from the doc score |
| tangent | Project the doc reference perpendicular to the current sample mean before the dot product |
| pairwise | Average the relative alignment of each token against its within-sample peers |

For `pairwise`, let `X[i,b]` be the dot product of token i's unit direction
and the mean direction in another nonempty sample b. For each pair i, j in
the same sample, set `D = X[i,:] - X[j,:]` and compute
`C[i,j] = mean(D) / max(sqrt(mean(D²)), 1e-12)` over the other samples.
Use `1 + PG_ALPHA * mean(C[i,j] for j != i)` directly. Antisymmetry keeps
each sample's mean weight at one. Single-token samples and batches with
fewer than two other nonempty samples use unit weights. The dedicated
launcher uses alpha 0.5 and averages over all supervised tokens.

For the other rules, divide scores by their RMS over valid tokens plus a small epsilon, take tanh,
then subtract the within-sample average of the transformed scores. Multiply
by `PG_ALPHA` (0 to 0.5) and add one. These detached weights average one per
sample. With fewer than two nonempty samples, all valid tokens get weight one.
The loss averages weighted KL(teacher || AMiD assistant) first within each
sample, then across nonempty samples. `PG_REDUCTION=token` averages directly
over valid tokens. Use the same reduction when comparing rules.

`PG_CHUNK_SIZE` (default 128) limits positions per full-vocabulary chunk.
`dla_metrics.jsonl` records the rule, reduction, valid sample and token counts,
weight mean and standard deviation, and KD loss. Run the CPU checks with
`python3 tools/test_probability_gradient.py`.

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

### Interpolating between KL and GMD

`--gmd-interp s` trains on

```
L_s = (1-s) * KL(p||r) + s * GMD = KL(p||r) - s * E_z KL(rho_p(.|z)||rho_r(.|z))
```

The default `s=1` is the pure GMD objective above. Lower values penalize
confusions between tokens with similar DLA signatures more strongly. The
discrete KL is exact, so with the chain estimator the Monte Carlo variance
of the loss scales with `s^2`. Contexts whose discrete KL is infinite keep
pure GMD. `s=0` is KL on the selected target (the AMiD assistant in main),
but still pays the kernel cost for diagnostics.

`gmd_loss` in the logs is `L_s`; `gmd_discrete_fkl` and `gmd_posterior_kl`
are unweighted, so pure GMD is their difference. `gmd_interp` is recorded too.

### Up-weighting the fine error

Both mixtures use the same kernel, so the KL chain rule on (token, z) gives
`KL(p||r) = KL(P||Q) + E_z KL(rho_p||rho_r)`: a coarse error, still visible at
the kernel resolution, plus a fine error in the token identity given z. GMD
keeps only the coarse error. `--gmd-fine-weight c` (c > 0) instead trains on

```
L_c = KL(p||r) + c * E_z KL(rho_p||rho_r) = coarse + (1+c) * fine
```

which penalizes confusions between tokens with similar DLA signatures more,
not less. `c` is the multiplier of a constraint on the fine error. In
expectation `KL <= L_c <= (1+c) * KL`, with zero only at p=r. It is forward only and
cannot be combined with `--gmd-interp` or `--gmd-reverse-weight`. Contexts
whose discrete KL is infinite keep pure GMD. In the logs `gmd_loss` is `L_c`,
`gmd_posterior_kl` is the unweighted fine error, `gmd_fine_weight` is `c` and
`gmd_interp` is null.

### Weighting the KL per position

`--gmd-kl-weight` (with `--gmd-interp 0`) keeps the full discrete KL and uses
the geometry only to decide how much each supervised position counts:

```
L = mean_t (1 + gamma * omega_t) * KL(p_t||r_t),   omega_t in [0, 1], detached
geo:   omega = E_z[1 - min(1, P(z)/Q(z))],  z = phi(y_t) + sigma_w * noise
token: omega = 1 - min(1, p(y_t)/q(y_t))     (control: no geometry)
kl:    omega = 1 - exp(-KL(p_t||r_t))        (control: size of the KL only)
```

`y_t` is the token of the sequence, gold or student-generated. `P` and `Q` are
the mixtures of the teacher and of the student at temperature 1 (not the
assistant), so `geo` is the rejection probability of speculative sampling,
smoothed over tokens with similar DLA signatures. `sigma_w` is
`--gmd-kl-weight-scale` times the median distance used for `--gmd-sigma-scale`.
Every weight is at least 1, so the loss is still zero only at p=r, and
`gamma=0` is exactly the plain KL. Weights are not normalized: a micro-batch is
entirely gold or entirely generated, and normalizing within it would remove the
difference between the two sources.

In the logs `gmd_loss` is weighted and `gmd_discrete_fkl` is not. The mean,
spread and share above 1/2 of `omega`, and its correlation with the KL, are
logged as `gmd_omega_*`. The weight has its own random generator.

### Reverse direction

`--gmd-reverse-weight eta` trains on

```
(1-eta) * [forward objective] + eta * [reverse objective]
reverse = (1-s) * KL(r||p) + s * KL(Q||P) = KL(r||p) - s * E_{z~Q} KL(rho_r(.|z)||rho_p(.|z))
gradient_wrt_comparison_logits = r * (log(r/p) - KL(r||p))
                                 - s * E_{z~Q}[rho_r * log(rho_r/rho_p) - r * KL(rho_r||rho_p)]
```

Reverse samples come from the comparison mixture Q. Because Q depends on the
student, this is the gradient of the integral over z, not the derivative of the
fixed-sample loss value; it is unbiased, and zero for every sample at p=r. The
kernel geometry and bandwidth still come from the teacher only. Values strictly
between 0 and 1 draw separate samples per direction and evaluate two kernels
(the vocabulary projection is shared on the full-vocabulary path).

In the logs, `gmd_discrete_fkl` and `gmd_posterior_kl` follow the selected
direction: at `eta=1` they are `KL(r||p)` and the reverse posterior KL, and in
between they are the weighted averages. `gmd_reverse_weight` is recorded too.

v8 (commented out in `scripts/gpt2/dlakd/train.sh`) is the v5 configuration (fixed bandwidth,
scale 0.25) in the reverse direction, with 16 samples instead of 8 because the
reverse gradient was noisier in synthetic checks.

v10 (commented out) is the v6 configuration (adaptive bandwidth, scale 0.5,
16 samples) with `--gmd-fine-weight 1.0`.

The script now runs v11: plain KL (`s=0`, fixed bandwidth) with the `geo`
weight. Each listed mode is a full sequential training with its own run
directory and HF folder. `gamma` is not tuned:

```bash
bash scripts/gpt2/dlakd/train.sh                          # geo, gamma 2
KL_WEIGHTS="token kl" bash scripts/gpt2/dlakd/train.sh    # controls
```

### Default bandwidth, memory and sampling

| Flag | Default | Meaning |
| --- | --- | --- |
| `--dla-objective` | `gmd` | `legacy` restores original FKL + MMD |
| `--gmd-estimator` | `chain` | KL chain-rule or `direct` Monte Carlo |
| `--gmd-interp` | 1.0 | `s` in `(1-s) * KL(p\|\|r) + s * GMD`, in [0, 1]; 1 is pure GMD, 0 is KL |
| `--gmd-reverse-weight` | 0.0 | Direction in [0, 1]: 0 is forward `KL(P\|\|Q)`, 1 is reverse `KL(Q\|\|P)`, else a weighted sum |
| `--gmd-fine-weight` | 0.0 | `c >= 0`; if positive, train on `KL(p\|\|r) + c * fine`; 0 is off |
| `--gmd-kl-weight` | `none` | `geo`, `token` or `kl`: weight the plain KL per position by `1 + gamma * omega` |
| `--gmd-kl-weight-gamma` | 2.0 | `gamma >= 0` |
| `--gmd-kl-weight-scale` | 0.5 | Bandwidth of the `geo` weight, multiplier of the median distance |
| `--gmd-kl-weight-samples` | 16 | Gaussian samples per position for the `geo` weight |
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
The current `train.sh` uploads to
`gpt2-xl-to-base/v8_20epochs_gmd_amid_fixed_m16_s025_rev<eta>_interp<s>`.
Evaluation is currently commented out in `run_all.sh`; its separate
`eval.sh` still points to the legacy v4 folder. If evaluating GMD, pass the
v8 folder to `scripts/gpt2/eval/run_eval.sh`. The HF_TOKEN placeholder in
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
