<div align="center">

# Nonstationary Row Filtering for Medical Image Classification

**Fourier analysis of nonstationary filtering via cyclic convolution and combination matrices — Section 5 experiments**

*P. Zizler · Z. MD K. Islam · J. Kalina*

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#-installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Dataset](https://img.shields.io/badge/dataset-OCTMNIST%20%28MedMNIST%20v2%2B%29-0A7BBB)](https://medmnist.com)
[![Theory checks](https://img.shields.io/badge/theory%20checks-105%2F105%20passing-2EA44F)](#-verifying-the-theory)
[![Runs](https://img.shields.io/badge/training%20runs-117-6F42C1)](#-results)

<br>

<img src="assets/fig_mask_response.png" width="95%" alt="Stationary vs nonstationary mask, convolution matrix and frequency response">

<sub><b>Top:</b> a stationary Gaussian mask gives a circulant operator and a <i>diagonal</i> frequency coupling.
<b>Bottom:</b> a spatially varying mask makes the filter width change along the row, and output frequencies start to couple to neighbouring input frequencies.</sub>

</div>

---

## 📌 Overview

This repository holds the code and results for **Section 5** of the paper. Sections 2–4 of the paper build an algebraic framework for filters whose kernel **changes with position**: mask matrices, the `conv` and `comb` operators, rank-one factorisations, and a frequency-domain decomposition. Section 5 tests that framework on real images.

**The question:** if a spatially varying (nonstationary) filter is used to denoise images, does it help a classifier more than a normal Gaussian blur or no filtering at all?

**The setup:** every image row of **OCTMNIST** (retinal OCT scans, 4 diagnostic classes) is treated as a 1‑D signal and passed through one of three arms. A **ResNet‑18** is then retrained from scratch for each arm:

| Arm | Filter | Mask matrix |
|---|---|---|
| **1 · None** | no denoising | — |
| **2 · Stationary** | classical Gaussian blur | $`C_{\text{stat}} = g_\sigma \mathbf{1}^\top`$ (circulant) |
| **3 · Nonstationary** | proposed position-dependent blur | two-Gaussian blend, exactly **rank 3** |

The comparison is run on clean data (§5.4) and under **Gaussian, heavy-tailed and speckle noise** at three levels each (§5.5). Every comparison uses **3 seeds**, a **paired McNemar test** and **Holm correction**.

---

## 📑 Contents

- [Key findings](#-key-findings)
- [How it works](#-how-it-works)
- [Results](#-results)
- [Installation](#-installation)
- [Quick start](#-quick-start)
- [Reproducing the paper](#-reproducing-the-paper)
- [Repository structure](#-repository-structure)
- [Experimental protocol](#-experimental-protocol)
- [Mapping to the protocol](#-mapping-to-the-protocol)
- [Verifying the theory](#-verifying-the-theory)
- [Notes and limitations](#-notes-and-limitations)
- [Citation](#-citation)

---

## 🔑 Key findings

> [!IMPORTANT]
> These are reported as measured, including the negative results. A condition counts as a finding only if the paired McNemar test survives Holm correction.

1. **Filtering clean images does not help.** On raw OCTMNIST, the nonstationary filter is *significantly worse* than no filtering (p<sub>Holm</sub> = 0.041) and worse than the stationary filter (p<sub>Holm</sub> = 0.017).
2. **At 28×28 there is no reliable benefit.** In all ten 28 px conditions, the nonstationary filter never significantly beats the unfiltered baseline. When a significant winner exists, it is usually the simpler stationary filter.
3. **Better images ≠ better diagnosis.** The nonstationary filter gives the best PSNR in **8 of 12** noisy conditions, but this almost never turns into better classification.
4. **One clear win: moderate heavy-tailed noise at 224×224.** Under contaminated noise at level 0.10, the proposed filter reaches **macro‑F1 0.886**, compared with 0.876 for no filtering (p<sub>Holm</sub> = 0.037) and 0.837 for the stationary filter (p<sub>Holm</sub> < 10⁻⁸). This did **not** carry over to Gaussian@0.10 or contaminated@0.20 at the same resolution.
5. **The cheap search proxy is not fully reliable.** In three 28 px conditions, the top configuration from the 12‑epoch proxy search lost its ranking under the full 100‑epoch protocol.

---

## 🧠 How it works

### Pipeline

```mermaid
flowchart LR
    A[("OCTMNIST<br/>uint8 · memory-mapped")] --> B["Scale to [0, 1]"]
    B --> C["Synthetic noise<br/>seeded per image"]
    C --> D{"Row filter"}
    D -->|Arm 1| E1["None"]
    D -->|Arm 2| E2["Stationary<br/>conv(C_stat)"]
    D -->|Arm 3| E3["Nonstationary<br/>conv(C)"]
    E1 & E2 & E3 --> F["ResNet-18<br/>retrained per arm"]
    F --> G["Accuracy · macro-F1 · AUC<br/>McNemar + Holm"]

    V["Validation split only"] -.->|"parameter search"| S[["selection.json<br/>frozen before testing"]]
    S -.-> D
```

- **No data is copied.** Noise and filtering run per image inside the DataLoader workers. Storing OCTMNIST‑224 as float32 would need about 22 GB per copy.
- **All three arms see identical noisy images.** The noise seed comes from `(model, level, split, index)`, so the images are byte-identical across arms without ever being saved.
- **The test set is never seen during tuning.** `search.py` never receives the test split. It writes a frozen `selection.json` before any test evaluation.

### The nonstationary mask

The operator acts on each row $`x \in \mathbb{R}^N`$ as $`y(t) = \sum_\tau C(t-\tau,\tau)\,x(\tau)`$, i.e. $`y = \operatorname{conv}(C)\,x`$. Arm 3 blends a wide Gaussian $`g_1 = g_{\sigma_1}`$ and a narrow Gaussian $`g_2 = g_{\sigma_2}`$ with a cosine weight that changes along the row:

```math
C(u,\tau) = g_2(u) + w(\tau+u)\,\big(g_1(u) - g_2(u)\big),
\qquad
w(i) = a + b\cos\!\left(\frac{2\pi k i}{N} + \varphi\right)
```

Row $`i`$ of $`\operatorname{conv}(C)`$ is therefore the convex blend $`w(i)\,g_1 + (1-w(i))\,g_2`$. The construction has four properties, all machine-verified:

| Property | Why it matters | Verified |
|---|---|---|
| **Unit gain at every position**, $`\operatorname{conv}(C)\mathbf{1} = \mathbf{1}`$ | The filter never brightens or darkens part of a row, which would confound the classification comparison | 2.2 × 10⁻¹⁶ |
| **$`F`$ has exactly three nonzero rows: $`0, k, N-k`$** | Output frequency $`i`$ couples only to input frequencies $`i`$ and $`i \pm k`$ | exact |
| **$`b = 0`$ recovers $`C_{\text{stat}}`$** | The stationary baseline is *nested* inside the model, not an unrelated competitor | exact |
| **Rank 3:** $`C = \mathbf{c}_0\mathbf{d}_0^* + \mathbf{c}_+\mathbf{d}_+^* + \mathbf{c}_-\mathbf{d}_-^*`$ | Lemma 3's FFT formula applies term by term, so the decomposition is exact rather than approximate | 1.1 × 10⁻¹⁶ |

<details>
<summary><b>Why not a single rank-one mask <code>C = c d*</code>?</b></summary>

<br>

$`\operatorname{conv}(\mathbf{c}\mathbf{d}^*)\,x = \mathbf{c} \circledast (\bar{\mathbf{d}} \odot x)`$ applies a position-dependent *gain* followed by a *fixed* convolution. Every column of $`C`$ has the same shape, so the filter width cannot vary. Unit gain would also force $`\mathbf{d}`$ to be constant, which makes the filter stationary. **A rank-one, unit-gain, nonstationary filter does not exist.** The rank-one form is kept in `masks.rank_one_mask_matrix` as an ablation.

An alternative width-modulated family, $`\sigma(i) = \sigma_{\text{mid}} + \sigma_{\text{amp}}\cos(2\pi k i/N)`$, is available via `--mask-family sigma`. It also has exact unit gain, but it activates every harmonic row $`mk`$ of $`F`$, with about 10% of the energy outside $`\{0, k, N-k\}`$. The illustrative figures in this README use this family.

</details>

### Three equivalent ways to apply the filter

| `--method` | Computation | Source |
|---|---|---|
| `dense` *(default)* | one $`N \times N`$ matrix product per image | eq. (2.1) |
| `lowrank` | $`R`$ rank-one FFT pairs | Lemma 3 |
| `freq` | only the active rows of $`F`$ | Lemma 6 |

<p align="center">
<img src="assets/fig_components.png" width="90%" alt="Frequency-selective components and their reconstruction">
<br><sub>Lemma 6 in practice: the individual frequency-selective contributions (left) add back up to <code>conv(C)x</code> to machine precision (right).</sub>
</p>

---

## 📊 Results

**OCTMNIST · ResNet‑18 · 100 epochs · mean macro‑F1 over 3 seeds.** The best arm in each row is in **bold**. The last column lists pairwise differences that remain significant after Holm correction (paired McNemar, seed 0): `*` p<.05 · `**` p<.01 · `***` p<.001.

### Native resolution (28 × 28)

| Condition | None | Stationary | Nonstationary | Significant pairs |
|---|:---:|:---:|:---:|---|
| **Raw (no noise)** | 0.7214 | **0.7308** | 0.7065 | none > nonstat\* · stat > nonstat\* |
| Gaussian @ 0.05 | 0.6413 | **0.6666** | 0.6078 | stat > none\*\*\* · stat > nonstat\*\*\* |
| Gaussian @ 0.10 | **0.5979** | 0.5974 | 0.5853 | stat > none\* |
| Gaussian @ 0.20 | **0.5226** | 0.5160 | 0.5192 | n.s. |
| Contaminated @ 0.05 | **0.6687** | 0.6625 | 0.6510 | stat > none\*\* |
| Contaminated @ 0.10 | **0.6029** | 0.5993 | 0.5960 | nonstat > stat\* |
| Contaminated @ 0.20 | 0.5559 | **0.5599** | 0.5589 | n.s. |
| Speckle @ 0.05 | 0.7148 | **0.7156** | 0.6937 | none > nonstat\*\* · stat > nonstat\* |
| Speckle @ 0.10 | **0.6758** | 0.6707 | 0.6591 | n.s. |
| Speckle @ 0.20 | 0.6326 | 0.6318 | **0.6444** | n.s. |

### Resolution follow-up (224 × 224)

| Condition | None | Stationary | Nonstationary | Significant pairs |
|---|:---:|:---:|:---:|---|
| Gaussian @ 0.10 | 0.8700 | **0.8834** | 0.8667 | none > nonstat\* |
| **Contaminated @ 0.10** | 0.8755 | 0.8365 | **0.8856** 🏆 | nonstat > none\* · nonstat > stat\*\*\* · none > stat\*\*\* |
| Contaminated @ 0.20 | 0.8618 | 0.8648 | **0.8719** | n.s. |

> [!NOTE]
> Direction comes from the paired McNemar counts, not from the mean F1. The two can disagree. For example, at Gaussian@0.10 (28 px) the stationary filter wins the paired test even though its mean F1 is lower by 0.0005.

<details>
<summary><b>Raw data (§5.4): accuracy, macro-F1 and AUC</b></summary>

<br>

| Arm | Accuracy | Macro-F1 | AUC |
|---|:---:|:---:|:---:|
| None | 0.7520 ± 0.0010 | 0.7214 ± 0.0019 | 0.9510 |
| Stationary | **0.7570 ± 0.0000** | **0.7308 ± 0.0025** | 0.9507 |
| Nonstationary | 0.7373 ± 0.0093 | 0.7065 ± 0.0117 | 0.9426 |

</details>

<details>
<summary><b>Image quality under noise: PSNR (dB) / SSIM on the 1,000 test images</b></summary>

<br>

| Res | Condition | None | Stationary | Nonstationary |
|---|---|:---:|:---:|:---:|
| 28 | Gaussian @ 0.05 | 26.44 / 0.746 | 28.28 / 0.803 | **30.41 / 0.873** |
| 28 | Gaussian @ 0.10 | 21.01 / 0.545 | 22.86 / 0.620 | **25.24 / 0.712** |
| 28 | Gaussian @ 0.20 | 15.70 / 0.314 | **20.45 / 0.526** | 20.20 / 0.510 |
| 28 | Contaminated @ 0.05 | 26.99 / 0.777 | 28.82 / 0.829 | **31.12 / 0.905** |
| 28 | Contaminated @ 0.10 | 21.60 / 0.592 | 23.46 / 0.663 | **25.90 / 0.766** |
| 28 | Contaminated @ 0.20 | 16.71 / 0.386 | **21.68 / 0.595** | 21.34 / 0.574 |
| 28 | Speckle @ 0.05 | 37.71 / 0.991 | **38.59 / 0.993** | 36.42 / 0.989 |
| 28 | Speckle @ 0.10 | 31.81 / 0.966 | 33.31 / 0.976 | **33.89 / 0.981** |
| 28 | Speckle @ 0.20 | 25.96 / 0.884 | 27.61 / 0.920 | **29.12 / 0.953** |
| 224 | Gaussian @ 0.10 | 21.12 / 0.348 | **26.86 / 0.589** | 26.16 / 0.567 |
| 224 | Contaminated @ 0.10 | 21.70 / 0.413 | 23.53 / 0.489 | **25.66 / 0.578** |
| 224 | Contaminated @ 0.20 | 16.78 / 0.207 | 22.78 / 0.407 | **22.90 / 0.413** |

</details>

### Qualitative examples

<table>
<tr>
<td width="42%" valign="top">
<img src="assets/fig_denoising.png" alt="Clean, noisy, stationary and nonstationary OCT rows at 28px">
<p align="center"><sub>28 px, contaminated noise @ 0.10, using the frozen validation-selected parameters</sub></p>
</td>
<td width="58%" valign="top">
<img src="assets/oct_224_speckle_inspection.jpg" alt="Pre-flight inspection at 224px with speckle noise">
<p align="center"><sub>224 px pre-flight check (<code>inspect_images.py</code>), speckle @ 0.15. The bottom row shows the stationary − nonstationary difference.</sub></p>
</td>
</tr>
</table>

---

## 📦 Installation

```bash
git clone https://github.com/<your-username>/nonstationary-filtering-fourier-analysis.git
cd nonstationary-filtering-fourier-analysis

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Requirements:** `numpy` · `scipy` · `scikit-learn` · `scikit-image` · `matplotlib` · `torch` · `torchvision` · `medmnist ≥ 3.0`

The dataset downloads automatically on first use to `~/.medmnist` (pass `--root` to change this). Sizes above 28 px come from the **MedMNIST+** release.

---

## 🚀 Quick start

```bash
# 1. Check the maths: 105 checks, no data, no GPU, a few seconds
python run_section5.py verify

# 2. Look at real images and the stationary-vs-nonstationary separation ratio
python inspect_images.py --size 28 --noise gaussian --level 0.10

# 3. Plumbing test: ~5 minutes, 3 epochs, 1 seed (checks the pipeline, not reportable)
python run_section5.py raw --size 28 --epochs 3 --seeds 0
```

> [!TIP]
> In `inspect_images.py`, watch the **separation ratio**, RMS(stationary − nonstationary) / RMS(noisy − clean). If it is below about 5%, the two filters are effectively identical and no classification difference is possible, however long you train.

### Command reference

| Command | What it does |
|---|---|
| `verify` | Runs `verify_theory.py` against the paper's printed matrices |
| `search` | Validation-only grid search → writes a frozen `selection.json` |
| `raw` | §5.4: three arms on clean images |
| `noisy` | §5.5: three arms under one noise condition |
| `sweep` | 3 noise families × 3 levels with a single selection file |
| `figures` | Mask/response, frequency-component and denoising figures |
| `cost` | Timing and accuracy of dense vs low-rank FFT vs frequency-selective application |

| Flag | Default | Options |
|---|---|---|
| `--dataset` | `octmnist` | any MedMNIST 2D flag (`pathmnist`, `organamnist`, …) |
| `--size` | `224` | `28` · `64` · `128` · `224` |
| `--noise` / `--level` | `gaussian` / `0.10` | `gaussian` · `contaminated` · `student_t` · `speckle` · `exponential` |
| `--mask-family` | `blend` | `blend` · `sigma` |
| `--method` | `dense` | `dense` · `lowrank` · `freq` |
| `--seeds` | `0 1 2` | any list of ints |
| `--epochs` / `--batch-size` | `100` / `128` | |
| `--arch` | `resnet18` | `resnet50`, or force a stem with `*_cifar` / `*_imagenet` |
| `--device` | `auto` | `cuda` · `mps` · `cpu` |
| `--num-workers` | `4` | use `0` on macOS if DataLoader workers misbehave |
| `--selection` | `selection.json` | path to a frozen selection |

---

## 🔁 Reproducing the paper

Each noise condition in the paper uses its **own** validation-selected parameters. All selection files are included:

| Condition | Selection file |
|---|---|
| Raw · Gaussian @ 0.10 (28 px) | `selection.json` |
| Other 28 px conditions | `selection_<noise>_<level>.json` |
| Gaussian @ 0.10 (224 px) | `sel_g010_224.json` |
| Contaminated @ 0.10 (224 px) | `selection_contaminated_0.10_224.json` |
| Contaminated @ 0.20 (224 px) | `sel_c020_224.json` |

```bash
# §5.4: raw data
python run_section5.py raw --size 28 --selection selection.json

# §5.5: one condition at a time, each with its own frozen selection
for noise in gaussian contaminated speckle; do
  for level in 0.05 0.10 0.20; do
    sel="selection_${noise}_${level}.json"
    [ "$noise" = gaussian ] && [ "$level" = 0.10 ] && sel=selection.json
    python run_section5.py noisy --size 28 --noise $noise --level $level --selection $sel
  done
done

# 224 px follow-up
python run_section5.py noisy --size 224 --noise gaussian     --level 0.10 --selection sel_g010_224.json
python run_section5.py noisy --size 224 --noise contaminated --level 0.10 --selection selection_contaminated_0.10_224.json
python run_section5.py noisy --size 224 --noise contaminated --level 0.20 --selection sel_c020_224.json

# Figures, LaTeX table and summary PDF
python run_section5.py figures --size 28 --noise contaminated --level 0.10 \
       --selection selection_contaminated_0.10.json
python make_camera_ready_table.py > results/section5_table.tex
python make_summary_pdf.py                                   # -> results/section5_summary.pdf
python compare_results.py results/<a>.pkl results/<b>.pkl    # side-by-side comparison
```

> [!WARNING]
> `sweep` applies **one** selection file to all nine conditions. Use the loop above to reproduce the paper's per-condition selections.
> New runs are saved as `results_<noise>_<level>_<size>px.pkl`. Some older 28 px files in `results/` lack the `_28px` suffix, so update `CONDITIONS` in `make_camera_ready_table.py` if you regenerate them.

**Compute (for reference):** one 28 px run takes about 19 minutes per seed per arm. At 224 px, the unfiltered arm takes about 1.5 hours and the filtered arms about 6 hours, because filtering runs on CPU in the DataLoader workers. The full study is **117 training runs** (13 conditions × 3 arms × 3 seeds).

---

## 📁 Repository structure

```text
.
├── nsfilt/                       # the library
│   ├── core.py                   # conv/comb, Fourier operators, Lemmas 2–6 (Sections 2–4)
│   ├── masks.py                  # stationary, blend, σ-profile and rank-one masks
│   ├── filtering.py              # row-wise FilterOperator: dense / lowrank / freq
│   ├── noise.py                  # 5 noise models: gaussian, contaminated, student_t, speckle, exponential
│   ├── data.py                   # MedMNIST loading, official splits, uint8 + memmap
│   ├── pipeline.py               # per-image noise + filtering inside DataLoader workers
│   ├── classifier.py             # ResNet-18/50 aligned with the official MedMNIST benchmark
│   ├── metrics.py                # accuracy, macro-F1, AUC, McNemar, Holm, PSNR, SSIM
│   ├── search.py                 # validation-only parameter search → frozen Selection
│   └── figures.py                # Stage 6 figures and the cost table
│
├── run_section5.py               # main CLI (verify · search · raw · noisy · sweep · figures · cost)
├── verify_theory.py              # 105 checks against the paper's own printed matrices
├── inspect_images.py             # pre-flight visual check and separation ratio
├── make_camera_ready_table.py    # LaTeX results table generated from results/*.pkl
├── make_summary_pdf.py           # self-contained summary PDF (tables, figures, discussion)
├── compare_results.py            # side-by-side comparison of two result files
│
├── selection*.json, sel_*.json   # frozen, validation-selected parameters per condition
├── results/                      # *.pkl results, figures (PDF), LaTeX, summary PDF
│
├── PROTOCOL.md                   # the full experimental protocol
├── WORK_LOG.md                   # design decisions, errata found in the paper, bugs fixed
└── requirements.txt
```

---

## 🧪 Experimental protocol

The short version is below. See [`PROTOCOL.md`](PROTOCOL.md) for every fixed value.

<details>
<summary><b>Dataset, classifier, noise, search and statistics</b></summary>

<br>

**Dataset:** OCTMNIST (MedMNIST v2 / MedMNIST+), official split **97,477 / 10,832 / 1,000**, 4 classes (CNV, DME, drusen, normal), grayscale. PathMNIST (RGB, 9 classes) is supported; the same 1‑D operator is applied to each channel.

**Classifier:** matches the official MedMNIST benchmark *code*, not only its stated hyperparameters.

| | |
|---|---|
| Architecture | ResNet‑18; CIFAR-style stem below 64 px, torchvision ImageNet stem at 64 px and above |
| Optimiser | Adam, lr 1e‑3, batch 128, 100 epochs |
| LR schedule | × 0.1 at 50% and 75% of the epochs |
| Input | grayscale → 3 channels, `Normalize([.5],[.5])`, no augmentation |
| Model selection | best **validation AUC** |
| Per arm | **retrained from scratch**, identical config; only the images differ |

**Noise models** on [0, 1] images. `level` is the noise standard deviation, so different families are comparable at the same level:

| Name | Family | Definition |
|---|---|---|
| `gaussian` | Gaussian | additive $`\mathcal{N}(0,\sigma^2)`$ |
| `contaminated` | heavy-tailed | $`(1-\varepsilon)\mathcal{N}(0,s^2) + \varepsilon\,\mathcal{N}(0,(5s)^2)`$, $`\varepsilon = 0.1`$ |
| `speckle` | asymmetric | multiplicative gamma, unit mean (the physically realistic noise for OCT) |
| `student_t` | heavy-tailed | additive $`t_3`$, variance-matched |
| `exponential` | asymmetric | additive centred exponential |

**Parameter search (114 configurations):** validation data only. The ranking uses macro‑F1 from a 12‑epoch proxy classifier trained on a stratified 12k subset. The winning configuration is frozen to disk and then retrained under the full protocol.

| Parameter | Grid |
|---|---|
| Stationary $`\sigma`$ | 0.5, 1.0, 1.5, 2.0, 3.0 |
| $`\sigma_1`$ (wide) / $`\sigma_2`$ (narrow) | {2, 3, 4} / {0.5, 0.8, 1.2} |
| $`a`$ · $`b`$ · $`k`$ · $`\varphi`$ | 0.5 · {0.25, 0.5} · {1, 2, 4} · {0, π} |

**Statistics:** 3 seeds (reported as mean ± std), paired McNemar on identical test items (exact binomial when b + c < 40), and Holm correction over the three pairwise comparisons.

</details>

---

## 🧭 Mapping to the protocol

Where each requirement of the Section 5 protocol is implemented:

| Requirement | Where |
|---|---|
| 1. Images from a classification dataset | `nsfilt/data.py`: OCTMNIST, official splits |
| 2. Row-wise filtering, no extra operators | `nsfilt/filtering.py`: last axis only |
| 3. Three approaches | `run_section5.py`: `APPROACHES` |
| 4. Evaluation by classification | `nsfilt/metrics.py` |
| Classifier | `nsfilt/classifier.py`: aligned with the official MedMNIST benchmark |
| 5. Synthetic noise | `nsfilt/noise.py`: five models, `DEFAULT_LEVELS` |
| 6. Parameter exploration on validation, then frozen | `nsfilt/search.py` → `selection.json` |
| Stage 3: rank-one FFT (Lemma 3) | `core.conv_rank_one_apply`, `core.conv_apply_lowrank` |
| Stage 5: metrics | accuracy, macro-F1, AUC, confusion matrix, per-class recall, timing; PSNR/SSIM supplementary |
| Stage 6: frequency illustration | `nsfilt/figures.py` |

Section 5.4 (raw data) and Section 5.5 (synthetic noise) are separate runs, as in the paper. PSNR/SSIM are reported only for 5.5, where a clean reference exists.

---

## ✅ Verifying the theory

`verify_theory.py` checks the implementation against the paper itself in pure NumPy, without data or a GPU:

```console
$ python run_section5.py verify
...
==============================================================================
105 passed, 0 failed
==============================================================================
```

It covers the `conv`/`comb` layouts (§2.1–2.2), the stationary-to-circulant collapse (§2.3), the Fourier identities, **Proposition 1**, **Lemma 1**, the rank-one **Lemmas 2–4** and **Corollary 1**, conjugate symmetry (**Proposition 2**), the frequency decomposition (**Lemmas 5–6**), the printed matrices of **Examples 1–3**, and all properties of the Section 5 mask.

Several errata in the paper's printed matrices and proofs were found this way. They are listed in [`WORK_LOG.md`](WORK_LOG.md#1-errors-found-in-the-paper).

---

## 📝 Notes and limitations

- **Row-wise only.** Section 5 forbids extra preprocessing, so there is no padding, no vertical pass and no 2‑D operator. The cyclic wrap from the last pixel to the first is left in place; for OCT, both row edges are dark background.
- **Small test set.** The OCTMNIST test set has 1,000 images, so a 1‑point accuracy gap is within sampling noise. This is why paired tests and Holm correction are used throughout.
- **Class imbalance.** Recall on class 2 (drusen) stays low across every arm and condition. This is a limitation of the classification stage, not of any filter.
- **Search proxy.** The 12‑epoch proxy ranks configurations cheaply but did not always predict the full-protocol winner. Check a frozen selection with at least a partial full run before relying on it.
- **Out of scope:** fastMRI, LoDoPaB-CT, MRI acceleration, CT back-projection, learned masks and data-consistency layers. None of these are in the codebase.

---

## 📚 Citation

If you use this code, please cite the paper:

```bibtex
@unpublished{zizler_islam_kalina_nonstationary,
  title  = {Fourier analysis of nonstationary filtering via cyclic convolution and combination matrices},
  author = {Zizler, P. and Islam, Z. MD K. and Kalina, J.},
  note   = {Manuscript}
}
```

and the dataset:

```bibtex
@article{yang2023medmnist,
  title   = {MedMNIST v2 -- A large-scale lightweight benchmark for 2D and 3D biomedical image classification},
  author  = {Yang, Jiancheng and Shi, Rui and Wei, Donglai and Liu, Zequan and Zhao, Lin and Ke, Bilian and Pfister, Hanspeter and Ni, Bingbing},
  journal = {Scientific Data},
  volume  = {10},
  number  = {1},
  pages   = {41},
  year    = {2023}
}
```

The 64/128/224 px images come from the **MedMNIST+** release (Zenodo, DOI [10.5281/zenodo.10519652](https://doi.org/10.5281/zenodo.10519652)), which should be cited separately.

<div align="center">
<br>
<sub>Built with NumPy · PyTorch · MedMNIST</sub>
</div>
