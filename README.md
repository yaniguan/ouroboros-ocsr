<p>
  <a href="https://antigravity.google/"><img src="assets/google-antigravity-logo.svg" alt="Google Antigravity" height="40" align="left"></a>
  <sub>This project uses API credits from the Google Antigravity for Science program. Thank you, Google Antigravity!</sub>
</p>
<br clear="left">

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ouroboros-ocsr_mark_dark.svg">
  <img src="assets/ouroboros-ocsr_mark_light.svg" alt="Ouroboros logo" width="84">
</picture>

# Ouroboros

**Read a molecule drawing, get the SMILES back, at any rotation — verified in 3D.**

<p>
  <strong>Project Website:</strong> <a href="https://yaniguan.github.io/ouroboros-ocsr/">https://yaniguan.github.io/ouroboros-ocsr/</a><br>
  <strong>Browser 3D Lab (No Install):</strong> <a href="https://yaniguan.github.io/ouroboros-ocsr/lab/">https://yaniguan.github.io/ouroboros-ocsr/lab/</a>
</p>

[![Project Website](https://img.shields.io/badge/website-yaniguan.github.io%2Fouroboros--ocsr-b5d88e?labelColor=101820)](https://yaniguan.github.io/ouroboros-ocsr/)
[![Browser 3D Lab](https://img.shields.io/badge/Browser_3D_Lab-live_demo-79c2bd?labelColor=101820)](https://yaniguan.github.io/ouroboros-ocsr/lab/)
[![Paper P1](https://img.shields.io/badge/Paper_P1-ChemVeritas--600-b9a1de?labelColor=101820)](https://github.com/yaniguan/ouroboros-ocsr/tree/p1-phys-spec-ocsr-bench)
[![Paper P2](https://img.shields.io/badge/Paper_P2-Bioisostere_MLIP-91b6df?labelColor=101820)](https://github.com/yaniguan/ouroboros-ocsr/tree/p2-mlip-blindspot-distill)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%E2%80%933.12-blue.svg)](pyproject.toml)
[![tests](https://github.com/yaniguan/ouroboros-ocsr/actions/workflows/tests.yml/badge.svg)](https://github.com/yaniguan/ouroboros-ocsr/actions/workflows/tests.yml)

</div>

## What it does

Ouroboros turns an image of a molecule into a SMILES string with stereochemistry. On synthetic rotated drawings, its C8 steerable CNN (arm C) matches rotation augmentation without rotating training images ([65.8% vs 65.7%](docs/v0-results.md) across 24 angles). On real figures from papers and patents, the fine-tuned A + C ensemble scores [**46.7%** strict / **49.7%** tautomer-insensitive `InChIKey`](benchmarks/frozen-test-v2/AC-ensemble-beam5-ttapad-report.md) (`85.0%` strict / `92.0%` `InChIKey` on UOB) on the untouched 300-image `frozen-test-v2` holdout with validation-locked decoding, and [**54.0%**](benchmarks/finetune-v2-oct30/AC-ensemble-beam5-ttapad-report.md) on the 298-image `subset100` dev-test set (where plain CNN arm A is the stronger single model: [51.0%](benchmarks/finetune-v2-oct30/A-selected-report.md) vs [37.6%](benchmarks/finetune-v2-oct30/C-selected-report.md) for C).

## Quickstart (zero Fortran, pure-PyTorch wheels)

Inference and demos run on standard Python 3.11–3.12 wheels (`torch`, `rdkit`, `pillow`, `pyyaml`, `ase`) — **no `gfortran`, C compiler, `escnn`, or GPU required.** (`escnn` is only needed when training steerable basis weights from scratch; see [`requirements-escnn.txt`](requirements-escnn.txt).)

```bash
git clone https://github.com/yaniguan/ouroboros-ocsr.git && cd ouroboros-ocsr
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-inference.txt
pip install --no-deps -e .
python -m ouroboros.weights fetch --arm C --pure-torch   # downloads SHA256-verified checkpoints/ouroboros-C-pure.pt
```

```python
from ouroboros.demo.rotation import RotationLab

lab = RotationLab.from_checkpoint("checkpoints/ouroboros-C-pure.pt")  # pure-PyTorch C8 encoder
for angle in (0, 90, 180):
    r = lab.evaluate("CC(=O)Oc1ccccc1C(=O)O", angle=angle)            # draw aspirin, rotate it
    print(angle, r["rotated_prediction"]["smiles"], "feature error:", r["feature_error"])
```

```text
0 CC(=O)Oc1ccccc1C(=O)O feature error: 0.0
90 CC(=O)Oc1ccccc1C(=O)O feature error: 5.3e-07
180 CC(=O)Oc1ccccc1C(=O)O feature error: 6.6e-07
```

### Weights & licensing at a glance

| Weight set | Training data | License | Benchmark role | Availability |
|---|---|---|---|---|
| **`v0.1.0-alpha` (`ouroboros-{A,B,C,C-pure}.pt`)** | 200k synthetic ZINC250k + MOSES RDKit renderings | **MIT** | `65.8%` 24-angle synthetic sweep; `16.8%–18.8%` zero-shot on real `subset100` | `python -m ouroboros.weights fetch` ([Release `v0.1.0-alpha`](https://github.com/yaniguan/ouroboros-ocsr/releases/tag/v0.1.0-alpha)) |
| **`v0.2.0-mit` (`ouroboros-pm-{A,B,C-pure,Cplus-pure,D-pure}.pt`)** | `36,342` mirror-paired `ZINC250k` synthetic renderings (`~18.0M` matched encoders) | **MIT** | `47.0%` (`C+`) / `44.8%` (`C`) / `43.0%` (`D`) vs `31.4%` (`B`) / `13.0%` (`A`) 24-angle sweep | `python -m ouroboros.weights fetch --preset param-matched` ([Release `v0.2.0-mit`](https://github.com/yaniguan/ouroboros-ocsr/releases/tag/v0.2.0-mit)) |
| **`v0.2.0` (`handdrawn`, `real-v2`, `stereo-v3`, `edge`)** | `VERDICT-PMC` (`CC-BY-NC-4.0`) + disjoint `DECIMER Hand-drawn` (`CC-BY-4.0`) + synthetic | **CC-BY-NC-4.0** (non-commercial, separate from MIT) | `46.7%` `frozen-test-v2` (`real-v2`); `20.5%` hand-drawn & `45.6%` `PMC val` (`handdrawn`); `75.5%` rotated `UOB` @ `3.4 ms` (`edge`) | `python -m ouroboros.weights fetch --preset {handdrawn,real-v2,stereo-v3,edge}` ([Release `v0.2.0`](https://github.com/yaniguan/ouroboros-ocsr/releases/tag/v0.2.0)) |

Want a UI?
- **No install (GitHub Pages):** open [https://yaniguan.github.io/ouroboros-ocsr/lab/](https://yaniguan.github.io/ouroboros-ocsr/lab/) directly in any browser to explore 500 built-in bio & electrolyte 3D molecules, fetch live 3D conformers from PubChem or ChEMBL, and run 10 physics & symmetry checks.
- **Full local Python server:** `python -m ouroboros.ui --port 8787` opens the local web app with live PyTorch OCSR decoding and MACE-OFF23 relaxation ([guide](docs/physics-workbench.md)).
- `python -m ouroboros.demo --checkpoint checkpoints/ouroboros-C.pt` opens the small 2D rotation demo ([guide](docs/rotation-demo.md)).

## Key features

- **Rotation-aware encoder.** C8 steerable CNN (arm C) next to a CNN baseline without (A) and with (B) rotation augmentation, same decoder and budget.
- **Stereo-aware SMILES.** Exact match is scored with full stereochemistry after RDKit standardization.
- **Strong decoding.** Beam search, RDKit-validity reranking, multi-model ensembles and test-time augmentation in [`scripts/predict_real.py`](scripts/predict_real.py).
- **One scoring harness.** Exact match, stereo-free match, InChIKey, Tanimoto and bootstrap CIs in [`scripts/eval_predictions.py`](scripts/eval_predictions.py).
- **Leakage check.** [`scripts/check_leakage.py`](scripts/check_leakage.py) fails if any test molecule's InChIKey appears in a training set.
- **Verified weights.** Release checkpoints are fetched with SHA256 checks.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-chart-dark.svg">
  <img src="assets/results-chart-light.svg" alt="Measured Ouroboros accuracy across 24 rotation angles and 298 real document figures" width="100%">
</picture>

**Held-out release test (`frozen-test-v2`, scored once):** 300 figures (ACS 100, UOB 100, USPTO 100; 57 `has_stereo`, 243 `no_stereo`). It has zero molecule or connectivity overlap with `subset100`, `VERDICT-PMC` (`train`/`val`), and `ZINC250k`; in the `MOSES` source pool (`1,936,962` rows), 2 `UOB` molecules match on stereo-free canonical SMILES (`maybridge-0449-1045053637`, split hash `0.933208`; `maybridge-0287-896214162`, split hash `0.725757`) and 1 additional `UOB` molecule matches as a mobile-H tautomer by `InChIKey` (`maybridge-0132-696194183`, split hash `0.757998`), all hashing to the synthetic `train` split (`> 0.04` `test+val` cut) while committed files do not record whether they fell inside the 200k prefix used to train `v0` ([`benchmarks/frozen-test-v2/leakage.json`](benchmarks/frozen-test-v2/leakage.json)). Decoding (`AC-ensemble-beam5-ttapad`) was locked strictly on `PMC val` (`44.6%` across 963 validation images, [`benchmarks/frozen-test-v2/val_selection.json`](benchmarks/frozen-test-v2/val_selection.json)) before scoring `frozen-test-v2` once.

| Model / metric on `frozen-test-v2` (locked on `PMC val`) | All (`n=300`) | ACS | UOB | USPTO | `has_stereo` (`n=57`) | `no_stereo` (`n=243`) | Source |
|---|---|---|---|---|---|---|---|
| **A + C ensemble, beam 5 + `pad` TTA (strict Ouroboros exact)** | **46.7%** (CI 40.7–51.7) | **30.0%** | **85.0%** | **25.0%** | **1.8%** | **57.2%** | [`benchmarks/frozen-test-v2/AC-ensemble-beam5-ttapad-report.md`](benchmarks/frozen-test-v2/AC-ensemble-beam5-ttapad-report.md) |
| **Same predictions, tautomer-insensitive `InChIKey` (stereo kept)** | **49.7%** (CI 44.0–55.3) | **30.0%** | **92.0%** | **27.0%** | **1.8%** | **60.9%** | [`benchmarks/frozen-test-v2/AC-ensemble-beam5-ttapad-report.md`](benchmarks/frozen-test-v2/AC-ensemble-beam5-ttapad-report.md) |
| **Same predictions under MolScribe parity (`arXiv:2205.14311`)** | **48.0%** (CI 42.0–53.3) | **33.0%** | **86.0%** | **25.0%** | **8.8%** | **57.2%** | [`benchmarks/frozen-test-v2/molscribe_parity_report.json`](benchmarks/frozen-test-v2/molscribe_parity_report.json) |

Nine predictions match on standard `InChIKey` (stereo layers preserved) while differing in mobile-H tautomer SMILES under strict canonicalization: 7 on `UOB` (`maybridge-0503-638912597`, `maybridge-0022-602054893`, `maybridge-0340-211040256`, `maybridge-0132-696194183`, `maybridge-0364-1039394463`, `maybridge-0072-893374828`, `maybridge-0158-975276220`; `85.0% -> 92.0%`) and 2 on `USPTO` (`US07317032-20080108-C00214`, `US07317032-20080108-C00211`; `25.0% -> 27.0%`), raising `ALL` from `46.7%` to `49.7%`.

**Rotated real scanned figures (`UOB` dev-test, `n=100`, 8 angles `0°–315°`):** direct check of where the `C8` prior wins against both single-view decoding and 4-rotation test-time augmentation (`rot4`: exact `torch.rot90` views `k=0..3` ranked by maximum single-view length-normalized log-probability; [`benchmarks/rotated-real-uob/`](benchmarks/rotated-real-uob/)).

| Arm (`v0.1.0-alpha`, `int8` greedy, 8 CPU threads) | `0°` upright | `90° / 180° / 270°` mean | Off-grid (`45°..315°`) mean | 8-angle mean | Decode ms / img |
|---|---:|---:|---:|---:|---:|
| **`C_pure` (pure-PyTorch `C8`, 0 rotated train imgs, 1 view)** | `39.0%` | `39.0%` (`39%` at `90°`, `180°`, `270°`) | **`36.0%`** (vs `A_rot4`) | **`37.5%`** (1-view) | `142 ms` (`2.5x`) |
| **`B_rot4` (`B` + `rot4` TTA, 4 views)** | `43.0%` | **`43.0%`** | **`43.0%`** | **`43.0%`** | `539 ms` (`9.4x`) |
| **`B` (CNN + 360° rot aug, `2.5x` enc params, 1 view)** | `39.0%` | `33.3%` | `39.2%` | `37.0%` | `78 ms` (`1.4x`) |
| **`A_rot4` (`A` + `rot4` TTA, 4 views, max-logprob)** | `40.0%` | `40.0%` (`40%` at `90°`, `180°`, `270°`) | `2.0%` | `21.0%` | `270 ms` (`4.7x`) |
| **`A` (plain CNN, 0 rotated train imgs, single view)** | `41.0%` | `10.0%` (`1%` at `90°` & `270°`) | `2.5%` | `10.1%` | `57 ms` (`1.0x`) |

Single-view decoding of `A` drops sharply on rotated scans (`1%` at `90°/270°`), whereas decoding all four `90°` views (`A_rot4`) recovers on-grid `90°/180°/270°` accuracy (`40.0%`, matching `C_pure`'s `39.0%`) at `~4.7x` decode latency (`~1.9x` slower than single-pass `C_pure`). `C8`'s structural advantage over `A_rot4` is at **off-grid angles** (`36.0%` vs `2.0%` across `45°/135°/225°/315°`, where every `rot90` view of `A` stays tilted by `45°`) without rotating training images. After real-figure fine-tuning and teacher distillation ([`benchmarks/edge-distill/`](benchmarks/edge-distill/)), single-pass pure-PyTorch `edge-student-C-pure` (`fp32` or `80.5 MB` `fp16`, zero `escnn`) holds **`75.5%`** across all 8 angles on real `UOB` (`3.4 ms/img` on `L40S`), beating 1-view `edge-student-A` (`17.1%`) by **`+58.4 pp`** and 4-view `edge-student-A + rot4` (`39.0%`, `1.0%` off-grid, `17.5 ms/img`) by **`+36.5 pp`** at `5.1x` lower latency.

**Parameter-matched 3-seed encoder benchmark (`Arms A, B, C, C+, D`, `~18.0M` encoder params each, `15` runs; [`benchmarks/param-matched-ablation/`](benchmarks/param-matched-ablation/)):** matching encoder capacity within `2.1%` (`17.81M`–`18.19M` params across seeds `0, 1, 2` on `36,342` mirror-paired `ZINC250k` drawings) eliminates `v0.1.0-alpha`'s `2.5x` parameter gap: `C8` steerable `Arm C` (**`45.9% ± 1.4%`** at `0°`, **`43.9% ± 0.9%`** 24-angle mean, **`40.6% ± 1.3%`** zero-shot real `UOB` 8-angle mean) beats plain CNN `Arm A` (`37.5% ± 1.6%` at `0°`, `12.6% ± 0.3%` 24-angle) even on upright depictions (`+8.4 pp`) and outperforms `360°`-augmented `Arm B` (`29.9% ± 0.8%` at `0°`, `30.4% ± 0.9%` 24-angle) by **`+13.5 pp`**; adding continuous `360°` augmentation on top of `C8` (`Arm C+`) closes the inter-spoke gap to **`46.2% ± 0.8%`** with zero upright capacity tax, while lifted `C8` group self-attention (`Arm D`) reaches **`42.3% ± 0.8%`**.

**Selective confidence gate & CPU latency scaling (`frozen-test-v2` & `operating_modes.json`):**
- **Selective precision vs. subset coverage ([`benchmarks/selective-gate/`](benchmarks/selective-gate/)):** locking `min_margin=0.05, max_disagreement=0.0` on `PMC val` yields **`97.8%` exact precision (`88/90`)** at **`30.0%` overall coverage** — concentrated on clean achiral `UOB` (`70.0%` coverage) vs **`10.0%` coverage** on `ACS` and `USPTO` (`90%` routed to human review).
- **CPU latency by decoding mode ([`benchmarks/cpu-api/`](benchmarks/cpu-api/)):** single-arm `A` `int8` greedy runs in `229 ms` p50 on Xeon (`429 ms` local CPU, `1.0x`), pure-PyTorch `C_pure` `int8` greedy in `489 ms` (`1.14x`), `A+C` beam 5 in `1,688 ms` (`3.9x`), and the 4-pass `A+C` beam 5 + `pad` TTA selective gate in `4,074 ms` (`9.5x`).

**Dev-test set (`subset100`):** 298 figures (ACS 100, UOB 100, USPTO 98; 49 `has_stereo`, 249 `no_stereo`). Exact match with stereochemistry, alongside public **MolScribe** (`swin_base_char_aux_1m.pth`, MIT) run on the **exact same 298 images** ([`benchmarks/external-molscribe/`](benchmarks/external-molscribe/)).

| Model | All (`n=298`) | ACS (`n=100`) | UOB (`n=100`) | USPTO (`n=98`) | Source |
|---|---|---|---|---|---|
| *External reference:* **MolScribe** (`swin_base_char_aux_1m`, MolScribe parity / strict Ouroboros) | `85.2%` / `80.9%` (CI `81.2–88.9` / `76.2–85.2`) | `73%` / `60%` | `88%` / `88%` | `94.9%` / `94.9%` | [`benchmarks/external-molscribe/README.md`](benchmarks/external-molscribe/README.md) |
| **Ouroboros A + C ensemble, beam 5 + TTA (`dev-test`)** | **54.0%** (CI 48.3–59.7) | **40%** | **84%** | **37.8%** | [`benchmarks/finetune-v2-oct30/AC-ensemble-beam5-ttapad-report.md`](benchmarks/finetune-v2-oct30/AC-ensemble-beam5-ttapad-report.md) |
| Ouroboros A + C ensemble, beam 5, no TTA | 52.3% (CI 46.6–58.1) | 37% | 85% | 34.7% | [`benchmarks/finetune-v2-oct30/AC-ensemble-beam5-report.md`](benchmarks/finetune-v2-oct30/AC-ensemble-beam5-report.md) |
| Ouroboros A alone, greedy | 51.0% | 38% | 84% | 30.6% | [`benchmarks/finetune-v2-oct30/A-selected-report.md`](benchmarks/finetune-v2-oct30/A-selected-report.md) |
| Ouroboros C alone, greedy | 37.6% | 20% | 74% | 18.4% | [`benchmarks/finetune-v2-oct30/C-selected-report.md`](benchmarks/finetune-v2-oct30/C-selected-report.md) |
| Ouroboros `v0.1.0-alpha` A (synthetic-only, greedy) | 18.1% (CI 13.8–22.8) | 0% | 41% | 13.3% | [`benchmarks/real-subset100-rgroups/A_report.md`](benchmarks/real-subset100-rgroups/A_report.md) |

Made by [`colab/finetune_v2.ipynb`](colab/finetune_v2.ipynb) (real-data fine-tune v2 of arms A and C) with `scripts/predict_real.py` and `scripts/eval_predictions.py` (`scripts/run_external_baseline.py --model molscribe` for the external baseline; note MolScribe trained on 1M+ USPTO patent figures, an in-domain advantage on `USPTO`, whereas on clean `UOB` scans Ouroboros `finetune-v2` is within 4 points: `84%` vs `88%`). Because the 298-image `subset100` set was watched across multiple rounds of model and decoding work, it is kept as a **dev-test** set (`54.0%`), whereas `frozen-test-v2` (`46.7%`) is scored **once per release** after all choices are fixed on validation ([`DATA.md`](DATA.md)).

The default `python -m ouroboros.weights fetch` command downloads the MIT-licensed synthetic `v0.1.0-alpha` checkpoint; pass `--preset {handdrawn,real-v2,stereo-v3,edge}` to fetch the `CC-BY-NC-4.0` real-document, hand-drawn, stereo-feedback, or distilled edge checkpoints from [`v0.2.0`](https://github.com/yaniguan/ouroboros-ocsr/releases/tag/v0.2.0), or `--preset param-matched` for the MIT parameter-matched `v0.2.0-mit` suite. Synthetic rotation results for `v0.1.0-alpha`: [`docs/v0-results.md`](docs/v0-results.md) and [`benchmarks/v0.1.0-alpha/`](benchmarks/v0.1.0-alpha/).

Published systems also report numbers on the full upstream benchmark sets (USPTO 5,719, UOB 5,740, ACS 331); our evaluation subsets are 100-per-source seeded samples (95% CIs of about ±9 points per source). [`ouroboros/eval/molscribe_parity.py`](ouroboros/eval/molscribe_parity.py) (`scripts/eval_predictions.py --protocol both`) reports both strict Ouroboros and MolScribe-compatible exact match side by side and has been checked sample-by-sample against MolScribe's upstream `SmilesEvaluator` (`300/300 = 100.0%` agreement on `frozen-test-v2`, `290/298 = 97.3%` on `subset100`; see [`benchmarks/external-molscribe/parity_audit.json`](benchmarks/external-molscribe/parity_audit.json)).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/overview-dark.svg">
  <img src="assets/overview-light.svg" alt="Ouroboros pipeline from rotated 2D depiction through C8 steerable encoder and Transformer decoder to 3D MACE forces and spectra" width="100%">
</picture>

| Arm | Image encoder | Random rotation in training |
|---|---|---|
| A | ResNet-style CNN + absolute positions + Transformer mixer | No |
| B | Same as A | Yes, uniform 0–360° |
| C | C8 steerable CNN + invariant token-set mixer | No |

## Research extensions (frozen paper branches)

- **Paper P1 — [`p1-phys-spec-ocsr-bench`](https://github.com/yaniguan/ouroboros-ocsr/tree/p1-phys-spec-ocsr-bench) (tag `p1-v1.0`):** *Thermodynamically and Spectroscopically Informed OCSR and the `ChemVeritas-600` Multimodal Science Benchmark.* Pairs visual beams with 3D MACE-OFF23 Boltzmann strain (`+45.0 kcal/mol` median penalty on silent stereo flips, `ROC-AUC = 0.853`), exact-mass HRMS, and unassigned ¹³C/¹H NMR matching (`19.7% → 77.0%` T2 stereoisomer accuracy; `73.3%` recovery on 30 published literature ¹³C NMR spectra).
- **Paper P2 — [`p2-mlip-blindspot-distill`](https://github.com/yaniguan/ouroboros-ocsr/tree/p2-mlip-blindspot-distill):** *Foundation Force-Field Blind-Spot Discovery and Replay-Protected Active Distillation on Modern 3D Bioisosteres.* Audits PES barrier softening across 112 paired sp³ cages (`BCP`, `BCH`, `2-oxa-BCH`, `BCHep`, `cubane`, `azaspiro/oxetane`, `-SF₅`) with conservative `K`-head shallow ensembles and anchor replay.
- **Interactive overview:** [https://yaniguan.github.io/ouroboros-ocsr/](https://yaniguan.github.io/ouroboros-ocsr/) (`site/`).

## Repo layout

```
# Core OCSR & 3D physical verification
ouroboros/          core package: data/, encoder/ (incl. stereo_head), decode/ (incl. rerank_3d),
                    eval/ (Ouroboros + MolScribe parity), geometry/, train/, demo/, ui/, infer.py
scripts/            predict, evaluate, build data, profile, benchmark rotation & latency, export weights
configs/            training & parameter-matched configs (pilot-*, param-matched-{A,B,C,Cplus}.yaml)
colab/              GPU notebooks (fine-tune v2, real-data fine-tunes)
benchmarks/         measured receipts, one folder per experiment
site/               project website & Browser 3D Lab (https://yaniguan.github.io/ouroboros-ocsr/)

# Optional lab-automation peripherals (separate from core OCSR)
lab/                optional agent context JSONL, quantization helpers, GRPO reward hook, edge_plan
ouroboros/labvision standalone classical 96-well plate camera finder (Otsu/homography + Fourier phase)
```

## Limitations / status

- **Release tiers (`MIT` vs `CC-BY-NC-4.0`).** Pure-synthetic weights (`v0.1.0-alpha` and `v0.2.0-mit`) are distributed under **MIT**, while real-document, hand-drawn, stereo-feedback, and distilled edge weights (`v0.2.0`, `python -m ouroboros.weights fetch --preset {handdrawn,real-v2,stereo-v3,edge}`) are published in a separate **CC-BY-NC-4.0** release because they train on `VERDICT-PMC`.
- **Weak spots on real figures:** stereochemistry (fine-tune v2 scores [1.8%](benchmarks/frozen-test-v2/AC-ensemble-beam5-ttapad-report.md) on the 57 `has_stereo` figures in `frozen-test-v2` vs `57.2%` on `no_stereo`, and on the 49 `has_stereo` figures in `subset100` scores [18.4%](benchmarks/finetune-v2-oct30/AC-ensemble-beam5-ttapad-report.md) with `pad` TTA, [20.4%](benchmarks/finetune-v2-oct30/AC-ensemble-beam5-report.md) without TTA, [16.3%](benchmarks/finetune-v2-oct30/A-selected-report.md) for arm A greedy, and [8.2%](benchmarks/finetune-v2-oct30/C-selected-report.md) for arm C greedy, vs [2.0%](benchmarks/real-subset100-rgroups/A_report.json) for released arm A), long patent molecules, and R-groups / abbreviations (ACS). On synthetic mirror-image pairs of 200 chiral test molecules ([`benchmarks/stereo-mirror/`](benchmarks/stereo-mirror/), `scripts/eval_mirror_pairs.py`), released `v0.1.0-alpha` arms `A`, `B`, and `C_pure` output true mirror-image enantiomers on only `7.6%`, `5.8%`, and `9.7%` of right-connectivity pairs (collapsing to the identical SMILES on `76.5%–83.2%`). Fine-tuning with `--mirror-pairs`, `SpatialStereoHead(feedback=True)`, and `max_len=384` lifts held-out 2D `(R)/(S)` spatial peak hit rate from `38.7%–43.1%` to **`68.9%–70.0%`** and, paired with `C4`-invariant CIP alignment (`--align-stereo`), doubles `C_pure` mirror consistency to **`19.3%`** (`26/135`) at both `0°` and `90°` (`12.7%` on `A` at `0°`), though still below the `38.1%` stereoisomer chance baseline because 1D SMILES `@`/`@@` tokens depend on canonical graph-traversal parity.
- In `v0.1.0-alpha` and `finetune-v2` (where arm C uses a `2.5x` smaller `7.0M` encoder), arm A beats arm C on upright real figures (`51.0%` vs `37.6%` greedy); when matched at `~18.0M` encoder parameters ([`benchmarks/param-matched-ablation/`](benchmarks/param-matched-ablation/)), `C` beats `A` at `0°` too (`45.9%` vs `37.5%`).
- C8 is a discrete rotation prior; rasterization means predictions need not match at every angle unless combined with continuous rotation augmentation (`Arm C+`, `46.2%` across 24 angles).
- **Hand-drawn structures ([`benchmarks/handdrawn-decimer/`](benchmarks/handdrawn-decimer/), `10.5281/zenodo.6456306`):** on a 200-image molecule-disjoint test sample, released `v0.1.0-alpha` scores `0.0%`, publication-only `finetune-v2` scores `4.5%` (CI `2.0–7.5%`, A + C beam 5 + `pad` TTA), synthetic elastic-warp augmentation alone scores `5.0%` (`7.0%` stereo-free), and co-training on `4,458` connectivity-disjoint CC-BY-4.0 `DECIMER_HDM` depictions + `VERDICT-PMC` lifts `A + C` exact match to **`20.5%`** (CI `15.0–26.5%`, **`24.0%` stereo-free**, greedy `A=17.0%`, `C-pure=8.5%`) while simultaneously raising `PMC val` from `44.6%` to `45.6%`. Optional 3D/MACE tools are outside the release scope ([DATA.md](DATA.md)).

Weights and provenance: [MODEL_CARD.md](MODEL_CARD.md). Training protocol: [docs/v0-release.md](docs/v0-release.md). History: [CHANGELOG.md](CHANGELOG.md).

## Optional tools

Use `--ink-crop` with [`scripts/ingest_real.py`](scripts/ingest_real.py) or [`scripts/image_to_forcefield.py`](scripts/image_to_forcefield.py) `--images` to remove white padding before resizing. It keeps all marks darker than `--ink-threshold` (default 250), with `--ink-margin` pixels of padding (default 8, before resizing). Blank images keep their size. Cropping is off by default. Use the same settings when preparing training images and making predictions.

To check ranked candidates, export them with [`scripts/predict_real.py`](scripts/predict_real.py) `--nbest-out candidates.jsonl`, then run [`scripts/eval_nbest.py`](scripts/eval_nbest.py) `candidates.jsonl --k 1 3 5`. The report uses unique standardized molecules. For each subset, it checks for the correct molecule among the top candidates, with and without stereochemistry. It also counts cases where the correct candidate was not selected.
Prediction checks are off by default. [`scripts/predict_real.py`](scripts/predict_real.py) `--min-margin 0.2 --max-disagreement 0` adds acceptance fields and keeps the predicted molecule. The margin is the score gap between distinct molecules after standardization. Missing alternatives, or scores that are missing, infinite, or NaN, leave the margin unknown. Agreement checks keep stereochemistry. They do not give the probability that a prediction is correct. Run [`scripts/eval_selective.py`](scripts/eval_selective.py) `validation.jsonl --margins 0 0.2 0.5` on validation data with ranked candidates to see how many predictions pass and how often they are correct before choosing limits. [`scripts/image_to_forcefield.py`](scripts/image_to_forcefield.py) `--respect-confidence` reads acceptance fields from the predictions CSV. Rows with rejected or missing acceptance get a manifest record without geometry.
[`scripts/image_to_forcefield.py`](scripts/image_to_forcefield.py) `--expand-aliases` expands Me, Et, OMe, OEt, Ph, Boc, CO2Me and CO2Et before making 3D coordinates. Each alias must have one single bond to one other atom. Generic R groups and unknown aliases are still rejected. The manifest saves the input, recognized, expanded and standardized structures. Expansion is off by default and does not guess what R groups mean.
Geometry checks are off by default. Use `--geometry-eligibility` to reject molecules with net charge, radicals, or unsupported elements before embedding or labeling. The calculator must list its supported elements, or you must supply them with `--allowed-elements H C N O ...`. Checks include implicit hydrogens. Use `--require-assigned-stereo` to also reject unassigned tetrahedral or double-bond stereo. Either extra flag turns on the checks. Checks run after standardization. Neutral groups with separate charges, such as nitro, are allowed. The manifest lists all reasons a molecule was rejected.
To create train, validation, and test files, run [`scripts/split_forcefield.py`](scripts/split_forcefield.py) `--frames data.extxyz --manifest data.manifest.jsonl --out-dir splits --seed 0`. The same seed gives the same split for each molecule, regardless of input order. All conformers, equivalent SMILES, and stereoisomers stay together. The default fractions are 0.8/0.1/0.1. Use `--fractions` to change them. Small datasets may have empty splits. Molecules with the same connectivity stay in one split. Related molecular scaffolds may still appear in different splits. Output manifests keep the frame matches and indices. Skipped inputs have a separate manifest. Missing or duplicate frame matches cause an error. The output directory must be empty.
[`scripts/image_to_forcefield.py`](scripts/image_to_forcefield.py) `--displaced-samples 3 --max-displacement 0.1` tries three random coordinate changes for each ETKDG conformer, then computes energies and forces. The seed makes the changes repeatable. Each atom moves at most 0.1 Angstrom. Samples are rejected if atoms are closer than `--displacement-min-distance` (default 0.6 Angstrom) or if specified stereochemistry changes. Rejected samples are not retried. The manifest records all attempts and sampling settings. Frames and conformers include parent and sample IDs. Sample zero is the original. Sampling is off by default and cannot be used with relaxation. Whether these extra samples improve force-field training has not been tested.

## Citation

```bibtex
@misc{ouroboros2026,
  title  = {Ouroboros: Rotation-Equivariant Optical Chemical Structure Recognition with Stereochemistry},
  author = {Guan, Yani},
  year   = {2026},
  url    = {https://github.com/yaniguan/ouroboros-ocsr},
  note   = {v0.1.0-alpha research preview}
}
```

## License

Code: MIT, see [LICENSE](LICENSE). Weights and dependency provenance: [MODEL_CARD.md](MODEL_CARD.md).
