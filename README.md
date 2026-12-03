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
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%E2%80%933.12-blue.svg)](pyproject.toml)
[![tests](https://github.com/yaniguan/ouroboros-ocsr/actions/workflows/tests.yml/badge.svg)](https://github.com/yaniguan/ouroboros-ocsr/actions/workflows/tests.yml)

</div>

## What it does

Ouroboros turns an image of a molecule into a SMILES string with stereochemistry. When encoder parameters are matched (`~18.0M`, 3 seeds), its C8 steerable CNN (`Arm C`) beats plain CNNs with and without `360°` rotation augmentation across 24 angles ([**43.9% ± 0.9%** (`C`) and **46.2% ± 0.8%** (`C+`) vs **30.4% ± 0.9%** (`B`) and **12.6% ± 0.3%** (`A`)](benchmarks/param-matched-ablation/)), and even beats `A` upright at `0°` (`+8.4 pp`). On real figures from papers, patents, and hand-drawn notebooks, fine-tuned ensembles score [**46.7%** strict / **49.7%** `InChIKey`](benchmarks/frozen-test-v2/AC-ensemble-beam5-ttapad-report.md) (`85.0%` strict / `92.0%` `InChIKey` on UOB) on the untouched 300-image `frozen-test-v2` holdout, [**54.4%**](benchmarks/stereo-mirror/v3_stereo_finetune.json) on the 298-image `subset100` dev-test set, [**20.5%** (`24.0%` stereo-free)](benchmarks/handdrawn-decimer/) on `DECIMER Hand-drawn` (`n=200`), and [**75.5%**](benchmarks/edge-distill/) across 8 rotated real `UOB` scan angles at `3.4 ms/img` with the distilled pure-PyTorch `edge-student-C-pure` checkpoint.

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
| **`v0.2.0-mit` (`ouroboros-pm-{A,B,C-pure,Cplus-pure,D-pure}.pt`)** | `36,342` mirror-paired `ZINC250k` synthetic renderings (`~18.0M` matched encoders) | **MIT** | `46.2% ± 0.8%` (`C+`) / `43.9% ± 0.9%` (`C`) / `42.3% ± 0.8%` (`D`) vs `30.4%` (`B`) / `12.6%` (`A`) 24-angle sweep | `python -m ouroboros.weights fetch --preset param-matched` ([Release `v0.2.0-mit`](https://github.com/yaniguan/ouroboros-ocsr/releases/tag/v0.2.0-mit)) |
| **`v0.2.0` (`handdrawn`, `real-v2`, `stereo-v3`, `stereo-v4`, `edge`)** | `VERDICT-PMC` (`CC-BY-NC-4.0`) + disjoint `DECIMER Hand-drawn` (`CC-BY-4.0`) + synthetic | **CC-BY-NC-4.0** (non-commercial, separate from MIT) | `46.7%` `frozen-test-v2` (`real-v2`); `20.5%` hand-drawn & `45.6%` `PMC val` (`handdrawn`); `37.9%` `A` / `28.2%` `C` mirror consistency (`stereo-v4`); `75.5%` rotated `UOB` @ `3.4 ms` (`edge`) | `python -m ouroboros.weights fetch --preset {handdrawn,real-v2,stereo-v3,stereo-v4,edge}` ([Release `v0.2.0`](https://github.com/yaniguan/ouroboros-ocsr/releases/tag/v0.2.0)) |

Want a UI?
- **No install (GitHub Pages):** open [https://yaniguan.github.io/ouroboros-ocsr/lab/](https://yaniguan.github.io/ouroboros-ocsr/lab/) in any browser to explore 500 built-in bio and electrolyte 3D molecules and run physics and symmetry checks.
- `python -m ouroboros.demo --checkpoint checkpoints/ouroboros-C.pt` opens the small 2D rotation demo.

## Key features

- **Rotation-aware encoder.** C8 steerable CNN (`Arm C`, `Arm C+`) and lifted group self-attention (`Arm D`) next to CNN baselines without (`A`) and with (`B`) rotation augmentation at matched parameter budgets.
- **Stereo-aware SMILES & 2D CIP registration.** Exact match is scored with full stereochemistry after RDKit standardization, backed by `SpatialStereoHead`, `TokenAtomCIPHead`, and 2D bipartite stereo alignment (`ouroboros/decode/stereo_align.py`).
- **Strong decoding.** Beam search, RDKit-validity reranking, multi-model ensembles, KV-cached decoding, and test-time augmentation in [`scripts/predict_real.py`](scripts/predict_real.py).
- **One scoring harness.** Exact match, stereo-free match, InChIKey, MolScribe parity, Tanimoto, and bootstrap CIs in [`scripts/eval_predictions.py`](scripts/eval_predictions.py).
- **Leakage check.** [`scripts/check_leakage.py`](scripts/check_leakage.py) fails if any test molecule's InChIKey or connectivity block appears in a training set.
- **Verified weights.** Release checkpoints are pure PyTorch (`weights_only=True`, zero `escnn` needed at inference) and fetched with SHA256 checks.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-chart-dark.svg">
  <img src="assets/results-chart-light.svg" alt="Measured Ouroboros accuracy across 24 rotation angles and 298 real document figures" width="100%">
</picture>

### 1. Held-out real figures (`frozen-test-v2` & `subset100`)

**Held-out release test (`frozen-test-v2`, scored once):** 300 figures (ACS 100, UOB 100, USPTO 100; 57 `has_stereo`, 243 `no_stereo`). It has zero molecule or connectivity overlap with `subset100`, `VERDICT-PMC` (`train`/`val`), and `ZINC250k`; in the `MOSES` source pool (`1,936,962` rows), 2 `UOB` molecules match on stereo-free canonical SMILES (`maybridge-0449-1045053637`, split hash `0.933208`; `maybridge-0287-896214162`, split hash `0.725757`) and 1 additional `UOB` molecule matches as a mobile-H tautomer by `InChIKey` (`maybridge-0132-696194183`, split hash `0.757998`), all hashing to the synthetic `train` split (`> 0.04` `test+val` cut) while committed files do not record whether they fell inside the 200k prefix used to train `v0` ([`benchmarks/frozen-test-v2/leakage.json`](benchmarks/frozen-test-v2/leakage.json)). Decoding (`AC-ensemble-beam5-ttapad`) was locked strictly on `PMC val` (`44.6%` across 963 validation images, [`benchmarks/frozen-test-v2/val_selection.json`](benchmarks/frozen-test-v2/val_selection.json)) before scoring `frozen-test-v2` once.

| Model / metric on `frozen-test-v2` (locked on `PMC val`) | All (`n=300`) | ACS | UOB | USPTO | `has_stereo` (`n=57`) | `no_stereo` (`n=243`) | Source |
|---|---|---|---|---|---|---|---|
| **A + C ensemble, beam 5 + `pad` TTA (strict Ouroboros exact)** | **46.7%** (CI 40.7–51.7) | **30.0%** | **85.0%** | **25.0%** | **1.8%** | **57.2%** | [`benchmarks/frozen-test-v2/AC-ensemble-beam5-ttapad-report.md`](benchmarks/frozen-test-v2/AC-ensemble-beam5-ttapad-report.md) |
| **Same predictions, tautomer-insensitive `InChIKey` (stereo kept)** | **49.7%** (CI 44.0–55.3) | **30.0%** | **92.0%** | **27.0%** | **1.8%** | **60.9%** | [`benchmarks/frozen-test-v2/AC-ensemble-beam5-ttapad-report.md`](benchmarks/frozen-test-v2/AC-ensemble-beam5-ttapad-report.md) |
| **Same predictions under MolScribe parity (`arXiv:2205.14311`)** | **48.0%** (CI 42.0–53.3) | **33.0%** | **86.0%** | **25.0%** | **8.8%** | **57.2%** | [`benchmarks/frozen-test-v2/molscribe_parity_report.json`](benchmarks/frozen-test-v2/molscribe_parity_report.json) |

Nine predictions match on standard `InChIKey` (stereo layers preserved) while differing in mobile-H tautomer SMILES under strict canonicalization: 7 on `UOB` (`maybridge-0503-638912597`, `maybridge-0022-602054893`, `maybridge-0340-211040256`, `maybridge-0132-696194183`, `maybridge-0364-1039394463`, `maybridge-0072-893374828`, `maybridge-0158-975276220`; `85.0% -> 92.0%`) and 2 on `USPTO` (`US07317032-20080108-C00214`, `US07317032-20080108-C00211`; `25.0% -> 27.0%`), raising `ALL` from `46.7%` to `49.7%`.

**Dev-test set (`subset100`):** 298 figures (ACS 100, UOB 100, USPTO 98). Public **MolScribe** was run on the same 298 images ([`benchmarks/external-molscribe/`](benchmarks/external-molscribe/)). This set was inspected across development rounds, so it is a dev-test set, not a clean holdout.

| Model | All (`n=298`) | ACS (`n=100`) | UOB (`n=100`) | USPTO (`n=98`) | Source |
|---|---|---|---|---|---|
| *External reference:* **MolScribe** (`swin_base_char_aux_1m`, MolScribe parity / strict Ouroboros) | `85.2%` / `80.9%` (CI `81.2–88.9` / `76.2–85.2`) | `73%` / `60%` | `88%` / `88%` | `94.9%` / `94.9%` | [`benchmarks/external-molscribe/README.md`](benchmarks/external-molscribe/README.md) |
| **Ouroboros `v3` A + C ensemble, beam 5 + TTA (`max_len=384`)** | **54.4%** | **39%** | **85%** | **38.8%** | [`benchmarks/stereo-mirror/v3_stereo_finetune.json`](benchmarks/stereo-mirror/v3_stereo_finetune.json) |
| **Ouroboros `v2` A + C ensemble, beam 5 + TTA (`dev-test`)** | **54.0%** (CI 48.3–59.7) | **40%** | **84%** | **37.8%** | [`benchmarks/finetune-v2-oct30/AC-ensemble-beam5-ttapad-report.md`](benchmarks/finetune-v2-oct30/AC-ensemble-beam5-ttapad-report.md) |
| Ouroboros `v2` A + C ensemble, beam 5, no TTA | 52.3% (CI 46.6–58.1) | 37% | 85% | 34.7% | [`benchmarks/finetune-v2-oct30/AC-ensemble-beam5-report.md`](benchmarks/finetune-v2-oct30/AC-ensemble-beam5-report.md) |
| Ouroboros `v2` A alone, greedy | 51.0% | 38% | 84% | 30.6% | [`benchmarks/finetune-v2-oct30/A-selected-report.md`](benchmarks/finetune-v2-oct30/A-selected-report.md) |
| Ouroboros `v2` C alone, greedy (`v4` `C-pure`: `38.6%`) | 37.6% | 20% | 74% | 18.4% | [`benchmarks/finetune-v2-oct30/C-selected-report.md`](benchmarks/finetune-v2-oct30/C-selected-report.md) |

### 2. Parameter-matched 3-seed encoder ablation (`~18.0M` encoders, 15 GPU runs)

All five encoders are matched within `2.1%` (`17.81M–18.19M` encoder parameters, shared `25.36M` decoder + `SpatialStereoHead`) and trained from scratch across 3 seeds (`0, 1, 2`) on `36,342` mirror-paired `ZINC250k` depictions (`0` connectivity overlap with eval sets; full receipts in [`benchmarks/param-matched-ablation/`](benchmarks/param-matched-ablation/)):

| Arm (`3` seeds, `mean ± std`) | Encoder (`~18.0M`) | `360°` aug | Synth `0°` | Synth `90°` | Synth 24-angle mean | Zero-shot real `UOB` 8-angle mean |
|---|---|---|---:|---:|---:|---:|
| **`C+`** | `C8` steerable + `OrbitStatsPool` | Yes | **46.2% ± 1.8%** | **46.2% ± 1.8%** | **46.2% ± 0.8%** | **39.0% ± 4.0%** |
| **`C`** | `C8` steerable + `OrbitStatsPool` | No | **45.9% ± 1.4%** | **45.9% ± 1.4%** | **43.9% ± 0.9%** | **40.6% ± 1.3%** |
| **`D`** | `C8` steerable + lifted group self-attention | No | 43.4% ± 1.9% | 43.4% ± 1.9% | **42.3% ± 0.8%** | **36.2% ± 1.2%** |
| **`B`** | Plain ResNet CNN + 2D pos | Yes | 29.9% ± 0.8% | 28.5% ± 1.0% | **30.4% ± 0.9%** | **30.6% ± 2.3%** |
| **`A`** | Plain ResNet CNN + 2D pos | No | 37.5% ± 1.6% | 17.7% ± 1.1% | **12.6% ± 0.3%** | **9.1% ± 0.3%** |

### 3. Hand-drawn sketches (`DECIMER Hand-drawn`, `n = 200`)

Controlled 4-tier adaptation on a seeded 200-image `DECIMER Hand-drawn` split (`0` connectivity overlap with all training and validation sets; full receipts in [`benchmarks/handdrawn-decimer/`](benchmarks/handdrawn-decimer/)):

| Adaptation tier (`A + C`, beam 5 + `pad` TTA) | Hand-drawn exact (`n=200`) | Stereo-free exact | Mean Tanimoto | `PMC val` (`n=963`) |
|---|---:|---:|---:|---:|
| **Tier 4 · Disjoint real `DECIMER_HDM` (`4,458`) + `PMC` + synth** | **20.5%** (`[15.0, 26.5]`) | **24.0%** | **0.484** | **45.6%** |
| Tier 3 · Synthetic elastic-warp augmentation only | 5.0% (`[2.0, 8.5]`) | 7.0% | 0.318 | 44.8% |
| Tier 2 · Publication figures only (`v2`) | 4.5% (`[2.0, 7.5]`) | 6.0% | 0.312 | 44.6% |
| Tier 1 · Synthetic RDKit only (`v0.1.0-alpha`) | 0.0% | 0.0% | 0.137 | — |

### 4. Enantiomer mirror-pair & `v4` atom-level stereo alignment (`chiral_200`, 3 seeds)

Evaluated on `200` molecule-disjoint chiral test molecules rendered normally and mirrored at `0°` and `90°` (`38.1%` uniform-stereoisomer chance baseline; full receipts in [`benchmarks/stereo-mirror/`](benchmarks/stereo-mirror/)):

| Checkpoint & stereo alignment mode | `0°` Mirror consistency | `0°` Both exact | Multi-center (`K>=2`) mir. | `90°` Mirror consistency |
|---|---:|---:|---:|---:|
| `v0.1.0-alpha` `A` / `C-pure` (greedy `none`) | `7.6%` / `9.7%` | `5.1%` / `4.8%` | `0.0%` / `2.9%` | `0.0%` / `9.7%` |
| `v3-stereo` `A` / `C-pure` (`SpatialStereoHead` `net_count`) | `12.7%` / `19.3%` | `5.7%` / `8.9%` | `6.3%` / `8.9%` | `0.0%` / `19.3%` |
| **`v3-stereo-A` + `v4` `bipartite` (zero retraining, fp32)** | **41.2%** (`61/148`) | **16.2%** (`24/148`) | **30.2%** (`19/63`) | — (`A` not rot-inv) |
| **`v4-stereo-A` (`TokenAtomCIPHead`, 3-seed GPU mean)** | **37.9% ± 5.8%** (peak **41.2%**) | **15.0% ± 2.1%** | **24.9%** | — |
| **`v4-stereo-C-pure` (`TokenAtomCIPHead`, 3-seed GPU mean)** | **28.2% ± 0.0%** (`37/131`) | **9.9% ± 0.0%** | **23.2%** (`33.3%` zero-net-CIP) | **28.2% ± 0.0%** (exact `C4`) |

### 5. Distilled & quantized single-model edge students (`edge-student-A` & `edge-student-C-pure`)

Single-model greedy students distilled from the `AC` beam-5 teacher (`0` connectivity overlap with eval sets; full receipts in [`benchmarks/edge-distill/`](benchmarks/edge-distill/) and [`benchmarks/edge-quantize/`](benchmarks/edge-quantize/)):

| Model | `PMC val` (`n=963`) | `UOB` `0°` | **Rotated real `UOB` 8-angle mean** | Latency (`L40S` / CPU `int8`) | `fp16` size (`drop`) |
|---|---:|---:|---:|---:|---:|
| **`edge-student-C-pure` (1-view pure-PyTorch `C8`)** | 31.5% | 75.0% | **75.5%** (`76.0%` off-grid `45°`) | **`3.4 ms` GPU** / `112 ms` CPU | **`80.5 MB` (`0.00 pp`)** |
| `edge-student-A` + `rot4` TTA (4 views) | — | 77.0% | 39.0% (`1.0%` off-grid `45°`) | `17.5 ms` GPU | `87.0 MB` (`0.00 pp`) |
| **`edge-student-A` (1-view plain CNN)** | **40.3%** (`11.6x` teacher speed) | **84.0%** | 17.1% (`1.8%` off-grid `45°`) | **`3.2 ms` GPU** / `129 ms` 4t CPU | **`87.0 MB` (`0.00 pp`)** |

Additional receipts: rotated `v0.1.0-alpha` real scans ([`benchmarks/rotated-real-uob/`](benchmarks/rotated-real-uob/)), selective confidence gating (`97.8%` precision at `30%` coverage, [`benchmarks/selective-gate/`](benchmarks/selective-gate/)), and single-image CPU modes ([`benchmarks/cpu-api/`](benchmarks/cpu-api/)).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/overview-dark.svg">
  <img src="assets/overview-light.svg" alt="Ouroboros pipeline from rotated 2D depiction through C8 steerable encoder and Transformer decoder to 3D MACE forces and spectra" width="100%">
</picture>

| Arm | Image encoder | Random rotation in training |
|---|---|---|
| A | ResNet-style CNN + absolute positions + Transformer mixer | No |
| B | Same as A | Yes, uniform 0–360° |
| C / C+ | C8 steerable CNN + `OrbitStatsPool` + invariant spatial mixer | No (`C`) / Yes, 0–360° (`C+`) |
| D | C8 steerable CNN + lifted C8 group self-attention | No |

## Repo layout

```
ouroboros/    core package: data/, encoder/ (incl. stereo head and TokenAtomCIPHead), decode/ (incl. v4 stereo alignment),
              eval/ (Ouroboros + MolScribe parity), geometry/, train/, demo/, weights, infer.py, grpo_verifier.py
lab/          GRPO reward hook (grpo_verifier.py) and molecule context JSONL for agents
scripts/      predict, evaluate, build data, leakage check, profile, export weights, website data
configs/      training configs
colab/        GPU notebooks
benchmarks/   measured receipts, one folder per experiment
site/         project website and Browser 3D Lab (GitHub Pages)
```

## Limitations / status

- **Release tiers (`MIT` vs `CC-BY-NC-4.0`).** Pure-synthetic weights (`v0.1.0-alpha` and `v0.2.0-mit`) are distributed under **MIT**, while real-document, hand-drawn, stereo-feedback, atom-CIP, and distilled edge weights (`v0.2.0`, `python -m ouroboros.weights fetch --preset {handdrawn,real-v2,stereo-v3,stereo-v4,edge}`) are published in a separate **CC-BY-NC-4.0** release because they train on `VERDICT-PMC`.
- **Weak spots on real figures:** stereochemistry (`v2` scores [1.8%](benchmarks/frozen-test-v2/AC-ensemble-beam5-ttapad-report.md) on the 57 `has_stereo` figures in `frozen-test-v2` vs `57.2%` on `no_stereo`, and `18.4%–20.4%` on the 49 `has_stereo` figures in `subset100`), long patent molecules, and condensed R-groups / abbreviations (ACS). On 200 synthetic enantiomer pairs ([`benchmarks/stereo-mirror/`](benchmarks/stereo-mirror/)), 2D bipartite + `TokenAtomCIPHead` registration (`v4`) lifts mirror consistency from `7.6% -> 37.9% ± 5.8%` (peak `41.2%`) on `Arm A` and from `9.7% -> 28.2%` at both `0°` and `90°` on `Arm C-pure`, while exact stereoisomer recovery on multi-center natural products remains an active open problem.
- C8 is a discrete rotation prior; rasterization means predictions need not match at every off-grid angle unless combined with continuous rotation augmentation (`Arm C+`, `46.2%` across 24 angles).

Weights and provenance: [MODEL_CARD.md](MODEL_CARD.md). Data rules: [DATA.md](DATA.md).

Older side tools (local physics workbench UI, lab-vision well finder, image-to-force-field pipeline, notebook generators, pilot runners and older notes) were removed from `main` in December 2026. They are kept under the git tag [`archive/pre-slim-2026-12`](https://github.com/yaniguan/ouroboros-ocsr/tree/archive/pre-slim-2026-12). The paper branches P1 and P2 are kept as tags [`archive/branch/p1-phys-spec-ocsr-bench`](https://github.com/yaniguan/ouroboros-ocsr/tree/archive/branch/p1-phys-spec-ocsr-bench) and [`archive/branch/p2-mlip-blindspot-distill`](https://github.com/yaniguan/ouroboros-ocsr/tree/archive/branch/p2-mlip-blindspot-distill).

## Citation

```bibtex
@misc{ouroboros2026,
  title  = {Ouroboros: Rotation-Equivariant Optical Chemical Structure Recognition with Stereochemistry},
  author = {Guan, Yani},
  year   = {2026},
  url    = {https://github.com/yaniguan/ouroboros-ocsr},
  note   = {v0.2.0 & v0.2.0-mit release benchmarks}
}
```

## License

Code: MIT, see [LICENSE](LICENSE). Weights and dependency provenance: [MODEL_CARD.md](MODEL_CARD.md).
