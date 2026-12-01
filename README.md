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

Ouroboros turns an image of a molecule into a SMILES string with stereochemistry. On synthetic rotated drawings, its C8 steerable CNN (arm C) matches rotation augmentation without rotating training images ([65.8% vs 65.7%](benchmarks/v0.1.0-alpha/) across 24 angles). On real figures from papers and patents, the fine-tuned A + C ensemble scores [**46.7%** strict / **49.7%** tautomer-insensitive `InChIKey`](benchmarks/frozen-test-v2/AC-ensemble-beam5-ttapad-report.md) (`85.0%` strict / `92.0%` `InChIKey` on UOB) on the untouched 300-image `frozen-test-v2` holdout with validation-locked decoding, and [**54.0%**](benchmarks/finetune-v2-oct30/AC-ensemble-beam5-ttapad-report.md) on the 298-image `subset100` dev-test set (where plain CNN arm A is the stronger single model: [51.0%](benchmarks/finetune-v2-oct30/A-selected-report.md) vs [37.6%](benchmarks/finetune-v2-oct30/C-selected-report.md) for C).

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
- **No install (GitHub Pages):** open [https://yaniguan.github.io/ouroboros-ocsr/lab/](https://yaniguan.github.io/ouroboros-ocsr/lab/) in any browser to explore 500 built-in bio and electrolyte 3D molecules and run physics and symmetry checks.
- `python -m ouroboros.demo --checkpoint checkpoints/ouroboros-C.pt` opens the small 2D rotation demo.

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

**Dev-test set (`subset100`):** 298 figures (ACS 100, UOB 100, USPTO 98). Public **MolScribe** was run on the same 298 images ([`benchmarks/external-molscribe/`](benchmarks/external-molscribe/)). This set was looked at during many rounds of model work, so it is a dev-test set, not a clean test set.

| Model | All (`n=298`) | ACS (`n=100`) | UOB (`n=100`) | USPTO (`n=98`) | Source |
|---|---|---|---|---|---|
| *External reference:* **MolScribe** (`swin_base_char_aux_1m`, MolScribe parity / strict Ouroboros) | `85.2%` / `80.9%` (CI `81.2–88.9` / `76.2–85.2`) | `73%` / `60%` | `88%` / `88%` | `94.9%` / `94.9%` | [`benchmarks/external-molscribe/README.md`](benchmarks/external-molscribe/README.md) |
| **Ouroboros A + C ensemble, beam 5 + TTA (`dev-test`)** | **54.0%** (CI 48.3–59.7) | **40%** | **84%** | **37.8%** | [`benchmarks/finetune-v2-oct30/AC-ensemble-beam5-ttapad-report.md`](benchmarks/finetune-v2-oct30/AC-ensemble-beam5-ttapad-report.md) |
| Ouroboros A + C ensemble, beam 5, no TTA | 52.3% (CI 46.6–58.1) | 37% | 85% | 34.7% | [`benchmarks/finetune-v2-oct30/AC-ensemble-beam5-report.md`](benchmarks/finetune-v2-oct30/AC-ensemble-beam5-report.md) |
| Ouroboros A alone, greedy | 51.0% | 38% | 84% | 30.6% | [`benchmarks/finetune-v2-oct30/A-selected-report.md`](benchmarks/finetune-v2-oct30/A-selected-report.md) |
| Ouroboros C alone, greedy | 37.6% | 20% | 74% | 18.4% | [`benchmarks/finetune-v2-oct30/C-selected-report.md`](benchmarks/finetune-v2-oct30/C-selected-report.md) |

More measured receipts, one folder per experiment: rotated real scans ([`benchmarks/rotated-real-uob/`](benchmarks/rotated-real-uob/)), the parameter-matched 3-seed encoder study ([`benchmarks/param-matched-ablation/`](benchmarks/param-matched-ablation/)), hand-drawn figures ([`benchmarks/handdrawn-decimer/`](benchmarks/handdrawn-decimer/)), the selective confidence gate ([`benchmarks/selective-gate/`](benchmarks/selective-gate/)) and CPU latency ([`benchmarks/cpu-api/`](benchmarks/cpu-api/)).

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

- **Release tiers (`MIT` vs `CC-BY-NC-4.0`).** Pure-synthetic weights (`v0.1.0-alpha` and `v0.2.0-mit`) are distributed under **MIT**, while real-document, hand-drawn, stereo-feedback, and distilled edge weights (`v0.2.0`, `python -m ouroboros.weights fetch --preset {handdrawn,real-v2,stereo-v3,edge}`) are published in a separate **CC-BY-NC-4.0** release because they train on `VERDICT-PMC`.
- **Weak spots on real figures:** stereochemistry (fine-tune v2 scores [1.8%](benchmarks/frozen-test-v2/AC-ensemble-beam5-ttapad-report.md) on the 57 `has_stereo` figures in `frozen-test-v2` vs `57.2%` on `no_stereo`, and on the 49 `has_stereo` figures in `subset100` scores [18.4%](benchmarks/finetune-v2-oct30/AC-ensemble-beam5-ttapad-report.md) with `pad` TTA, [20.4%](benchmarks/finetune-v2-oct30/AC-ensemble-beam5-report.md) without TTA, [16.3%](benchmarks/finetune-v2-oct30/A-selected-report.md) for arm A greedy, and [8.2%](benchmarks/finetune-v2-oct30/C-selected-report.md) for arm C greedy, vs [2.0%](benchmarks/real-subset100-rgroups/A_report.json) for released arm A), long patent molecules, and R-groups / abbreviations (ACS). On synthetic mirror-image pairs of 200 chiral test molecules ([`benchmarks/stereo-mirror/`](benchmarks/stereo-mirror/), `scripts/eval_mirror_pairs.py`), released `v0.1.0-alpha` arms `A`, `B`, and `C_pure` output true mirror-image enantiomers on only `7.6%`, `5.8%`, and `9.7%` of right-connectivity pairs (collapsing to the identical SMILES on `76.5%–83.2%`). Fine-tuning with `--mirror-pairs`, `SpatialStereoHead(feedback=True)`, and `max_len=384` lifts held-out 2D `(R)/(S)` spatial peak hit rate from `38.7%–43.1%` to **`68.9%–70.0%`** and, paired with `C4`-invariant CIP alignment (`--align-stereo`), doubles `C_pure` mirror consistency to **`19.3%`** (`26/135`) at both `0°` and `90°` (`12.7%` on `A` at `0°`), though still below the `38.1%` stereoisomer chance baseline because 1D SMILES `@`/`@@` tokens depend on canonical graph-traversal parity.
- C8 is a discrete rotation prior; rasterization means predictions need not match at every angle unless combined with continuous rotation augmentation (`Arm C+`, `46.2%` across 24 angles).

Weights and provenance: [MODEL_CARD.md](MODEL_CARD.md). Data rules: [DATA.md](DATA.md).

Older side tools (local physics workbench UI, lab-vision well finder, image-to-force-field pipeline, notebook generators, pilot runners and older notes) were removed from `main` in December 2026. They are kept under the git tag [`archive/pre-slim-2026-12`](https://github.com/yaniguan/ouroboros-ocsr/tree/archive/pre-slim-2026-12). The paper branches P1 and P2 are kept as tags [`archive/branch/p1-phys-spec-ocsr-bench`](https://github.com/yaniguan/ouroboros-ocsr/tree/archive/branch/p1-phys-spec-ocsr-bench) and [`archive/branch/p2-mlip-blindspot-distill`](https://github.com/yaniguan/ouroboros-ocsr/tree/archive/branch/p2-mlip-blindspot-distill).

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
