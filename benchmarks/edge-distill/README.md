# Single-Model Edge Student Distillation (`edge-student-A` & `edge-student-C-pure`)

Measured distillation receipts on UCLA Hoffman2 (`NVIDIA L40S` 48 GB GPU, PyTorch `cu128`), distilling the 2-model, 2-view `A + C` (`beam=5 + pad TTA`) teacher into fast single-model greedy students (`python -m ouroboros.weights fetch --preset edge`).

## 1. Pseudo-labeling & connectivity-block leakage gate

- **Unlabeled candidate pool ([`unlabeled_pool_receipt.json`](unlabeled_pool_receipt.json)):** `2,400` non-benchmark candidate depictions (`800` `CLEF` patent scans, `800` `ChemDraw` renderings, `800` `USPTO-10K` patent structures, disjoint from all `USPTO`/`UOB`/`ACS` evaluation sets and stripped of SMILES metadata).
- **Selective teacher pseudo-labeling ([`pseudo_label_summary.json`](pseudo_label_summary.json)):** decoded with `scripts/predict_real.py --unlabeled --beam 5 --tta pad --min-margin 0.05 --max-disagreement 0.0` and filtered through `lab.molecule_context`, keeping `277` high-confidence `status=ok` rows (`11.5%` yield, `100%` RDKit parse rate) while rejecting uncertain or ambiguous depictions.
- **Zero leakage ([`leakage_gate.json`](leakage_gate.json)):** `scripts/check_leakage.py --fail-on-connectivity` verified **`0` full `InChIKey` overlap and `0` 14-character connectivity-block overlap** across all `9` `(eval, train)` pairs (`subset100`, `frozen-test-v2`, and `PMC val` against `pseudo`, `pmc_train`, and `synth_train`). `frozen-test-v2` was never touched.

## 2. Same-split `PMC val` comparison (`n = 963`, `batch_size = 32`, `NVIDIA L40S`)

Full receipts in [`pmc_val_distill_comparison.json`](pmc_val_distill_comparison.json), [`val_teacher_AC_beam5_ttapad_report.json`](val_teacher_AC_beam5_ttapad_report.json), [`val_student_A_greedy_report.json`](val_student_A_greedy_report.json), and [`edge_student_C_summary.json`](edge_student_C_summary.json):

| Model (`PMC val`, `n = 963`, `fp32`) | Decoding | Exact (strict) | 95% CI | `has_stereo` (`n=259`) | `no_stereo` (`n=704`) | `InChIKey` | RDKit valid | `img/s` (`ms/img`) | Speedup vs teacher |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`AC` teacher (`ouroboros-v2-A + C`)** | 2 models x 2 views, beam 5, `pad` TTA | **44.55%** | `[41.43%, 47.66%]` | **13.51%** | **55.97%** | **46.83%** | **99.17%** | `13.96` (`71.65 ms`) | `1.00x` |
| Pre-distillation `A` (`ouroboros-v2-A`) | 1 model x 1 view, greedy | `40.08%` | `[37.18%, 43.09%]` | `11.20%` | `50.71%` | `42.16%` | `84.53%` | `163.58` (`6.11 ms`) | `11.72x` |
| **Distilled `edge-student-A`** | **1 model x 1 view, greedy** | **40.29%** | `[37.18%, 43.41%]` | **11.20%** | **50.99%** | **42.26%** | **86.50%** | **`162.30` (`6.16 ms`)** | **`11.63x`** |
| Pre-distillation `C-pure` (`ouroboros-v2-C-pure`) | 1 model x 1 view, greedy | `31.05%` | `[28.14%, 33.85%]` | `9.65%` | `38.92%` | `31.46%` | `85.25%` | `180.69` (`5.53 ms`) | `12.94x` |
| **Distilled `edge-student-C-pure`** | **1 model x 1 view, greedy** | **31.46%** | `[28.45%, 34.27%]` | **10.81%** | **39.06%** | **31.88%** | **85.57%** | **`180.90` (`5.53 ms`)** | **`12.96x`** |

## 3. Rotated real `UOB` scans (`n = 100` figures x `8` angles `0°–315°`, `45°` steps)

Full per-angle receipts in [`edge_student_C_summary.json`](edge_student_C_summary.json):

| Distilled edge model | Views | `UOB` `0°` | `90° / 180° / 270°` mean | Off-grid `45° / 135° / 225° / 315°` mean | **8-angle mean** | Latency (`L40S`) |
|---|---:|---:|---:|---:|---:|---:|
| **`edge-student-C-pure` (pure-PyTorch `C8`)** | **1** | 75.0% | **75.0%** | **76.0%** | **75.50%** | **`3.42 ms/img`** |
| `edge-student-A` + `rot4` TTA | 4 | 77.0% | **77.0%** | 1.0% | 39.00% | `17.54 ms/img` |
| `edge-student-A` (1-view plain CNN) | 1 | **84.0%** | 15.3% | 1.8% | 17.13% | `3.21 ms/img` |

Single-pass `edge-student-C-pure` (`zero escnn` at inference) beats 4-view `edge-student-A + rot4` by **`+36.50 pp`** across 8 angles while running **`5.1x` faster** (`3.42 ms` vs `17.54 ms/img`), because `rot4` TTA still fails on `45° / 135° / 225° / 315°` off-grid scans (`1.0%` vs `76.0%`).
