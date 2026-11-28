# Edge Student Distillation (`A + C` Beam-5 + `pad` TTA Teacher -> Greedy Arm `A` Student)

Distillation run for Issue `#80` following [`lab/configs/edge_distill.json`](../../lab/configs/edge_distill.json) (`python -m lab.edge_plan --dry-run`) on UCLA Hoffman2 node `g19` (`NVIDIA L40S` 48 GB GPU, `AMD EPYC 9634` CPU, PyTorch `2.11.0+cu128`).

## 1. Pre-training acceptance targets (locked before training)

Locked in [`lab/configs/edge_distill.json`](../../lab/configs/edge_distill.json) prior to student training on the 963-image molecule-disjoint `PMC val` split:

- **Maximum allowed exact-match drop vs teacher (`max_exact_drop_pp`):** `<= 5.0 pp` below `AC-ensemble-beam5-ttapad` (`44.55%` -> student target `>= 39.55%` strict exact match with stereochemistry).
- **Minimum throughput speedup vs teacher (`min_speedup_vs_teacher`):** `>= 4.0x` `img/s` speedup from 1-arm, 1-view greedy decoding vs 2-arm, 2-view beam-5 ensemble rescoring on the same GPU.

## 2. Unlabeled candidate pool, selective teacher pseudo-labeling & leakage gate

1. **Unlabeled real/candidate figure shards (`unlabeled_pool_receipt.json`):** `2,400` non-benchmark candidate depictions (`800` `CLEF` patent scans, `800` `ChemDraw` renderings, `800` `USPTO-10K` patent structures from `Keylab/OCSR-Benchmarks` @ `2fdcdc59067acb36d84ddc82c1ace24c91d5ad71`, disjoint from `USPTO`/`UOB`/`ACS` evaluation sets and stripped of all SMILES metadata on shard creation).
2. **Teacher decoding & selective gate (`pseudo_label_summary.json`):** decoded with `scripts/predict_real.py --unlabeled --beam 5 --tta pad --min-margin 0.05 --max-disagreement 0.0` (`finetune-v2-A.pt` + `finetune-v2-C.pt`) and filtered through `python -m lab.molecule_context --manifest-out`:
   - `277` `status=ok` rows kept (`11.54%` yield: `52` `CLEF`, `127` `ChemDraw`, `98` `USPTO-10K`; `100%` ingest parse rate via `scripts/ingest_real.py --ink-crop`).
   - `62` `review` (`pseudo_atoms` / `unassigned_stereo`), `2,023` `rejected` (selective gate), and `38` `invalid` rows excluded from student supervision.
3. **Connectivity-block leakage gate (`leakage_gate.json`):** `scripts/check_leakage.py --fail-on-connectivity` verified **`0` full `InChIKey` overlap and `0` 14-character connectivity-block overlap** across all `9` `(eval, train)` pairs (`subset100:test` `n=295`, `frozen-test-v2` `n=300`, and `PMC val` `n=847` unique `InChIKey`s against `pseudo`, `pmc_train`, and `synth_train`).

## 3. Student training & checkpoint receipt (`student_checkpoint_receipt.json`)

- **Initialization & recipe (`student_prepare_summary.json`):** `arm A` (`43,272,640` params: `17.81M` CNN+mixer encoder, `25.46M` 6-layer Transformer decoder, `vocab_size=331`), initialized from `finetune-v2-A.pt` (`SHA-256: ac715c5bd54c41ac19844e60bb9e4ecf2583c2c05fb5799d28b72f8d36310606`), trained with `python -m ouroboros.train` for `3,000` BF16 steps (`batch_size=32`, `lr=5e-6`, `warmup=150`, `label_smoothing=0.05`, `real_fraction=0.75` over `PMC train` + `pseudo` shards + `25,000` R-group synthetic shards).
- **Throughput & checkpoint selection:** `753.44 img/s` median training throughput (`334.75 s` wall time on 1x `NVIDIA L40S`), validating all `963` `PMC val` images every `250` steps (`at_start=true`). Selected `best-step-00001750.pt` (`40.50%` BF16 `PMC val` exact vs `40.39%` at step 0).
- **Exported inference checkpoint (`CC-BY-NC-4.0`, staged on `/u/scratch`):** `edge-student-A.pt` (`173,233,297` bytes, `SHA-256: 03f54b5c1a6ec29aa364efea71058466b00fe9b32a4c8ea3444d4e95ece15899`).

## 4. Same-split `PMC val` comparison (`n = 963`, `batch_size = 32`, `NVIDIA L40S`)

Full harness reports in [`pmc_val_distill_comparison.json`](pmc_val_distill_comparison.json), [`val_teacher_AC_beam5_ttapad_report.md`](val_teacher_AC_beam5_ttapad_report.md), [`val_baseline_A_greedy_report.md`](val_baseline_A_greedy_report.md), and [`val_student_A_greedy_report.md`](val_student_A_greedy_report.md):

| Model (`PMC val`, `n = 963`, `fp32` on `L40S`) | Decoding | Exact (strict) | 95% CI | `has_stereo` (`n=259`) | `no_stereo` (`n=704`) | `InChIKey` | MolScribe exact | RDKit valid | Mean Tanimoto | `img/s` (`ms/img`) | Speedup vs teacher |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`AC` teacher (`finetune-v2-A + C`)** | 2 models x 2 views, beam 5, `pad` TTA | **44.55%** | `[41.43%, 47.66%]` | **13.51%** | **55.97%** | **46.83%** | **45.07%** | **99.17%** | **0.7436** | `13.96` (`71.65 ms`) | `1.00x` |
| Pre-distillation `A` (`finetune-v2-A`) | 1 model x 1 view, greedy | `40.08%` | `[37.18%, 43.09%]` | `11.20%` | `50.71%` | `42.16%` | `40.39%` | `84.53%` | `0.6444` | `163.58` (`6.11 ms`) | `11.72x` |
| **Distilled student (`edge-student-A`)** | **1 model x 1 view, greedy** | **40.29%** | `[37.18%, 43.41%]` | **11.20%** | **50.99%** | **42.26%** | **40.71%** | **86.50%** | **0.6542** | **`161.66`** (`6.19 ms`) | **`11.58x`** |

- **Target check:** student-vs-teacher exact-match gap is **`4.26 pp`** (`<= 5.0 pp` target **PASSED**), improving over the pre-distillation `A` greedy baseline on strict exact match (`+0.21 pp`), stereo-free exact match (`43.61%` vs `43.09%`, `+0.52 pp`), RDKit validity (`86.50%` vs `84.53%`, `+1.97 pp`), and mean Tanimoto (`0.6542` vs `0.6444`), while running **`11.58x` faster** (`>= 4.0x` target **PASSED**).
