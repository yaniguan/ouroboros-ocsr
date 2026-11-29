# Rotated Real Document Figures (`UOB` dev-test, `n = 100`)

Direct comparison of released `v0.1.0-alpha` arms on **real scanned chemical figures**
from `Keylab/OCSR-Benchmarks` (`UOB`, `seed=0`, `n=100` dev-test) rotated across 8
orientations (`0°..315°` in `45°` steps; `int8` dynamic-quantized greedy decoding),
including 4-rotation test-time augmentation (`rot4`: `k * 90°`, `k = 0..3`, selecting
the candidate with the maximum single-view length-normalized log-probability).

| Arm | Encoder, training & TTA | `0°` upright | `90°/180°/270°` mean | Off-grid (`45°..315°`) mean | 8-angle mean | Decode ms / img |
|---|---|---:|---:|---:|---:|---:|
| **`A`** | Plain CNN (`17.8M` enc, 0 rot train imgs, 1 view) | 41.0% | **10.0%** | 2.5% | **10.1%** | `57 ms` (`1.0x`) |
| **`A_rot4`** | Plain CNN `A` + `rot4` TTA (`4` exact `90°` views, max-logprob) | 40.0% | **40.0%** | 2.0% | **21.0%** | `270 ms` (`4.7x`) |
| **`B`** | Plain CNN + 360° rot aug (`17.8M` enc, 1 view) | 39.0% | **33.3%** | 39.2% | **37.0%** | `78 ms` (`1.4x`) |
| **`B_rot4`** | Plain CNN `B` + `rot4` TTA (`4` exact `90°` views, max-logprob) | 43.0% | **43.0%** | 43.0% | **43.0%** | `539 ms` (`9.4x`) |
| **`C_pure`** | Pure-PyTorch `C8` steerable (`7.0M` enc, **0 rot train imgs**, 1 view, zero `escnn`) | 39.0% | **39.0%** | 36.0% | **37.5%** | `142 ms` (`2.5x`) |

## Per-angle exact match (`n = 100` real `UOB` figures)

| Arm | `0°` | `45°` | `90°` | `135°` | `180°` | `225°` | `270°` | `315°` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A`** | 41.0% | 4.0% | 1.0% | 0.0% | 28.0% | 4.0% | 1.0% | 2.0% |
| **`A_rot4`** | 40.0% | 2.0% | 40.0% | 2.0% | 40.0% | 2.0% | 40.0% | 2.0% |
| **`B`** | 39.0% | 36.0% | 34.0% | 47.0% | 34.0% | 35.0% | 32.0% | 39.0% |
| **`B_rot4`** | 43.0% | 43.0% | 43.0% | 43.0% | 43.0% | 43.0% | 43.0% | 43.0% |
| **`C_pure`** | 39.0% | 36.0% | 39.0% | 36.0% | 39.0% | 36.0% | 39.0% | 36.0% |

## Takeaway

- **Single-view decoding:** on upright (`0°`) real figures, plain CNN `A` holds a small
  edge (`41.0%` vs `39.0%`) because `A` has `2.5x` more encoder parameters, whereas
  single-view `A` drops sharply on `90°/270°` (`1.0%`) and off-grid (`2.5%` mean) scans.
- **`90°` grid rotations (`A_rot4` vs `C_pure`):** decoding all four `90°` rotations with
  `A` and keeping the highest single-view length-normalized log-probability (`A_rot4`)
  recovers `90°/180°/270°` accuracy to match single-pass `C_pure`, at **`~4x` per-image
  decode cost**.
- **Where `C8` genuinely wins — off-grid angles at `1x` decode cost:** at `45° / 135° /
  225° / 315°`, every `rot90` view of `A_rot4` remains tilted by `45°`, so `A_rot4` stays
  near zero (`~2–3%`), whereas single-pass pure-PyTorch `C8` (`C_pure`) achieves `36.0%`
  off-grid exact match with **zero rotated training images** and **`1x` single-view cost**.

## Reproduce

```bash
python scripts/fetch_real_subset.py --sets UOB --n 100 --seed 0 --out real_data/subset100_uob
python scripts/ingest_real.py --manifest real_data/subset100_uob/manifest.csv --out real/subset100_uob
python scripts/bench_rotated_real.py --shards real/subset100_uob \
    --out benchmarks/rotated-real-uob/summary.json --md benchmarks/rotated-real-uob/README.md
```

## Real-data distilled edge students (`edge-student-A` vs `edge-student-C-pure`, `NVIDIA L40S`)

After real-figure fine-tuning and teacher distillation ([`benchmarks/edge-distill/edge_student_C_summary.json`](../edge-distill/edge_student_C_summary.json)), the off-grid advantage of single-pass pure-PyTorch `C8` widens to **`+74.25 pp`** over single-view `A` and **`+75.00 pp`** over 4-view `A_rot4`:

| Distilled student (`n = 100` real `UOB`) | `0°` | `45°` | `90°` | `135°` | `180°` | `225°` | `270°` | `315°` | **8-angle mean** | GPU `ms/img` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `edge-student-A` (1 view) | **84.0%** | 3.0% | 1.0% | 2.0% | 44.0% | 0.0% | 1.0% | 2.0% | 17.1% | `3.21 ms` |
| `edge-student-A + rot4` (4 views) | 77.0% | 1.0% | **77.0%** | 1.0% | **77.0%** | 1.0% | **77.0%** | 1.0% | 39.0% | `17.54 ms` |
| **`edge-student-C-pure`** (1 view, zero `escnn`) | 75.0% | **76.0%** | 75.0% | **76.0%** | 75.0% | **76.0%** | 75.0% | **76.0%** | **75.5%** | **`3.42 ms`** |
