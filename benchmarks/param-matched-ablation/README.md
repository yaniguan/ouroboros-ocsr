# Parameter-Matched 3-Seed Symmetry & Chirality Benchmark (`Arms A, B, C, C+, D`)

Controlled 15-run comparison (`5` encoder arms x `3` random seeds `0, 1, 2`) resolving two open questions from `v0.1.0-alpha`:

1. **Fair parameter budget:** in `v0.1.0-alpha`, `Arm C` had `2.5x` fewer encoder parameters than `Arms A & B` (`7.0M` vs `17.8M`), leaving open whether `C`'s slight upright `0°` deficit came from equivariance or simply smaller capacity. Here all five encoders are matched within **`2.1%`** (`17.81M` to `18.19M` trainable encoder parameters) with the identical `25.36M` 6-layer Transformer decoder and `0.66M` `SpatialStereoHead(feedback=True)`.
2. **Multi-seed variance & continuous off-grid augmentation (`C+`) vs lifted group self-attention (`D`):** every arm is trained from scratch for `6,000` steps (`batch_size=32`, `lr=3e-4`) on the same `36,342` mirror-paired `ZINC250k` depictions (`--mirror-pairs`, `0` connectivity-block overlap with all synthetic and real evaluation sets) on UCLA Hoffman2 GPUs (`RTX PRO 6000 Blackwell`, `A100`, `RTX A6000`, `L40S`).

## 1. Architecture & parameter parity

| Arm | Encoder architecture | `360°` rot aug | Trainable encoder | Total trainable | Pure-PyTorch inference total |
|---|---|---|---:|---:|---:|
| **`A`** | Plain ResNet CNN + 2D pos + Transformer mixer | No | `17.81M` (`17,812,416`) | `43.83M` | `43.83M` |
| **`B`** | Same plain CNN as `A` | Yes (`0°–360°`) | `17.81M` (`17,812,416`) | `43.83M` | `43.83M` |
| **`C`** | `C8` steerable CNN + `OrbitStatsPool(max_mean_l2)` + spatial mixer | No | `18.02M` (`18,017,640`, `+1.2%`) | `44.03M` | `40.17M` (zero `escnn`) |
| **`C+`** | Same `C8` steerable CNN as `C` | Yes (`0°–360°`) | `18.02M` (`18,017,640`, `+1.2%`) | `44.03M` | `40.17M` (zero `escnn`) |
| **`D`** | `C8` steerable CNN + lifted `C8` group self-attention (`EquivAttentionEncoder`) | No | `18.19M` (`18,187,128`, `+2.1%`) | `44.20M` | `41.58M` (zero `escnn`) |

## 2. Synthetic 24-angle sweep & zero-shot rotated real `UOB` (`mean ± std` across 3 seeds)

| Arm | Synth `0°` upright | Synth `90°` grid | Synth off-grid (`15°..345°`) | **Synth 24-angle mean** | **Zero-shot real `UOB` `0°`** | **Zero-shot real `UOB` 8-angle mean** |
|---|---:|---:|---:|---:|---:|---:|
| **`A`** | 37.5% ± 1.6% | 17.7% ± 1.1% | 11.6% ± 0.3% | **12.6% ± 0.3%** | 34.7% ± 2.5% | **9.1% ± 0.3%** |
| **`B`** | 29.9% ± 0.8% | 28.5% ± 1.0% | 30.8% ± 0.9% | **30.4% ± 0.9%** | 30.0% ± 1.0% | **30.6% ± 2.3%** |
| **`C`** | **45.9% ± 1.4%** | **45.9% ± 1.4%** | 43.5% ± 0.8% | **43.9% ± 0.9%** | **42.3% ± 1.1%** | **40.6% ± 1.3%** |
| **`C+`** | **46.2% ± 1.8%** | **46.2% ± 1.8%** | **46.2% ± 0.6%** | **46.2% ± 0.8%** | 39.0% ± 3.6% | **39.0% ± 4.0%** |
| **`D`** | 43.4% ± 1.9% | 43.4% ± 1.9% | 42.0% ± 0.7% | **42.3% ± 0.8%** | 37.3% ± 3.1% | **36.2% ± 1.2%** |

## 3. Chiral mirror-pair consistency (`n = 200` enantiomer pairs, `0°` & `90°`)

| Arm | Raw greedy mirror consistency (`0°`) | `SpatialStereoHead` CIP-aligned (`0°`) | `SpatialStereoHead` CIP-aligned (`90°`) |
|---|---:|---:|---:|
| **`A`** | 6.7% ± 1.3% | **11.2% ± 2.5%** | Collapses (`1–3 / 200` right-conn. pairs) |
| **`B`** | 4.7% ± 0.7% | **9.1% ± 2.1%** | 11.8% ± 4.9% |
| **`C`** | 7.8% ± 1.6% | **8.4% ± 0.7%** | **8.4% ± 0.7%** (exact `C4`) |
| **`C+`** | 7.9% ± 2.4% | **9.7% ± 1.4%** | **9.7% ± 1.4%** (exact `C4`) |
| **`D`** | 6.2% ± 1.3% | **9.0% ± 1.2%** | **9.0% ± 1.2%** (exact `C4`) |

## Key takeaways

1. **`C8` equivariance beats plain CNNs even at `0°` when parameter-matched:** `Arm C` beats `Arm A` at upright `0°` by **`+8.4 pp`** on synthetic drawings (`45.9%` vs `37.5%`) and **`+7.7 pp`** zero-shot on real scanned `UOB` figures (`42.3%` vs `34.7%`), because `C8` weight sharing pools bond/ring statistics across all 8 angular orientations inside upright depictions too.
2. **Data augmentation on a plain CNN (`Arm B`) pays a steep capacity tax:** forcing a non-equivariant `17.81M` CNN to memorize `360°` rotations drops `0°` accuracy by **`-7.6 pp`** (`37.5% -> 29.9%`) and plateaus at **`30.4%`** across 24 angles — **`13.5 pp` behind `Arm C` (`43.9%`)** and **`15.8 pp` behind `Arm C+` (`46.2%`)**.
3. **Continuous `SO(2)` augmentation on top of `C8` (`Arm C+`) closes the inter-spoke gap with zero upright tax:** `Arm C+` keeps `0°` accuracy at **`46.2%`** while lifting off-grid accuracy from `43.5%` (`C`) to **`46.3%`** (`46.2% ± 0.8%` 24-angle mean, zero off-grid drop).
4. **Lifted `C8` group self-attention (`Arm D`) also strongly outperforms `A` and `B`:** `Arm D` reaches **`42.3% ± 0.8%`** across 24 synthetic angles and **`36.2% ± 1.2%`** zero-shot across 8 rotated real `UOB` angles with zero rotated training images, trailing multi-scale `OrbitStatsPool` + spatial-mixer `Arm C` by `1.6 pp`.
5. **1D SMILES `@`/`@@` parity bottleneck vs 2D `SpatialStereoHead` CIP alignment:** even when trained 100% from scratch on balanced mirror pairs (`stereo_loss -> 0.083`), autoregressive SMILES decoding remains limited on enantiomers (`~5–9%` mirror consistency) because `@`/`@@` depends on global canonical graph-traversal atom numbering rather than local `(R)/(S)` geometry alone. Reconciling decoded net CIP counts with `SpatialStereoHead` (`align_stereo=True`) lifts mirror consistency across all arms while preserving exact `0° == 90°` `C4` invariance on `C`, `C+`, and `D`.
