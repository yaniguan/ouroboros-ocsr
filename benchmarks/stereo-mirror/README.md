# Stereo Mirror-Pair Consistency (`n = 200` chiral test molecules)

Tests whether OCSR checkpoints read 2D wedge/hash bond direction on enantiomer pairs. Each of `200` chiral molecules from the molecule-disjoint ZINC250k synthetic `test` split (`benchmarks/stereo-mirror/chiral_200.tsv`, zero train/val overlap) is rendered normally and mirrored (`render(..., mirror=True)`, reflecting `x -> -x` while keeping wedge/hash flags so every tetrahedral center inverts to the true enantiomer) at `0°` and `90°`.

## 1. Released `v0.1.0-alpha` vs `v3` Mirror-Pair + `SpatialStereoHead` Fine-Tune

| Model | Angle | Exact / 400 drawings | Drawing conn. | Both-pair conn. (`K / 200`) | Mirror consistency (`n / K`) | Both exact (`n / K`) | Collapse same label (`n / K`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`A` (`v0.1.0-alpha`)** | `0°` | 31.5% (`126/400`) | 83.2% (`333/400`) | 78.5% (`157/200`) | **7.6%** (`12/157`) | 5.1% (`8/157`) | **81.5%** (`128/157`) |
| **`A` (`v0.1.0-alpha`)** | `90°` | 0.2% (`1/400`) | 4.8% (`19/400`) | 3.0% (`6/200`) | **0.0%** (`0/6`) | 0.0% (`0/6`) | **100.0%** (`6/6`) |
| **`B` (`v0.1.0-alpha`)** | `0°` | 27.5% (`110/400`) | 74.2% (`297/400`) | 68.5% (`137/200`) | **5.8%** (`8/137`) | 2.2% (`3/137`) | **83.2%** (`114/137`) |
| **`B` (`v0.1.0-alpha`)** | `90°` | 29.2% (`117/400`) | 76.2% (`305/400`) | 71.0% (`142/200`) | **4.9%** (`7/142`) | 2.1% (`3/142`) | **87.3%** (`124/142`) |
| **`C_pure` (`v0.1.0-alpha`)** | `0°` | 29.5% (`118/400`) | 78.8% (`315/400`) | 72.5% (`145/200`) | **9.7%** (`14/145`) | 4.8% (`7/145`) | **76.5%** (`111/145`) |
| **`C_pure` (`v0.1.0-alpha`)** | `90°` | 29.5% (`118/400`) | 78.8% (`315/400`) | 72.5% (`145/200`) | **9.7%** (`14/145`) | 4.8% (`7/145`) | **76.5%** (`111/145`) |
| **`v3-stereo-A` (`SpatialStereoHead` CIP-aligned)** | `0°` | **32.5%** (`130/400`) | **84.5%** (`338/400`) | 78.5% (`157/200`) | **12.7%** (`20/157`) | **5.7%** (`9/157`) | **77.1%** (`121/157`) |
| **`v3-stereo-C-pure` (`SpatialStereoHead` CIP-aligned)** | `0°` | 29.2% (`117/400`) | 76.8% (`307/400`) | 67.5% (`135/200`) | **19.3%** (`26/135`) | **8.9%** (`12/135`) | **69.6%** (`94/135`) |
| **`v3-stereo-C-pure` (`SpatialStereoHead` CIP-aligned)** | `90°` | 29.2% (`117/400`) | 76.8% (`307/400`) | 67.5% (`135/200`) | **19.3%** (`26/135`) | **8.9%** (`12/135`) | **69.6%** (`94/135`) |

## 2. What `v3` (`--mirror-pairs` + `SpatialStereoHead` + `max_len=384`) improved — and why chirality remains hard

Full receipts in [`v3_stereo_finetune.json`](v3_stereo_finetune.json):

- **2D `(R)/(S)` spatial heatmap learning works:** supervising `SpatialStereoHead(feedback=True)` on `24,714` mirror-paired synthetic depictions (`8,716` inverted enantiomers) + `PMC train` reduced held-out `stereo_probe_loss` from `0.171 -> 0.112` and raised held-out 2D `(R)/(S)` peak hit rate (`stereo_probe_hit`) from **`38.7% -> 70.0%`** on `Arm A` and **`43.1% -> 68.9%` (peak `71.6%`)** on `Arm C`.
- **Longer `max_len=384` lifts patent & real-figure accuracy:** `v3` `A + C` (`beam=5 + pad TTA`) reached **`44.65%`** on `PMC val` (vs `44.55%` in `v2`) and **`54.36%`** on `subset100` (vs `54.03%` in `v2`), with `Arm C` greedy `USPTO` patent exact match rising **`18.37% -> 23.47%` (`+5.10 pp`)** and `PMC val` `has_stereo` rising `9.27% -> 10.81%` (`frozen-test-v2` kept untouched per `DATA.md`).
- **Why raw greedy SMILES still collapses without explicit CIP alignment:** SMILES `@`/`@@` tokens encode permutation parity along the **1D canonical graph-traversal order**, not local 2D `(R)`/`(S)` directly. Reconciling decoded net CIP `(R) - (S)` counts against `SpatialStereoHead`'s `C4`-invariant `(R)/(S)` peaks (`ouroboros/decode/stereo_align.py`, `--align-stereo`) nearly doubles `Arm C-pure` mirror consistency (`9.7% -> 19.3%`) and `both_exact` (`4.8% -> 8.9%`) identically at `0°` and `90°`, while still remaining below the `38.1%` stereoisomer chance ceiling on multi-center molecules. Full graph-based atom-level stereo assignment remains the clearest next architectural step beyond autoregressive SMILES strings.

## Chance Baseline (Uniform Random Stereoisomer Assignment Given Connectivity)

Across all `200` chiral molecules (mean `1 / M_i` over RDKit-enumerated tetrahedral stereoisomers):
- Per-drawing exact match given connectivity: **`38.2%`**
- Pair mirror consistency (`pred_mirror == mirror(pred_normal)`): **`38.1%`**
- Pair both-exact rate: **`16.8%`**
- Pair same-label collapse rate: **`38.2%`**

## Reproduce

```bash
python -m ouroboros.weights fetch --arm A
python -m ouroboros.weights fetch --arm B
python -m ouroboros.weights fetch --arm C --pure-torch
python scripts/eval_mirror_pairs.py --ckpt all --n 200 \
    --out benchmarks/stereo-mirror/summary.json
python scripts/eval_mirror_pairs.py --ckpt checkpoints/finetune-v3-stereo-C-last-pure.pt \
    --align-stereo --n 200
```
