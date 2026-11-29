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
| **`v3-stereo-A` + `bipartite` (`v4` Part A, fp32)** | `0°` | 28.0% (`112/400`) | 81.8% (`327/400`) | 74.0% (`148/200`) | **41.2%** (`61/148`) | **16.2%** (`24/148`) | **50.0%** (`74/148`) |
| **`v3-stereo-C-pure` + `bipartite` (`v4` Part A, fp32)** | `0°` | 28.7% (`115/400`) | 77.2% (`309/400`) | 68.0% (`136/200`) | **26.5%** (`36/136`) | **11.0%** (`15/136`) | **64.7%** (`88/136`) |
| **`v3-stereo-C-pure` + `bipartite` (`v4` Part A, fp32)** | `90°` | 28.7% (`115/400`) | 77.2% (`309/400`) | 68.0% (`136/200`) | **26.5%** (`36/136`) | **11.0%** (`15/136`) | **64.7%** (`88/136`) |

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
python scripts/eval_mirror_pairs.py --ckpt checkpoints/ouroboros-v3-stereo-A.pt \
    --align-stereo-mode bipartite --n 200
python scripts/eval_mirror_pairs.py --ckpt checkpoints/ouroboros-v3-stereo-C-pure.pt \
    --align-stereo-mode bipartite --n 200
```

## 3. Wave 8 `v4` Atom-Level Multi-Center Stereo Assignment (`bipartite` + `TokenAtomCIPHead`)

Full fp32 receipts on released `v0.2.0` `stereo-v3` checkpoints in [`v4_part_a_bipartite_eval.json`](v4_part_a_bipartite_eval.json):

- **Spatial 2D graph-to-heatmap bipartite registration (`align_mode="bipartite"`, zero retraining):** registering RDKit 2D heavy-atom + bond skeletons onto image ink over `O(2)` and matching `K` stereocenters to sub-cell `(R)/(S)` peaks via Hungarian assignment lifts `v3-stereo-A` (`0°`, fp32) mirror consistency **`10.8% -> 19.6% (net_count) -> 41.2% (bipartite)`** (surpassing the `38.1%` stereoisomer chance ceiling) and `both_exact` **`4.7% -> 10.1% -> 16.2%`**, with multi-center (`K >= 2`) mirror consistency jumping **`0.0% -> 6.3% -> 30.2%`** (`19/63`) and zero-net-CIP (`n_R == n_S`, e.g. `(2R,3S)` vs `(2S,3R)`) `both_exact` rising **`0.0% (0/21) -> 19.1% (4/21)`** (`33.3%` mirror consistency).
- **Exact `C_4` invariance preserved on `v3-stereo-C-pure`:** `bipartite` lifts `v3-stereo-C-pure` mirror consistency **`11.8% -> 18.4% (net_count) -> 26.5% (bipartite, 36/136)`** and `both_exact` **`7.3% -> 8.1% -> 11.0% (15/136)`** identically at `0°` and `90°`.
- **Per-token CIP supervision (`TokenAtomCIPHead`, `align_mode="token_cip_fusion"`):** `ouroboros/encoder/atom_cip_head.py` predicts rotation-invariant, mirror-inverting per-token CIP `(none, R, S)` logits via achiral-bucket queries cross-attending to 2D spatial + `SpatialStereoHead` features (`scripts/train_atom_cip_v4_gpu.py`).
