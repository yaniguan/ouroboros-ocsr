# Stereo Mirror-Pair Consistency (`n = 200` chiral test molecules)

Tests whether released `v0.1.0-alpha` checkpoints read 2D wedge/hash bond direction at
all. Each of `200` chiral molecules from the molecule-disjoint ZINC250k synthetic
`test` split (`benchmarks/stereo-mirror/chiral_200.tsv`, zero train/val overlap) is
rendered normally and mirrored (`render(..., mirror=True)`, which reflects `x -> -x`
while keeping wedge/hash flags so every tetrahedral center inverts to the true
enantiomer) at `0°` and `90°`.

| Arm | Angle | Exact / 400 drawings | Drawing conn. | Both-pair conn. (`K / 200`) | Mirror consistency (`n / K`) | Both exact (`n / K`) | Collapse same label (`n / K`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`A`** | `0°` | 31.5% (`126/400`) | 83.2% (`333/400`) | 78.5% (`157/200`) | **7.6%** (`12/157`) | 5.1% (`8/157`) | **81.5%** (`128/157`) |
| **`A`** | `90°` | 0.2% (`1/400`) | 4.8% (`19/400`) | 3.0% (`6/200`) | **0.0%** (`0/6`) | 0.0% (`0/6`) | **100.0%** (`6/6`) |
| **`B`** | `0°` | 27.5% (`110/400`) | 74.2% (`297/400`) | 68.5% (`137/200`) | **5.8%** (`8/137`) | 2.2% (`3/137`) | **83.2%** (`114/137`) |
| **`B`** | `90°` | 29.2% (`117/400`) | 76.2% (`305/400`) | 71.0% (`142/200`) | **4.9%** (`7/142`) | 2.1% (`3/142`) | **87.3%** (`124/142`) |
| **`C_pure`** | `0°` | 29.5% (`118/400`) | 78.8% (`315/400`) | 72.5% (`145/200`) | **9.7%** (`14/145`) | 4.8% (`7/145`) | **76.5%** (`111/145`) |
| **`C_pure`** | `90°` | 29.5% (`118/400`) | 78.8% (`315/400`) | 72.5% (`145/200`) | **9.7%** (`14/145`) | 4.8% (`7/145`) | **76.5%** (`111/145`) |

## Chance Baseline (Uniform Random Stereoisomer Assignment Given Connectivity)

Across all `200` chiral molecules (mean `1 / M_i` over RDKit-enumerated
tetrahedral stereoisomers):
- Per-drawing exact match given connectivity: **`38.2%`**
- Pair mirror consistency (`pred_mirror == mirror(pred_normal)`): **`38.1%`**
- Pair both-exact rate: **`16.8%`**
- Pair same-label collapse rate: **`38.2%`**

## Interpretation

- A model that genuinely reads wedge/hash orientation has high **mirror consistency**
  (approaching `100%`) and near-zero **collapse rate**.
- A model that ignores visual wedges and emits its memorized training-prior stereoisomer
  for a given molecular graph outputs the **identical** label on both normal and mirrored
  drawings (`collapse_rate -> 100%`, `mirror_consistency -> 0%`, while single-drawing
  exact match given connectivity still hovers near the `~40%` stereoisomer chance rate!).

## Reproduce

```bash
python -m ouroboros.weights fetch --arm A
python -m ouroboros.weights fetch --arm B
python -m ouroboros.weights fetch --arm C --pure-torch
python scripts/eval_mirror_pairs.py --ckpt all --n 200 \
    --out benchmarks/stereo-mirror/summary.json \
    --md benchmarks/stereo-mirror/README.md
```
