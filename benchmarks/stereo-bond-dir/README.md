# Wedge/hash bonds → RDKit chirality: oracle study (#157)

Before training a per-bond direction head, this study measures whether "gold wedges + registered 2D atom positions + RDKit `AssignChiralTypesFromBondDirs`" can recover gold CIP labels. A second check measures how large the stereo-only error pool on real figures is. Both are CPU measurements; no model was trained.

## 1. Oracle on `chiral_200` (0°, normal + mirrored drawings) — [`oracle_chiral200.json`](oracle_chiral200.json)

`python scripts/oracle_bond_dirs.py --out benchmarks/stereo-bond-dir/oracle_chiral200.json` renders each of the 200 molecules normally and mirrored, exactly as in `scripts/eval_mirror_pairs.py`. That gives 400 drawings with 622 gold R/S centres. The script copies the drawing's wedges/hashes onto two sets of atom positions, clears every chiral tag, and lets RDKit assign chirality from the bond directions:

| Atom positions | Gold R/S centres recovered | Drawings with all centres right | Full stereo SMILES equal |
|---|---:|---:|---:|
| Drawing's own coordinates (control) | **100.00%** (622/622) | 100.00% | 100.00% |
| `register_mol_2d_to_image` of the gold graph | **77.65%** | 75.75% | 75.75% |

The registration picked a reflected layout for **20.75%** of drawings (orthogonal Procrustes vs. the drawn layout). The results are 20.5% for normal and 21.0% for mirrored drawings, with centre recovery of 77.81% and 77.49% respectively. A reflected layout inverts every wedge-derived centre, which accounts for most of the shortfall.

## 2. Stereo-only error pool (`v2 A` greedy, CPU) — [`../rgroup-audit/v2A_greedy_audit.json`](../rgroup-audit/v2A_greedy_audit.json)

| Set | `has_stereo` n | Exact | Failures | Stereo-only failures (constitution right) | Share of failures | Max gain of a stereo-only fix |
|---|---:|---:|---:|---:|---:|---:|
| `PMC val` | 259 | 29 | 230 | 26 | **11.3%** | +10.0 pts |
| `subset100` | 49 | 8 | 41 | 3 | **7.3%** | +6.1 pts |

## Verdict against the issue's kill criteria

Both kill conditions are met:

1. Registered layout plus gold wedges recovers `77.65%` of gold centres, under the `90%` bar.
2. Stereo-only errors are `11.3%` of `PMC val` `has_stereo` failures, under one third.

The planned one-day head training and comparison with `token_cip_fusion` was therefore not run.

The code path is in place so the study can be repeated once registration improves:

- `ouroboros/decode/bond_direction.py`: bond classes from MolBlock wedges, token-level targets, RDKit assignment, and the `bond_dir` decode mode.
- `ouroboros/encoder/bond_dir_head.py`: `BondDirectionHead` and `generate_with_bond_dirs`.

The measured bottleneck is the reflection choice of the O(2) registration, so predicting atom coordinates directly (MolScribe-style) would be the next thing to try.
