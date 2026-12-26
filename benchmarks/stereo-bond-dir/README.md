# Wedge/hash bonds → RDKit chirality: oracle study (#157, #164)

Before training a per-bond direction head, this study measures whether "gold wedges + registered 2D atom positions + RDKit `AssignChiralTypesFromBondDirs`" can recover gold CIP labels. A second check measures how large the stereo-only error pool on real figures is. Both are CPU measurements; no model was trained.

## 1. Oracle on `chiral_200` (0°, normal + mirrored drawings) — [`oracle_chiral200.json`](oracle_chiral200.json)

`python scripts/oracle_bond_dirs.py --out benchmarks/stereo-bond-dir/oracle_chiral200.json` renders each of the 200 molecules normally and mirrored, exactly as in `scripts/eval_mirror_pairs.py`. That gives 400 drawings with 622 gold R/S centres. The script copies the drawing's wedges/hashes onto three sets of atom positions, clears every chiral tag, and lets RDKit assign chirality from the bond directions:

| Atom positions | Gold R/S centres recovered | Drawings with all centres right | Full stereo SMILES equal | Reflected |
|---|---:|---:|---:|---:|
| Drawing's own coordinates (control) | **100.00%** (622/622) | 100.00% | 100.00% | 0.00% |
| `register_mol_2d_to_image` (before #164 `_radial_rms` fix) | 77.65% (483/622) | 75.75% | 75.75% | 20.75% |
| `register_mol_2d_to_image` (after #164 `_radial_rms` fix) | **99.68%** (620/622) | **99.50%** | **99.50%** | **0.50%** |
| `registered_rc` (render-and-compare reflection resolution, #164) | **99.68%** (620/622) | **99.50%** | **99.50%** | **0.50%** |

Investigation of #164 uncovered a `sqrt(2)` scale mismatch in `ouroboros/decode/stereo_align.py`: the source skeleton RMS used per-coordinate `sqrt(mean(pts**2))` while the image moments `_moments_2d` used radial `sqrt(E[dx^2 + dy^2])`, starting every registration ~41% too large (beyond the `±10%` scale search). Replacing it with `_radial_rms` dropped the reflection rate from `20.75%` to `0.50%` (2 of 400 drawings, both `zinc_test_111`, normal and mirror) and raised centre recovery from `77.65%` to `99.68%` (620/622), with `0` non-reflected failures.

The `registered_rc` arm (`resolve_registration_reflection` / `registered_coordinates_rc` in `ouroboros/decode/bond_direction.py`) renders the registered layout and its principal-axis reflections without wedges at the fitted pixel scale and picks the highest Gaussian-smoothed shifted normalized cross-correlation against the input ink. On `chiral_200` it preserves the `99.68%` recovery (`rc_fixed=0`, `rc_broke=0`, `rc_flip_rate=0.0`) and provides a direct guard against O(2) reflection ambiguity on near-symmetric skeletons.

## 2. Stereo-only error pool (`v2 A` greedy, CPU) — [`../rgroup-audit/v2A_greedy_audit.json`](../rgroup-audit/v2A_greedy_audit.json)

| Set | `has_stereo` n | Exact | Failures | Stereo-only failures (constitution right) | Share of failures | Max gain of a stereo-only fix |
|---|---:|---:|---:|---:|---:|---:|
| `PMC val` | 259 | 29 | 230 | 26 | **11.3%** | +10.0 pts |
| `subset100` | 49 | 8 | 41 | 3 | **7.3%** | +6.1 pts |

## Status against the criteria

1. Registration oracle (#164): **passed** — `registered` and `registered_rc` both reach `99.68%` centre recovery (`≥ 90%` bar) and `0.50%` reflection rate (`≤ 5%` bar) on `chiral_200`.
2. Stereo-only share (#157): `11.3%` of `PMC val` `has_stereo` failures remains under one third, so training a dedicated head still has a bounded ceiling on `PMC val`.

Code paths:

- `ouroboros/decode/stereo_align.py`: `_radial_rms` and `register_mol_2d_to_image`.
- `ouroboros/decode/bond_direction.py`: bond classes from MolBlock wedges, token-level targets, RDKit assignment, `render_registered`, `resolve_registration_reflection`, `registered_coordinates_rc`, and the `bond_dir` decode mode.
- `ouroboros/encoder/bond_dir_head.py`: `BondDirectionHead` and `generate_with_bond_dirs`.
