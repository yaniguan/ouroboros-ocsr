# PMC val (963 images): student_A_greedy

| subset | n | exact | exact 95% CI | exact (no stereo) | InChIKey | valid | mean Tanimoto | Tanimoto@1.0 |
|---|---|---|---|---|---|---|---|---|
| **ALL** | 963 | 40.29% | [37.18%, 43.41%] | 43.61% | 42.26% | 86.50% | 0.6542 | 44.86% |
| PMC | 963 | 40.29% | [37.18%, 43.41%] | 43.61% | 42.26% | 86.50% | 0.6542 | 44.86% |
| has_stereo | 259 | 11.20% | [7.71%, 15.06%] | 22.78% | 11.97% | 83.78% | 0.5427 | 23.94% |
| no_stereo | 704 | 50.99% | [47.44%, 54.40%] | 51.28% | 53.41% | 87.50% | 0.6952 | 52.56% |

Rows: 963; scored: 963; excluded because the gold SMILES does not standardize: 0.
Tautomer-only InChIKey matches (InChIKey equal, strict canonical SMILES different): 19 (ids: `PMC12576888_d5ra07095c-f4_5_validation-00000-of-00001_67`, `PMC13448966_d6ra04966d-u2_9_validation-00000-of-00001_1106`, `PMC12576888_d5ra07095c-f4_2_validation-00000-of-00001_64`, `PMC12576888_d5ra07095c-f4_0_validation-00000-of-00001_63`, `PMC12576888_d5ra07095c-f5_6_validation-00000-of-00001_76`, `PMC12576888_d5ra07095c-f5_0_validation-00000-of-00001_71`, `PMC13026987_ijms-27-02725-g003_3_validation-00000-of-00001_318`, `PMC12576888_d5ra07095c-f7_0_validation-00000-of-00001_85`, `PMC12576888_d5ra07095c-f5_2_validation-00000-of-00001_72`, `PMC12576888_d5ra07095c-f6_0_validation-00000-of-00001_79`, `PMC13213577_d6ra01165a-f2_0_validation-00000-of-00001_888`, `PMC12576888_d5ra07095c-f5_7_validation-00000-of-00001_77`, `PMC12576888_d5ra07095c-f4_6_validation-00000-of-00001_68`, `PMC13448966_d6ra04966d-u3_1_validation-00000-of-00001_1107`, `PMC13448966_d6ra04966d-u2_2_validation-00000-of-00001_1099`, `PMC13448966_d6ra04966d-s2_0_validation-00000-of-00001_1091`, `PMC12576888_d5ra07095c-f4_4_validation-00000-of-00001_66`, `PMC13448966_d6ra04966d-u2_15_validation-00000-of-00001_1098`, `PMC13448966_d6ra04966d-u2_11_validation-00000-of-00001_1094`).
CI: percentile bootstrap over items, 1000 resamples.

Metrics:

- `exact`: canonical SMILES equal after standardization, full stereochemistry
- `exact_flat`: canonical SMILES equal with all stereo removed (stereo-agnostic)
- `inchikey`: standard InChIKeys equal (stereo layers kept; tautomers may match)
- `valid`: prediction parses and standardizes in RDKit (blank = invalid)
- `tanimoto`: mean Morgan r=2 2048-bit Tanimoto, chirality ignored, 0 for invalid
- `tanimoto_1`: fraction with Tanimoto 1.0 (an enantiomer or stereo error still counts)

## MolScribe Protocol Parity (`arXiv:2205.14311`: tetrahedral kept, `E/Z` stripped, R-groups -> `*`)

| subset | n | MolScribe exact | 95% CI | MolScribe flat | valid | mean Tanimoto |
|---|---|---|---|---|---|---|
| **ALL** | 963 | 40.71% | [37.69%, 43.82%] | 43.93% | 86.50% | 0.6542 |
| PMC | 963 | 40.71% | [37.69%, 43.82%] | 43.93% | 86.50% | 0.6542 |
| has_stereo | 259 | 12.36% | [8.49%, 16.60%] | 22.78% | 83.78% | 0.5427 |
| no_stereo | 704 | 51.14% | [47.59%, 54.55%] | 51.70% | 87.50% | 0.6952 |

_Scoring parity with arXiv:2608.09100 is unverified._
