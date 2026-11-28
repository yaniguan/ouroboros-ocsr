# PMC val (963 images): teacher_AC_beam5_ttapad

| subset | n | exact | exact 95% CI | exact (no stereo) | InChIKey | valid | mean Tanimoto | Tanimoto@1.0 |
|---|---|---|---|---|---|---|---|---|
| **ALL** | 963 | 44.55% | [41.43%, 47.66%] | 48.81% | 46.83% | 99.17% | 0.7436 | 49.74% |
| PMC | 963 | 44.55% | [41.43%, 47.66%] | 48.81% | 46.83% | 99.17% | 0.7436 | 49.74% |
| has_stereo | 259 | 13.51% | [9.27%, 17.77%] | 28.57% | 14.29% | 98.84% | 0.6557 | 29.73% |
| no_stereo | 704 | 55.97% | [52.41%, 59.38%] | 56.25% | 58.81% | 99.29% | 0.7760 | 57.10% |

Rows: 963; scored: 963; excluded because the gold SMILES does not standardize: 0.
Tautomer-only InChIKey matches (InChIKey equal, strict canonical SMILES different): 22 (ids: `PMC12576888_d5ra07095c-f4_5_validation-00000-of-00001_67`, `PMC12576888_d5ra07095c-f4_2_validation-00000-of-00001_64`, `PMC12576888_d5ra07095c-ga_2_validation-00000-of-00001_89`, `PMC12576888_d5ra07095c-f4_0_validation-00000-of-00001_63`, `PMC12576888_d5ra07095c-f5_6_validation-00000-of-00001_76`, `PMC12576888_d5ra07095c-f5_0_validation-00000-of-00001_71`, `PMC13448966_d6ra04966d-u4_10_validation-00000-of-00001_1110`, `PMC13026987_ijms-27-02725-g003_3_validation-00000-of-00001_318`, `PMC12576888_d5ra07095c-f7_0_validation-00000-of-00001_85`, `PMC13026987_ijms-27-02725-g005_4_validation-00000-of-00001_321`, `PMC13026987_ijms-27-02725-g004_2_validation-00000-of-00001_319`, `PMC12576888_d5ra07095c-f5_2_validation-00000-of-00001_72`, `PMC12576888_d5ra07095c-f6_0_validation-00000-of-00001_79`, `PMC13213577_d6ra01165a-f2_0_validation-00000-of-00001_888`, `PMC12576888_d5ra07095c-f5_7_validation-00000-of-00001_77`, `PMC12576888_d5ra07095c-f4_6_validation-00000-of-00001_68`, `PMC13448966_d6ra04966d-u3_1_validation-00000-of-00001_1107`, `PMC13100712_d5ra09370h-f1_0_validation-00000-of-00001_482`, `PMC13448966_d6ra04966d-s2_0_validation-00000-of-00001_1091`, `PMC12576888_d5ra07095c-f4_4_validation-00000-of-00001_66`, `PMC13448966_d6ra04966d-u2_15_validation-00000-of-00001_1098`, `PMC12576888_d5ra07095c-u1_1_validation-00000-of-00001_92`).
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
| **ALL** | 963 | 45.07% | [41.95%, 48.08%] | 49.12% | 99.17% | 0.7438 |
| PMC | 963 | 45.07% | [41.95%, 48.08%] | 49.12% | 99.17% | 0.7438 |
| has_stereo | 259 | 14.67% | [10.42%, 19.31%] | 28.57% | 98.84% | 0.6557 |
| no_stereo | 704 | 56.25% | [52.70%, 59.66%] | 56.68% | 99.29% | 0.7762 |

_Scoring parity with arXiv:2608.09100 is unverified._
