# PMC val (963 images): baseline_A_greedy

| subset | n | exact | exact 95% CI | exact (no stereo) | InChIKey | valid | mean Tanimoto | Tanimoto@1.0 |
|---|---|---|---|---|---|---|---|---|
| **ALL** | 963 | 40.08% | [37.18%, 43.09%] | 43.09% | 42.16% | 84.53% | 0.6444 | 43.93% |
| PMC | 963 | 40.08% | [37.18%, 43.09%] | 43.09% | 42.16% | 84.53% | 0.6444 | 43.93% |
| has_stereo | 259 | 11.20% | [7.72%, 15.06%] | 21.24% | 11.97% | 80.31% | 0.5233 | 22.39% |
| no_stereo | 704 | 50.71% | [47.16%, 54.12%] | 51.14% | 53.27% | 86.08% | 0.6890 | 51.85% |

Rows: 963; scored: 963; excluded because the gold SMILES does not standardize: 0.
Tautomer-only InChIKey matches (InChIKey equal, strict canonical SMILES different): 20 (ids: `PMC12576888_d5ra07095c-f4_5_validation-00000-of-00001_67`, `PMC13448966_d6ra04966d-u2_9_validation-00000-of-00001_1106`, `PMC12576888_d5ra07095c-f4_2_validation-00000-of-00001_64`, `PMC13448966_d6ra04966d-u2_6_validation-00000-of-00001_1103`, `PMC12576888_d5ra07095c-f4_0_validation-00000-of-00001_63`, `PMC12576888_d5ra07095c-f5_6_validation-00000-of-00001_76`, `PMC12576888_d5ra07095c-f5_0_validation-00000-of-00001_71`, `PMC13026987_ijms-27-02725-g003_3_validation-00000-of-00001_318`, `PMC12576888_d5ra07095c-f7_0_validation-00000-of-00001_85`, `PMC12576888_d5ra07095c-f5_2_validation-00000-of-00001_72`, `PMC12576888_d5ra07095c-f6_0_validation-00000-of-00001_79`, `PMC13213577_d6ra01165a-f2_0_validation-00000-of-00001_888`, `PMC12576888_d5ra07095c-f5_7_validation-00000-of-00001_77`, `PMC12576888_d5ra07095c-f4_6_validation-00000-of-00001_68`, `PMC13448966_d6ra04966d-u3_1_validation-00000-of-00001_1107`, `PMC13448966_d6ra04966d-u2_2_validation-00000-of-00001_1099`, `PMC12576888_d5ra07095c-f4_4_validation-00000-of-00001_66`, `PMC13448966_d6ra04966d-u2_15_validation-00000-of-00001_1098`, `PMC12576888_d5ra07095c-u1_1_validation-00000-of-00001_92`, `PMC13448966_d6ra04966d-u2_11_validation-00000-of-00001_1094`).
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
| **ALL** | 963 | 40.39% | [37.49%, 43.51%] | 43.20% | 84.53% | 0.6444 |
| PMC | 963 | 40.39% | [37.49%, 43.51%] | 43.20% | 84.53% | 0.6444 |
| has_stereo | 259 | 11.97% | [8.11%, 16.22%] | 21.24% | 80.31% | 0.5233 |
| no_stereo | 704 | 50.85% | [47.30%, 54.40%] | 51.28% | 86.08% | 0.6890 |

_Scoring parity with arXiv:2608.09100 is unverified._
