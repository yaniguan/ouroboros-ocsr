# MolScribe (swin_base_char_aux_1m) on subset100 dev-test

| subset | n | exact | exact 95% CI | exact (no stereo) | InChIKey | valid | mean Tanimoto | Tanimoto@1.0 |
|---|---|---|---|---|---|---|---|---|
| **ALL** | 298 | 80.87% | [76.17%, 85.23%] | 82.21% | 83.56% | 98.66% | 0.9312 | 86.91% |
| ACS | 100 | 60.00% | [51.00%, 69.00%] | 61.00% | 57.00% | 96.00% | 0.8648 | 75.00% |
| UOB | 100 | 88.00% | [81.00%, 94.00%] | 88.00% | 99.00% | 100.00% | 0.9339 | 88.00% |
| USPTO | 98 | 94.90% | [89.80%, 98.98%] | 97.96% | 94.90% | 100.00% | 0.9963 | 97.96% |
| has_stereo | 49 | 65.31% | [53.06%, 77.55%] | 71.43% | 65.31% | 97.96% | 0.9282 | 85.71% |
| no_stereo | 249 | 83.94% | [79.12%, 88.35%] | 84.34% | 87.15% | 98.80% | 0.9318 | 87.15% |

Rows: 298; scored: 298; excluded because the gold SMILES does not standardize: 0.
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
| **ALL** | 298 | 85.23% | [81.21%, 88.93%] | 86.24% | 98.66% | 0.9264 |
| ACS | 100 | 73.00% | [64.00%, 80.00%] | 73.00% | 96.00% | 0.8503 |
| UOB | 100 | 88.00% | [81.00%, 94.00%] | 88.00% | 100.00% | 0.9339 |
| USPTO | 98 | 94.90% | [89.80%, 98.98%] | 97.96% | 100.00% | 0.9963 |
| has_stereo | 49 | 81.63% | [71.43%, 91.84%] | 85.71% | 97.96% | 0.9282 |
| no_stereo | 249 | 85.94% | [81.53%, 90.36%] | 86.35% | 98.80% | 0.9260 |

_Scoring parity with arXiv:2608.09100 is unverified._
