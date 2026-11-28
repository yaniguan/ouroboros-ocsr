# Public `MolScribe` Baseline on the Exact 298-Image `subset100` Dev-Test

Direct same-image evaluation of public **MolScribe** (`thomas0809/MolScribe` v1.1.1,
MIT; Hugging Face `yujieq/MolScribe/swin_base_char_aux_1m.pth`, CPU) on the
exact **298-image `subset100` dev-test set** (`ACS 100`, `UOB 100`, `USPTO 98`;
`49 has_stereo`, `249 no_stereo`), scored with `eval_predictions.py --protocol both`
and cross-checked sample-by-sample against MolScribe's upstream `SmilesEvaluator`.

> **Training-domain note:** `swin_base_char_aux_1m.pth` was trained on **1M+ USPTO
> patent molecules** (plus synthetic Indigo depictions with explicit superatom/R-group
> supervision), giving MolScribe a direct **in-domain patent training advantage** on
> `USPTO`, whereas Ouroboros `v0.1.0-alpha` trained on 200k synthetic ZINC/MOSES
> renderings only and `finetune-v2` fine-tuned on `VERDICT-PMC` + 50k synthetic.

## Same-298-Image Comparison (`subset100` dev-test)

| Model | Protocol | All (`n=298`) | ACS (`n=100`) | UOB (`n=100`) | USPTO (`n=98`) | `has_stereo` (`n=49`) | `no_stereo` (`n=249`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **MolScribe (`swin_base_char_aux_1m`)** | Strict Ouroboros | **80.9%** (`76.2%–85.2%`) | 60.0% | 88.0% | 94.9% | 65.3% | 83.9% |
| **MolScribe (`swin_base_char_aux_1m`)** | MolScribe parity | **85.2%** (`81.2%–88.9%`) | 73.0% | 88.0% | 94.9% | 81.6% | 85.9% |
| Ouroboros `finetune-v2` (`AC-ensemble-beam5-ttapad`) | Strict Ouroboros | **54.0%** (`48.3%–59.7%`) | 40.0% | 84.0% | 37.8% | 18.4% | 61.0% |
| Ouroboros `v0.1.0-alpha` arm `A` (synthetic-only, greedy) | Strict Ouroboros | **18.1%** (`13.8%–22.8%`) | 0.0% | 41.0% | 13.3% | 2.0% | – |

## Per-Sample Evaluator Parity (`molscribe.evaluate.SmilesEvaluator` vs `ouroboros/eval/molscribe_parity.py`)

- **On MolScribe `subset100` predictions (`n = 298`):**
  - Exact-match (`canon_smiles`, tetrahedral kept, `E/Z` stripped) per-sample agreement: **`97.32%`** (`290/298`; upstream `83.22%` vs `molscribe_parity.py` `85.23%`).
  - Stereo-free graph (`exact_flat`) per-sample agreement: **`97.32%`** (`290/298`).
  - Discrepancies: `8`.

| ID | Subset | Upstream `canon_smiles` | `molscribe_parity.py` | Cause |
|---|---|---|---|---|
| `US07314934-20080101-C00212` | `USPTO` | `False` | `True` | `salt_or_counterion_stripped_by_charge_parent_in_molscribe_parity` |
| `US07314871-20080101-C00056` | `USPTO` | `False` | `True` | `salt_or_counterion_stripped_by_charge_parent_in_molscribe_parity` |
| `9` | `ACS` | `False` | `True` | `gold_unparsable_in_upstream_without_ouroboros_rgroup_parser` |
| `ol502842f-Scheme-c3-8` | `ACS` | `True` | `False` | `charge_normalization_or_canonicalization_difference` |
| `acs.orglett.5b03590-Table-c2-0` | `ACS` | `False` | `True` | `salt_or_counterion_stripped_by_charge_parent_in_molscribe_parity` |
| `ol020229e-Scheme-c3-10` | `ACS` | `False` | `True` | `gold_unparsable_in_upstream_without_ouroboros_rgroup_parser` |
| `op800136f-Figure-c2-0` | `ACS` | `False` | `True` | `charge_normalization_or_canonicalization_difference` |
| `ol0487783-Scheme-c2-7` | `ACS` | `False` | `True` | `gold_unparsable_in_upstream_without_ouroboros_rgroup_parser` |
- **On Ouroboros `frozen-test-v2` predictions (`n = 300`):**
  - Exact-match per-sample agreement: **`100.00%`** (`300/300`; upstream `48.00%` vs `molscribe_parity.py` `48.00%`).
  - Discrepancies: `0`.

### Root Cause of Rule Differences Between Upstream `molscribe/evaluate.py` and `molscribe_parity.py`

1. **Numbered R-groups (`[R1]`, `[R2]`, ...):** upstream `molscribe/evaluate.py` rewrites
   `[Rn]` -> `[n*]` (preserving distinct isotope numbers across R-groups) and rewrites
   other non-RDKit bracket tokens (`[R]`, `[Ar]`, `[Ph]`) -> unlabelled `*`, whereas
   `molscribe_parity.py` expands monovalent abbreviations (`[Ph]`, `[OMe]`, `[Boc]`, ...)
   and collapses all generic R-groups (`[R]`, `[R1]`, `[1*]`) to `*`.
2. **Salt stripping / charge normalization:** `molscribe_parity.py` applies RDKit
   `ChargeParent` (neutral largest fragment), matching Ouroboros standardization, whereas
   upstream `molscribe/evaluate.py` calls `Chem.CanonSmiles` directly without stripping
   counterions.
3. **Double-bond `E/Z` stripping near ring closures:** upstream `molscribe/evaluate.py`
   deletes `/` and `\` characters in string form before `Chem.CanonSmiles`, whereas
   `molscribe_parity.py` clears `BondStereo` and `BondDir` on the parsed RDKit graph.

## Reproduce

```bash
python scripts/fetch_real_subset.py --sets USPTO UOB ACS --n 100 --seed 0 \
    --revision 2fdcdc59067acb36d84ddc82c1ace24c91d5ad71 --out real_data/subset100
python scripts/ingest_real.py --manifest real_data/subset100/manifest.csv \
    --out real/subset100
python scripts/run_external_baseline.py --model molscribe \
    --manifest real_data/subset100/manifest.csv --shards real/subset100 \
    --out-dir benchmarks/external-molscribe
```
