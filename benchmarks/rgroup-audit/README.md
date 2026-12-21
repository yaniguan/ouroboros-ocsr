# R-group / attachment-point failure audit (Phase 0 of extended SMILES, #158)

Which share of recognition misses involves R-groups, attachment points or abbreviations? This decides whether an extended-SMILES decoder head is worth building. `frozen-test-v2` was **not** read or rescored. The audit uses `PMC val` (`n = 963`) and the `subset100` dev-test set instead. The `ACS` / `USPTO` gate rows come from `subset100`.

## Inputs (CPU, `ouroboros-v2-A`, greedy)

Predictions were regenerated on CPU (`OMP_NUM_THREADS=1`) with `scripts/predict_real.py --ckpt checkpoints/ouroboros-v2-A.pt` and scored with `scripts/eval_predictions.py`:

| Input | Predictions | Report | Strict exact | `has_stereo` exact |
|---|---|---|---:|---:|
| `PMC val` (`n=963`) | [`pmc_val_v2A_greedy_cpu_preds.csv`](pmc_val_v2A_greedy_cpu_preds.csv) | [`pmc_val_v2A_greedy_cpu_report.json`](pmc_val_v2A_greedy_cpu_report.json) | `40.08%` | `11.20%` (`n=259`) |
| `subset100` (`n=298`) | [`subset100_v2A_greedy_cpu_preds.csv`](subset100_v2A_greedy_cpu_preds.csv) | [`subset100_v2A_greedy_cpu_report.json`](subset100_v2A_greedy_cpu_report.json) | `50.67%` (ACS `37%`, UOB `84%`, USPTO `30.61%`) | `16.33%` (`n=49`) |

The CPU `PMC val` run reproduces the published GPU numbers for `v2 A` greedy exactly (`40.08%` / `11.20%`, [`../edge-distill/README.md`](../edge-distill/README.md)). On `subset100` the CPU run scores `50.67%` vs the published `51.0%` (ACS `37%` vs `38%`, [`../finetune-v2-oct30/A-selected-report.md`](../finetune-v2-oct30/A-selected-report.md)), a one-image difference on ACS.

## Categories

Every miss gets one category from `ouroboros/eval/failure_audit.py`, checked in this order: `invalid` → `R in gold` (the gold has pseudo-atoms: R, X, Ar, `*`) → `alias in pred` (the prediction has pseudo-atoms but the gold does not) → `stereo only` → `abbrev. group` (the gold core is reproduced exactly and every error sits on a substituent shaped like a known abbreviation such as OMe, Ph, Boc or CO2Et; plain Me/Et/Pr/Bu are excluded) → `other`. The R-group pool is `R in gold + alias in pred + abbrev. group`. `abbrev. group` is a structural heuristic: the gold SMILES does not record whether a group was drawn as text, so it is an upper bound. `Fixed by alias expansion` counts misses that become strictly exact after `ouroboros.data.rgroups.expand_aliases`, with no vocabulary change.

## Result ([`v2A_greedy_audit.json`](v2A_greedy_audit.json), [`v2A_greedy_audit_table.md`](v2A_greedy_audit_table.md))

| Input | Subset | n | Misses | invalid | R in gold | alias in pred | stereo only | abbrev. group | other | R-group share of misses | Fixed by alias expansion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pmc_val | ALL | 963 | 577 | 149 | 0 | 4 | 29 | 65 | 330 | 12.0% (69) | 0 |
| subset100 | ALL | 298 | 147 | 14 | 23 | 6 | 5 | 21 | 78 | 34.0% (50) | 0 |
| subset100 | ACS | 100 | 63 | 4 | 23 | 0 | 3 | 5 | 28 | 44.4% (28) | 0 |
| subset100 | UOB | 100 | 16 | 0 | 0 | 0 | 0 | 2 | 14 | 12.5% (2) | 0 |
| subset100 | USPTO | 98 | 68 | 10 | 0 | 6 | 2 | 14 | 36 | 29.4% (20) | 0 |

Phase 0 gate (`phase0_decision`, applied to `subset100` ACS and USPTO): **proceed**. The R-group share is `44.4%` of ACS misses and `29.4%` of USPTO misses, above both the `15%` proceed bar and the `25%` audit success bar. Decode-time alias expansion recovers `0` of the `48` pooled misses, so the kill clause "expansion recovers most of the gain" does not fire.

Caveats, stated plainly:

- On ACS, `23` of the `28` pooled misses are golds that themselves contain R-groups. These are Markush-style figures that a plain-SMILES decoder can never match strictly.
- On USPTO, `14` of the `20` pooled misses come from the heuristic `abbrev. group` category. Without it, USPTO is `6 / 68 = 8.8%`, below the `15%` bar. The USPTO result therefore depends on the heuristic.
- All `10` `alias in pred` misses are generic labels the model invents on real figures (`[R1]`–`[R4]`, `[X]`), not unexpanded abbreviations. That is why alias expansion recovers none of them.
- `PMC val` has no R-group golds, and its pool is `12.0%`.

Reproduce:

```bash
python scripts/audit_rgroup_failures.py \
  --preds pmc_val=benchmarks/rgroup-audit/pmc_val_v2A_greedy_cpu_preds.csv \
  --preds subset100=benchmarks/rgroup-audit/subset100_v2A_greedy_cpu_preds.csv \
  --gate-input subset100 --json benchmarks/rgroup-audit/v2A_greedy_audit.json \
  --md benchmarks/rgroup-audit/v2A_greedy_audit_table.md
```

## Phase 1 scaffold (not trained)

`ouroboros/data/extended_smiles.py` defines the extended format: a core SMILES with bare `*` atoms, then `<sep>`, then `<a>K:LABEL</a>` (labelled attachment atom), `<r>K:LABEL</r>` (variable ring attachment) and `<c>K</c>` (connection point). The module also provides the suffix tokens, synthetic attachment examples, a core-hash `train`/`val`/`heldout` attachment split, and `markush_match`. `markush_match` is a separate, looser score for Markush predictions against plain gold SMILES: known abbreviations are expanded, other labels act as wildcards for a non-hydrogen substituent, and core atoms must keep their degree. It never counts as strict exact.

Still to run on a GPU node (`scripts/hoffman2/phase1_finetune_profile.sbatch`, `configs/phase1_extended.yaml`): build synthetic attachment shards with `scripts/build_dataset.py --extended-attachments`, fine-tune `A` with `data.extended_smiles: true`, select on plain `PMC val` (must stay within its CI of `40.08%`), and compare attachment-split exact and `scripts/eval_predictions.py --markush` against a no-attachment baseline. `<r>` ring attachments are rendered as a bond from the ring centre (`render_extended`, #161).
