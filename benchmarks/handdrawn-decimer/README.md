# DECIMER Hand-drawn evaluation & controlled domain adaptation (`handdrawn-decimer`)

A seeded 200-image hand-drawn evaluation set sampled from the public **DECIMER Hand-drawn molecule images dataset** (Brinkhaus et al., *J. Cheminform.* 14:36, 2022; Zenodo record `6456306`, DOI `10.5281/zenodo.6456306`, CC-BY 4.0, 5,088 depictions). Only image-free manifests, leakage receipts, and evaluation summaries are committed here; images stay out of git ([`DATA.md`](../../DATA.md)).

## Identity and counts

| Field | Value |
|---|---|
| Upstream dataset | DECIMER Hand-drawn (`10.5281/zenodo.6456306`, CC-BY 4.0) |
| Seed | `2026` (`HANDDRAWN_DECIMER_SEED`) |
| Test rows | `200` (`DECIMER_HDM` 200; `46` `has_stereo`, `154` `no_stereo`) |
| Disjoint adaptation split | `4,458` `train` + `408` `val` depictions (`4,747` unique connectivity blocks; `0` overlap with all eval sets) |
| `manifest.csv` SHA-256 | `076681774e739e10c289d8e50d31ce7980bd9a20bf4acab45a710d623f53d6de` |

Pinned in [`ouroboros/data/real.py`](../../ouroboros/data/real.py) as `EXPECTED_HANDDRAWN_DECIMER_MANIFEST_SHA256`.

## Zero overlap (`leakage.json` & `adaptation_summary.json`)

Checked with `scripts/check_leakage.py --fail-on-connectivity` (both full standard InChIKey and 14-character connectivity block):

- **0 overlap** between the 200-image `handdrawn-decimer` test set and `subset100` (`295` keys), `frozen-test-v2` (`300` keys), `pmc_train` (`13,133` keys), `pmc_val` (`847` keys), `synth_handdrawn` (`28,154` drawings), and `decimer_hdm_disjoint` (`train` `4,458` / `val` `408`).
- Checkpoints in the adaptation runs were selected strictly on held-out `synth_handdrawn:val` (`n=600`) or `decimer_hdm_disjoint:val` (`n=408`), never on the 200-image test set.

## Controlled 4-tier adaptation results (`n = 200` hand-drawn test depictions)

Full receipts in [`adaptation_summary.json`](adaptation_summary.json):

| Tier & model | All (`n=200`) | 95% CI | Exact (no stereo) | `has_stereo` (`n=46`) | `no_stereo` (`n=154`) | Mean Tanimoto | `PMC val` (`n=963`) |
|---|---:|---|---:|---:|---:|---:|---:|
| **Tier 4 · Disjoint real HD + PMC + synth (`A + C`, beam 5 + `pad` TTA)** | **20.50%** | `[15.00%, 26.50%]` | **24.00%** | **8.70%** | **24.03%** | **0.4843** | **45.59%** |
| Tier 4 · Disjoint real HD + PMC + synth (`A` greedy) | **17.00%** | `[11.50%, 22.00%]` | 20.50% | 8.70% | 19.48% | 0.4264 | 39.46% |
| Tier 4 · Disjoint real HD + PMC + synth (`C-pure` greedy) | **8.50%** | `[4.99%, 12.50%]` | 10.50% | 4.35% | 9.74% | 0.3552 | 32.29% |
| **Tier 3 · Synthetic elastic-warp aug only (`A + C`, beam 5 + `pad` TTA)** | **5.00%** | `[2.00%, 8.50%]` | 7.00% | 4.35% | 5.19% | 0.3177 | 44.76% |
| Tier 3 · Synthetic elastic-warp aug only (`A` greedy) | 4.00% | `[1.50%, 7.00%]` | 4.50% | 4.35% | 3.90% | 0.2530 | 38.21% |
| Tier 3 · Synthetic elastic-warp aug only (`C-pure` greedy) | 2.00% | `[0.50%, 4.50%]` | 2.50% | 2.17% | 1.95% | 0.2261 | 30.53% |
| **Tier 2 · Publication figures only (`v2` `A + C`, beam 5 + `pad` TTA)** | **4.50%** | `[2.00%, 7.50%]` | 6.00% | 4.35% | 4.55% | 0.3117 | 44.55% |
| Tier 2 · Publication figures only (`v2` `A` greedy) | 3.00% | `[1.00%, 5.50%]` | 5.00% | 2.17% | 3.25% | 0.2381 | 40.08% |
| Tier 2 · Publication figures only (`v2` `C` greedy) | 2.00% | `[0.50%, 4.50%]` | 3.50% | 2.17% | 1.95% | 0.2439 | 31.05% |
| **Tier 1 · Synthetic RDKit only (`v0.1.0-alpha` `A / B / C` greedy)** | **0.00%** | `[0.00%, 0.00%]` | 0.00% | 0.00% | 0.00% | 0.1372 | — |

## What we learned

1. **Synthetic elastic line wobble alone (`Tier 3`) barely bridges real human sketches (`4.50% -> 5.00%`):** warping RDKit Cairo strokes on pure white (`255`) backgrounds does not teach human handwritten heteroatom glyphs (`OH`, `NH2`, `Br`) or uneven grey smartphone paper illumination (where median background pixel intensity in `DECIMER_HDM` drops to `206–231`, causing naive `pixel < 245` `--ink-crop` to treat the paper sheet as ink and lower `v2` accuracy from `4.50%` to `3.00%`).
2. **Molecule-disjoint real hand-drawn supervision (`Tier 4`) lifts exact match `4.56x` (`4.50% -> 20.50%`, `24.00%` stereo-free) with zero publication forgetting:** co-training on `4,458` connectivity-disjoint CC-BY-4.0 `DECIMER_HDM` depictions alongside `PMC train` and `synth_handdrawn` raises `DECIMER Hand-drawn` exact match by **`+16.00 pp`** while simultaneously lifting `PMC val` (`n=963`) from `44.55%` to **`45.59%`** (`52.68%` on `subset100`).

## Materializing images locally

```bash
python scripts/fetch_handdrawn_subset.py \
    --from-manifest benchmarks/handdrawn-decimer/manifest.csv \
    --out real_data/handdrawn_decimer
python scripts/ingest_real.py \
    --manifest real_data/handdrawn_decimer/manifest.csv \
    --out real/handdrawn_decimer
```
