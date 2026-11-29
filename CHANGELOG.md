# Changelog

## 2026-11 — v0.2.0 & v0.2.0-mit weight releases, Hoffman2 GPU benchmarks & edge distillation

- Published two license-separated pure-PyTorch inference checkpoint releases (`weights_only=True` safe, zero `escnn` / `gfortran` required) and added `--preset` support to `python -m ouroboros.weights fetch`: `v0.2.0-mit` (**MIT**, `--preset param-matched`: `ouroboros-pm-{A,B,C-pure,Cplus-pure,D-pure}.pt`) and `v0.2.0` (**CC-BY-NC-4.0**, `--preset {handdrawn,real-v2,stereo-v3,edge}`: `ouroboros-hd-{A,C-pure}.pt`, `ouroboros-v2-{A,C-pure}.pt`, `ouroboros-v3-stereo-{A,C-pure}.pt`, and `edge-student-{A,A-fp16,C-pure,C-pure-fp16}.pt`).

- Ran four multi-GPU training and evaluation tracks on UCLA Hoffman2 (#149, merging #147): (1) parameter-matched 3-seed symmetry & chirality ablation across all five encoder arms (`A, B, C, C+, D`, `17.81M–18.19M` encoder params, `15` runs on `36,342` mirror-paired depictions; `C` `43.9% ± 0.9%` and `C+` `46.2% ± 0.8%` vs `B` `30.4% ± 0.9%` and `A` `12.6% ± 0.3%` across 24 angles, with `C` beating `A` at `0°` by `+8.4 pp`; `benchmarks/param-matched-ablation/`); (2) controlled 4-tier `DECIMER Hand-drawn` adaptation lifting exact match from `4.5%` (`v2`) and `5.0%` (synthetic elastic warps only) to `20.5%` (`24.0%` stereo-free, `45.6%` on `PMC val`, `0` connectivity overlap; `benchmarks/handdrawn-decimer/`); (3) mirror-pair + `SpatialStereoHead(feedback=True)` + `max_len=384` fine-tuning (`stereo_probe_hit` `38.7% -> 70.0%` on `A`, `68.9%` / peak `71.6%` on `C`, and `19.3%` `C4`-invariant mirror consistency with `ouroboros.decode.stereo_align`; `benchmarks/stereo-mirror/`); and (4) pure-PyTorch `edge-student-C-pure` distillation and `int8`/`fp16` quantization (`75.5%` 8-angle real `UOB` mean at `3.4 ms/img` vs `17.1%` 1-view `A` and `39.0%` 4-view `A+rot4`; `benchmarks/edge-distill/`, `benchmarks/edge-quantize/`).
- Distilled the `AC-ensemble-beam5-ttapad` teacher into a single-arm greedy student (`edge-student-A.pt`, `40.29%` exact match on `PMC val` at `161.7 img/s`, `11.58x` faster than the `44.55%` teacher and within the locked `<= 5.0 pp` target; `benchmarks/edge-distill/`), verified `int8-dynamic` CPU (`40.39%`, `123 ms` 4-thread / `220 ms` 1-thread p50) and `fp16` GPU (`40.29%`, `0.00 pp` drop, `87.0 MB` weights, `130.6 MB` single-image / `220.2 MB` `batch=8` VRAM under `24 GiB` and `8 GiB` memory caps; `benchmarks/edge-quantize/`), and profiled batched `lab.grpo_verifier` (`15.3 -> 166.0 img/s` across `batch=1..64`, `758 MB` verifier VRAM alongside a `14 GiB` sleeping rollout reservation, plus NVTX `profile_gpu.py` traces; `benchmarks/grpo-verifier/`).
- Stereo head training (#142): the Trainer logs token loss and stereo loss separately, plus a held-out stereo loss on fixed synthetic val rows (`train.stereo_probe_samples`); synthetic shards now store the drawn MolBlock so 2D stereo targets match the picture (9.6% of stereo rows differed before); a CPU smoke test shows the held-out stereo loss falling from 0.715 to 0.494 with targets and staying near 0.67 without (`benchmarks/stereo-smoke/`); `colab/finetune_stereo.ipynb` fine-tunes a v2 checkpoint with the head on.
- Froze the 300-image `frozen-test-v2` holdout (`ACS` 100, `UOB` 100, `USPTO` 100) and scored it once with `PMC val`-locked decoding (`AC-ensemble-beam5-ttapad`): `46.7%` exact match overall (`85.0%` `UOB`, `30.0%` `ACS`, `25.0%` `USPTO`; `benchmarks/frozen-test-v2/`).
- Added the 200-image `DECIMER Hand-drawn` evaluation subset (`4.5%` exact match for fine-tune v2 A + C beam 5; `benchmarks/handdrawn-decimer/`).
- Locked selective confidence-gate limits (`min_margin=0.05`, `max_disagreement=0.0`) on `PMC val` (`92.19%` precision at `19.9%` coverage) and scored `frozen-test-v2` once (`97.78%` exact precision across `88/90` accepted figures, `30.0%` coverage; `benchmarks/selective-gate/`).
- Added the `ouroboros.infer` CPU `int8` inference API (`benchmarks/cpu-api/`), `ouroboros.labvision` 96-well rectangular & circular plate finder, `lab.molecule_context` (`ouroboros.molecule_context/v1`), `lab.edge_plan`, `lab.quantize` (`benchmarks/quantize-cpu/`), and `lab.grpo_verifier`.
- Launched the interactive project website and zero-install Browser 3D Lab (`site/`, `ouroboros.ui`), enforced `ruff check .` in CI, and hardened cross-platform Windows/CUDA/chemistry/API edge cases.

## 2026-10-30 — Real-figure fine-tune v2

- Fine-tuned arms A and C on real PMC figures (`colab/finetune_v2.ipynb`), selecting checkpoints on the molecule-disjoint real validation split.
- On the 298-image real benchmark sample (ACS 100, UOB 100, USPTO 98), the A + C ensemble reached 54.0% exact match with stereochemistry (beam 5 + TTA) and 52.3% without TTA; single-model greedy scores were 51.0% for A and 37.6% for C (`benchmarks/finetune-v2-oct30/`).

## 2026-10-15 — Baseline B and v0.1.0-alpha weights

- Completed rotation-augmented baseline B (seed 0, 200,000 synthetic drawings, 10,000 bf16 steps) on a separate A6000 GPU cluster: 64.41% test exact at 0° and 65.7% mean across 24 angles (`docs/v0-results.md`).
- Exported and SHA256-verified A/B/C inference checkpoints for the `v0.1.0-alpha` GitHub prerelease (`benchmarks/v0.1.0-alpha/`).

## v0.1.0-alpha — 2026-10-01

- Trained and evaluated synthetic pilots for arm A (68.69% exact at 0°, 25.4% 24-angle mean) and C8 steerable arm C (67.08% exact at 0°, 65.8% 24-angle mean) on A100-40GB (`docs/v0-results.md`).
- Verified MACE-OFF23 mirror-conformer energy parity across 20 enantiomer pairs (`max |dE| = 6.48e-10 eV`, `benchmarks/hpc-20260930/enantiomers.json`).
- A/B/C research-preview protocol with shared validation, best-checkpoint selection and full-test/rotation reporting.
- Inference checkpoint exports and checksum-verified release downloads.
- Local rotation lab and notebook: predictions, redraws, stereo-aware scores and diagnostics.
- Model card, reproduction guide and explicit synthetic-only, single-seed limitations.
- Native bf16 checks reject emulation before training; validation/RNG/best-checkpoint state survives interrupted runs.
- macOS inference installation restores missing upstream lie-learn tables with verified hashes.

Optional geometry/MACE research tools remain outside the demo acceptance scope.
