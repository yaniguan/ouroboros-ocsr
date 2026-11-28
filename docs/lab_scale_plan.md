# Lab-scale plan: Ouroboros as the "eyes" of the lab agent

Status: Ouroboros-side milestones M1–M4 and shared-GPU GRPO verifier benchmarking (#80, #81, #82) completed on Hoffman2 (`NVIDIA L40S` + `AMD EPYC 9634`). Cross-repo YLM consumption tracked in #77, and physical Jetson hardware remains an optional future check (no hardware purchase in this plan).

## Role in the lab agent

The lab agent has three parts. [YLM](https://github.com/yaniguan/YLM) is the brain: it reasons over protocols. WignerFlow is the physics sense. Ouroboros is the eyes. It reads molecule drawings in papers, patents, labels and notebooks and turns them into structures (SMILES / molfile) that the brain can use. Each structure has a status, so the brain knows when not to trust it.

Analogy: a robot that only drills moves is an athlete who only drills dunks; giving it eyes that read the chemistry in every step is the first step to also knowing the "training science".

## What exists today

| Fact | Source |
|---|---|
| Image -> SMILES with stereo. Three encoder arms (A CNN, B CNN + rotation aug, C C8 steerable), one Transformer decoder | [README.md](../README.md), [MODEL_CARD.md](../MODEL_CARD.md) |
| Size: A 43.2M params, C 32.4M params | [MODEL_CARD.md](../MODEL_CARD.md) |
| Real dev-test (298 figures, ACS/UOB/USPTO): A + C ensemble, beam 5 + TTA = 54.0% exact match (optimistic: set was reused) | [AC-ensemble-beam5-ttapad-report.md](../benchmarks/finetune-v2-oct30/AC-ensemble-beam5-ttapad-report.md) |
| Single arm, greedy: A 51.0%, C 37.6% | [A-selected-report.md](../benchmarks/finetune-v2-oct30/A-selected-report.md), [C-selected-report.md](../benchmarks/finetune-v2-oct30/C-selected-report.md) |
| Weak spot: stereo figures (A + C ensemble 18.4% with TTA, 20.4% without, on the 49 `has_stereo` figures) | [README.md](../README.md) |
| Rotated synthetic drawings: C matches rotation augmentation (65.8% vs 65.7%, 24 angles) | [v0-results.md](v0-results.md) |
| Held-out release test `frozen-test-v2` (300 figures), score once per release | [DATA.md](../DATA.md), [frozen-test-v2/](../benchmarks/frozen-test-v2/) |
| Confidence gate (score margin, model disagreement) and selective report | [confidence.py](../ouroboros/decode/confidence.py), [eval_selective.py](../scripts/eval_selective.py) |
| One scorer: RDKit standardization, exact match, InChIKey | [standardize.py](../ouroboros/eval/standardize.py), [eval_predictions.py](../scripts/eval_predictions.py) |
| Leakage gate on InChIKey / connectivity | [check_leakage.py](../scripts/check_leakage.py) |
| CPU speed, encoder only (4-core VM, fp32): A-type CNN 15.9 img/s; C8 encoder 10.8 img/s | [profile.json](../benchmarks/encoders/profile.json) |
| C8 encoder exports to plain PyTorch with zero token error | [export.json](../benchmarks/encoders/export.json) |
| GPU training, arm A: 2.86 GB peak memory, ~439 img/s (Colab) | [docs/profiling/README.md](profiling/README.md) |
| YLM already reads Ouroboros outputs | [YLM ouroboros_bridge.py](https://github.com/yaniguan/YLM/blob/main/src/toolkit/ouroboros_bridge.py) |

New in this change (scaffold, no results):

- [lab/molecule_context.py](../lab/molecule_context.py): predictions CSV -> molecule context JSONL + a short prompt block for the reasoner. Status `ok / review / rejected / invalid`. The `gold` column is never copied.
- [lab/edge_plan.py](../lab/edge_plan.py) + [lab/configs/edge_distill.json](../lab/configs/edge_distill.json): checks the distillation config and prints the plan with `--dry-run`. It refuses test sets for selection.
- Tests: [test_lab_molecule_context.py](../tests/test_lab_molecule_context.py), [test_lab_edge_plan.py](../tests/test_lab_edge_plan.py).

## Lab tasks it serves

| Task | Input | Output | Benchmark |
|---|---|---|---|
| Read a structure from a paper or patent figure | figure image | standardized SMILES, InChIKey, molfile, status | Keylab/OCSR-Benchmarks (dev-test `subset100`, `frozen-test-v2`) |
| Molecule context for protocol QA | figures in a protocol or paper | context JSONL / prompt block for YLM | LAB-Bench ProtocolQA, end-to-end through [labbench-posttrain](https://github.com/yaniguan/labbench-posttrain) |
| Step debugging: right reagent? | reagent drawing or label | InChIKey to compare with the protocol step | BioProBench error correction (via labbench-posttrain); OCSR part: no label set yet |
| Read notebook sketches | photo of a hand-drawn structure | SMILES, or `review` | DECIMER Hand-drawn 200-image subset: 4.5% exact for v2 A+C beam 5 ([handdrawn-decimer/](../benchmarks/handdrawn-decimer/)) |

OCSR is only one input in the LAB-Bench and BioProBench rows. Those scores measure the whole agent, not Ouroboros alone.

## Plan

| | Goal | Data | Method | Metric | Done when |
|---|---|---|---|---|---|
| M1 | Molecule context reaches the reasoner | predictions CSV from `predict_real.py` | `lab/molecule_context.py`; YLM reads the JSONL | schema tests pass; YLM test reads the file | YLM prompt uses only `ok` rows |
| M2 | Trustworthy "I don't know" | PMC validation split (never test) | pick gate limits with `eval_selective.py` | precision of accepted rows vs coverage, on validation | limits fixed on validation; `frozen-test-v2` scored once |
| M3 | Distill teacher into one fast student | PMC train + teacher pseudo-labels on unlabeled figures, leakage-gated | teacher = A + C, beam 5, TTA; student = one arm, greedy | validation exact match vs teacher (`<= 5.0 pp` drop) & `>= 4.0x` `img/s` speedup | Done: `40.29%` vs `44.55%` (`4.26 pp` drop) & `11.58x` speedup ([edge-distill/](../benchmarks/edge-distill/)) |
| M4 | Run next to the robot | same validation set | int8 / fp16 quantization; edge export | exact-match drop vs fp32; latency & VRAM under 24 GB / 8 GB caps | Done on CPU + 24 GB/8 GB-capped GPU (`0.00 pp` drop; [edge-quantize/](../benchmarks/edge-quantize/)) |

Progress on M1–M4 and shared-GPU GRPO verification:

- **M1 (Ouroboros side done; YLM import open in #77):** `ouroboros.molecule_context/v1` schema frozen, `read_context_jsonl()` rejects `gold`, and `prompt_block()` emits SMILES only on `status=ok`.
- **M2 (completed in #79):** Gate limits (`min_margin=0.05`, `max_disagreement=0.0`) locked on `PMC val` (`92.19%` precision at `19.94%` coverage) and scored once on `frozen-test-v2` (`97.78%` precision, `88/90`, `30.00%` coverage; [benchmarks/selective-gate/](../benchmarks/selective-gate/)).
- **M3 (completed in #80):** Locked acceptance targets (`<= 5.0 pp` exact-match drop vs `AC-ensemble-beam5-ttapad` teacher and `>= 4.0x` `img/s` speedup) in [`lab/configs/edge_distill.json`](../lab/configs/edge_distill.json) before training. Pseudo-labeled `2,400` non-benchmark candidate figures (`CLEF`, `ChemDraw`, `USPTO-10K`) with `predict_real.py --unlabeled`, kept `277` `status=ok` rows via `lab.molecule_context`, passed `check_leakage.py --fail-on-connectivity` (`0` `InChIKey` and `0` connectivity overlap across `subset100`, `frozen-test-v2`, and `PMC val`), and distilled greedy arm-A student `edge-student-A.pt` (`SHA-256: 03f54b5c...`) on Hoffman2 `NVIDIA L40S`. On `PMC val` (`n=963`), the student reaches **`40.29%` exact match** (`42.26%` `InChIKey`, `11.20%` `has_stereo`, `86.50%` valid vs `40.08%` / `84.53%` pre-distillation greedy baseline) at **`161.66 img/s`** vs `44.55%` at `13.96 img/s` for the teacher (**`4.26 pp` drop, `11.58x` speedup**; [benchmarks/edge-distill/](../benchmarks/edge-distill/)).
- **M4 (completed on CPU + 24 GB/8 GB-capped GPU in #81):** Quantized `edge-student-A.pt` with `lab/quantize.py`: CPU `int8-dynamic` scores **`40.39%`** (`+0.10 pp` vs `fp32`, `11.58%` `has_stereo`, `93.35%` canonical SMILES agreement, `219.6 ms` 1-thread / `123.0 ms` 4-thread p50 single-image latency; `1.86x–2.38x` faster than `fp32`), and GPU `fp16` (`87.0 MB` checkpoint) scores **`40.29%`** (**`0.00 pp` exact and stereo drop**, `99.69%` canonical agreement, `208.3 img/s` at `batch=32` using `0.43 GiB` allocated VRAM under a `24 GiB` rented-GPU cap, and `0.17 GiB` allocated / `0.21 GiB` reserved at `batch=8` under an `8 GiB` Jetson Orin Nano Super memory cap; `130.6 MB` at `batch=1`; [benchmarks/edge-quantize/](../benchmarks/edge-quantize/), [benchmarks/quantize-cpu/](../benchmarks/quantize-cpu/)).
- **Shared-GPU GRPO verifier (completed in #82):** Profiled `lab/grpo_verifier.py` (`fp16` `edge-student-A.pt`) across batch sizes `1..64` alongside a resident `14.0 GiB` BF16 sleeping-rollout buffer under a `24.0 GiB` VRAM cap (`15.34 -> 165.99 img/s` on `PMC val`, adding only `103.2 -> 758.1 MB` verifier VRAM, `15.25 GiB` total reserved) and with `YLM/scripts/profile_gpu.py --workload lab.grpo_verifier:make_profile_workload --nvtx --peak-tflops 362.05` (`156.7 items/s` at `bs=16`, `253.2 items/s` at `bs=64`), verifying `0` dropped rows in `reward_batch` and calibrating token-probability thresholds (`0.90–0.94`, `86.5%` precision at `0.94`) for `label_smoothing=0.05` checkpoints ([benchmarks/grpo-verifier/](../benchmarks/grpo-verifier/)).

## Distillation and edge path

```
teacher: A + C ensemble, beam 5, TTA pad   (2 models x 2 views, many decode steps)
   |  pseudo-labels on unlabeled figures, kept only if status = ok and leakage gate passes
student: one arm, greedy                   (1 model x 1 view)
   |  int8 dynamic (decoder Linear layers) or fp16
edge: Jetson Orin Nano Super, or CPU next to the robot
```

- Target size: student no bigger than arm A (43.2M params). A smaller decoder is TBD.
- Arm choice: A is stronger on upright figures; C is the choice if inputs are rotated (photos, labels). Decide on validation.
- Target hardware: Jetson Orin Nano Super ($399) first; Jetson AGX Orin 64GB ($3,499) only if needed.
- Optional later: DPO on n-best pairs (right vs wrong stereo), then GRPO with a code-checked reward (standardized exact match). Same SFT -> DPO -> GRPO recipe as YLM. Not run yet.
- Plan printout: `python -m lab.edge_plan --dry-run`.

## Cost

Full price table and buy-vs-rent math: [YLM docs/lab_cost_setup.md](https://github.com/yaniguan/YLM/blob/main/docs/lab_cost_setup.md). All prices are Nov 2026 estimates and move daily.

Single-GPU plan (one H200 or B200 kept busy, with this repo's calls batched into the same loop): [YLM docs/single_gpu_saturation.md](https://github.com/yaniguan/YLM/blob/main/docs/single_gpu_saturation.md).

- The OCSR student is small. Arm A training peaked at 2.86 GB GPU memory ([profiling](profiling/README.md)), so a rented L4 (from $0.44/hr) or RTX 4090 (~$0.34/hr) is enough.
- Teacher pseudo-labeling is many forward passes. Use short A100 bursts ($1.19-1.39/hr) or Colab Pro ($9.99/mo, ~18 A100-40GB hours).
- Do not buy a GPU box for this repo. A used 4090 (~$3k) equals ~8,800 rented 4090 hours at $0.34/hr.
- Edge: one Jetson Orin Nano Super ($399), bought only after M3 has a student worth testing.

## Risks

- Licenses: the fine-tuned v2 weights are CC-BY-NC-4.0 because of the PMC training data ([ROADMAP_SOTA.md](ROADMAP_SOTA.md)). Only the synthetic v0.1.0-alpha weights are MIT. A commercial product needs retraining on cleared data.
- Data rights: real journal and patent figures may not be redistributable ([DATA.md](../DATA.md)). BioProBench is CC-BY-NC-4.0 (non-commercial); LAB-Bench is CC-BY-SA-4.0 (share-alike).
- Domain gap: lab photos, labels and hand-drawn sketches are not measured. Real-figure accuracy may not transfer.
- Stereo is weak (18.4-20.4% for the A + C ensemble on stereo figures). A wrong enantiomer looks valid. Keep `review` / `rejected` rows out of the reasoner.
- Dev-test is optimistic and scoring parity with published work is unverified ([standardize.py](../ouroboros/eval/standardize.py)).

## Remaining steps

1. Import `read_context_jsonl` / `prompt_block` inside the `YLM` repository (M1, #77).
2. Optional future hardware check: if a physical Jetson Orin Nano Super is later acquired for robot bench trials, re-run `scripts/profile_infer.py` on-device to compare native Tegra clocks against the `8 GiB`-capped `fp16` (`130.6 MB` at `batch=1`, `220.2 MB` reserved at `batch=8`) and CPU `int8-dynamic` (`123 ms` p50 at 4 threads) baselines recorded in [`benchmarks/edge-quantize/`](../benchmarks/edge-quantize/).
