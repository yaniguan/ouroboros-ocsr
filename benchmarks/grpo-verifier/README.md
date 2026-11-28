# Shared-GPU Batched GRPO Verifier & NVTX Profiling (`lab/grpo_verifier.py`)

Single-GPU throughput, peak VRAM Alongside a sleeping rollout engine, NVTX stage breakdown, and reward-hook verification for Issue `#82` on UCLA Hoffman2 node `g19` (`NVIDIA L40S` 48 GB GPU, dense FP16/BF16 peak `362.05 TFLOPS`, PyTorch `2.11.0+cu128`) using the distilled student checkpoint `edge-student-A.pt` (`fp16` on CUDA).

## 1. Throughput & peak VRAM across batch sizes (`1..64`, shared GPU with `14.0 GiB` sleeping rollout engine)

Measured on real `PMC val` molecule drawings (`repeats=4` after CUDA warmup) both standalone ([`grpo_verifier_standalone.json`](grpo_verifier_standalone.json)) and colocated alongside a resident **`14.0 GiB` (`14,336.0 MB`) BF16 tensor** simulating a sleeping `7B/8B` rollout LLM + offloaded KV stub inside an enforced **`24.0 GiB` per-process VRAM cap** ([`grpo_verifier_shared24gb.json`](grpo_verifier_shared24gb.json)):

| `batch_size` | Shared-GPU `img/s` | Latency (`ms/img`) | Verifier CUDA delta (`MB`) | Total allocated (`MB`, w/ `14 GiB` rollout) | Total reserved (`MB`) | Standalone `img/s` | Standalone peak (`MB`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `15.34` | `65.21` | `103.23` | `14,439.23` (`14.10 GiB`) | `14,510.0` | `15.35` | `103.23` |
| `4` | `38.31` | `26.10` | `134.45` | `14,470.45` (`14.13 GiB`) | `14,532.0` | `38.38` | `134.45` |
| `8` | `53.32` | `18.75` | `176.08` | `14,512.08` (`14.17 GiB`) | `14,610.0` | `53.39` | `176.08` |
| **`16`** | **`91.18`** | **`10.97`** | **`258.58`** | **`14,594.58` (`14.25 GiB`)** | **`14,754.0`** | **`91.23`** | **`258.58`** |
| **`32`** | **`137.86`** | **`7.25`** | **`425.08`** | **`14,761.08` (`14.42 GiB`)** | **`15,042.0`** | **`137.93`** | **`425.08`** |
| **`64`** | **`165.99`** | **`6.02`** | **`758.08`** | **`15,094.08` (`14.74 GiB`)** | **`15,618.0`** | **`165.77`** | **`758.08`** |

- **Zero colocation slowdown or memory blowup:** throughput with the `14.0 GiB` resident rollout buffer matches standalone GPU execution within `< 0.2%` across all batch sizes, and even at `batch_size = 64` the verifier adds only **`758.1 MB`** (`0.74 GiB`) of allocated VRAM (`15.25 GiB` total reserved, leaving `> 8.7 GiB` headroom under a `24 GiB` GPU cap).

## 2. NVTX workload profiling (`YLM/scripts/profile_gpu.py --nvtx`) & stage breakdown

Executed via `YLM/scripts/profile_gpu.py --workload lab.grpo_verifier:make_profile_workload --dtype fp16 --steps 20 --warmup 3 --nvtx --peak-tflops 362.05` (`OUROBOROS_PROFILE_SLEEPING_GB=14.0`; raw `.jsonl` step traces kept local on `/u/scratch` per repo policy; summary in [`ylm_profile_gpu_summary.json`](ylm_profile_gpu_summary.json) and stage timings in [`grpo_nvtx_stage_breakdown.json`](grpo_nvtx_stage_breakdown.json)):

| Workload config (`20` steps, `3` warmup, `fp16`) | Mean step (`ms`) | `items/s` (`reward_batch`) | Total peak HBM (`GB`, `% of L40S`) | NVML GPU util (mean / max) | `preprocess` share | `encode` share | `decode` share | `score` share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `batch_size = 1` (stage breakdown) | `41.34` | `24.19` | — | — | `3.8%` (`1.55 ms`) | `4.9%` (`2.01 ms`) | `86.9%` (`35.92 ms`) | `4.5%` (`1.86 ms`) |
| **`batch_size = 16`** (`profile_gpu.py`) | **`102.11`** | **`156.69`** | `15.30 GB` (`32.1%`) | `16.3%` / `19%` | `26.0%` (`19.33 ms`) | `4.1%` (`3.05 ms`) | `67.4%` (`50.02 ms`) | `2.5%` (`1.85 ms`) |
| **`batch_size = 64`** (`profile_gpu.py`) | **`252.74`** | **`253.22`** | `15.83 GB` (`33.2%`) | `13.5%` / `35%` | `53.4%` (`77.37 ms`) | `9.6%` (`13.85 ms`) | `35.7%` (`51.76 ms`) | `1.3%` (`1.82 ms`) |

*(Note: `ouroboros.grpo_verifier:make_profile_workload` is also exported as a collision-free alias when `YLM`'s own top-level `lab/` package precedes `ouroboros-ocsr` on `sys.path`.)*

At `batch_size = 64`, all GPU phases combined (`encode + decode + score`) take only `67.43 ms` (`1.05 ms/img`), while synchronous single-thread PIL canvas resizing (`ocsr_verifier/preprocess`) accounts for `53.4%` (`77.37 ms`), showing that pre-decoded tensor caching in RL environments can nearly double large-batch reward throughput if needed.

## 3. End-to-end GRPO reward hook verification & `label_smoothing` threshold calibration

Verified in [`grpo_reward_hook_verification.json`](grpo_reward_hook_verification.json):

- **Never drops rows:** mixed batches containing valid `status="ok"` molecule matches (`reward=1.0, abstained=False`), wrong structures (`reward=0.0, abstained=False, matched=False`), blank low-confidence canvases (`status="rejected", flagged=True, abstained=True, reward=0.0`), and corrupt image bytes (`status="invalid", flagged=True, abstained=True, reward=0.0`) return `1:1` aligned dicts in input order (`32/32` rows preserved on `PMC val` hook test).
- **Confidence threshold calibration for `label_smoothing = 0.05` checkpoints:** `DEFAULT_THRESHOLD = 0.98` in `ouroboros.infer` was tuned for unsmoothed `v0` weights; models trained with `label_smoothing = 0.05` (`finetune-v2` and `edge-student-A.pt`) place at most `~0.95` Bayes-optimal probability mass on each token (`0%` acceptance at `0.98`). On `PMC val` (`n=128`), `threshold = 0.90` accepts `47.7%` of single-arm greedy predictions at `57.4%` exact precision, and `threshold = 0.94` accepts `28.9%` at **`86.5%` exact precision** from a single `fp16` greedy pass.
