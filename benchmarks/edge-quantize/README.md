# Distilled Student Quantization & Edge Inference Profiling (`CPU` + Single `GPU`)

Quantization parity and inference latency/memory benchmarks for Issue `#81` on the distilled single-arm greedy student (`edge-student-A.pt`, `43.27M` params; see [`benchmarks/edge-distill/`](../edge-distill/)).

## Hardware disclosure (`hardware_and_provenance.json`)

Per Issue `#81` (*"After the student from the issue above exists, test it on a rented 24GB GPU first; no hardware purchase in this plan"*), no physical Jetson Orin Nano Super was purchased. All measurements below were recorded on UCLA Hoffman2 node `g19`:

- **CPU:** `AMD EPYC 9634` (`8` allocated cores; profiled at `1`, `4`, and `8` PyTorch threads with `CUDA_VISIBLE_DEVICES=""`).
- **Single GPU:** `NVIDIA L40S` (`44.39 GiB` physical HBM, PyTorch `2.11.0+cu128`), tested with explicit per-process CUDA memory caps (`--max-vram-gb 24.0` for a rented 24 GB GPU budget and `--max-vram-gb 8.0` to verify Jetson Orin Nano Super 8 GB unified-memory headroom).

## 1. Validation quantization parity (`lab/quantize.py`, `PMC val`, `n = 963`)

Full reports in [`quantize_student_cpu_int8.json`](quantize_student_cpu_int8.json) and [`quantize_student_gpu_fp16.json`](quantize_student_gpu_fp16.json):

| Device & method | Artifact (`bytes`, `SHA-256` prefix) | `PMC val` exact (`n=963`) | `has_stereo` (`n=259`) | `InChIKey` | RDKit valid | Mean Tanimoto | Exact drop vs `fp32` | Canonical SMILES agreement | Shard `img/s` (`ms/img`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU `fp32` (8 threads, `bs=16`) | `edge-student-A.pt` (`173.2 MB`, `03f54b5c...`) | `40.29%` (388/963) | `11.20%` | `42.26%` | `86.40%` | `0.6539` | — | — | `15.74` (`63.55 ms`) |
| **CPU `int8-dynamic`** (decoder `Linear`) | `edge-student-A-int8.pt` (`173.9 MB`, `c4b9...`) | **40.39%** (389/963) | **11.58%** | **42.26%** | **86.50%** | **0.6543** | **`-0.10 pp` (+1 img)** | **93.35%** | **`22.55`** (`44.35 ms`, **`1.43x`**) |
| GPU `fp32` (`L40S`, `bs=32`) | `edge-student-A.pt` (`173.2 MB`, `03f54b5c...`) | `40.29%` (388/963) | `11.20%` | `42.26%` | `86.50%` | `0.6542` | — | — | `157.80` (`6.34 ms`) |
| **GPU `fp16`** (`L40S`, `bs=32`) | `edge-student-A-fp16.pt` (**`87.0 MB`**, `50e8ba18...`) | **40.29%** (388/963) | **11.20%** | **42.26%** | **86.40%** | **0.6540** | **`0.00 pp`** | **99.69%** | **`162.72`** (`6.15 ms`, **`1.03x`**) |

Both `int8-dynamic` on CPU and `fp16` on GPU preserve full exact-match and stereochemistry accuracy (`<= 0.00 pp` drop), while `fp16` halves checkpoint size from `173.2 MB` to `87.0 MB`.

## 2. Phase-level inference profiling (`scripts/profile_infer.py`, `PMC val`)

JSON receipts: [`infer_student_cpu_fp32.json`](infer_student_cpu_fp32.json), [`infer_student_cpu_int8.json`](infer_student_cpu_int8.json), [`infer_student_gpu_fp32_cap24gb.json`](infer_student_gpu_fp32_cap24gb.json), [`infer_student_gpu_fp16_cap24gb.json`](infer_student_gpu_fp16_cap24gb.json), [`infer_student_gpu_fp16_cap8gb_orin.json`](infer_student_gpu_fp16_cap8gb_orin.json), and [`infer_teacher_gpu_ac_beam5_cap24gb.json`](infer_teacher_gpu_ac_beam5_cap24gb.json).

| Profile run | Device / VRAM cap | Batch | Samples | Encoder `ms/img` | Decode `ms/img` | Total `ms/img` | Throughput (`img/s`) | Peak allocated / reserved VRAM | Fits `24 GiB` / `8 GiB`? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `student_cpu_fp32` | CPU (4 threads) | 16 | 128 | `36.25` | `53.29` | `89.54` | `11.17` | — | — |
| **`student_cpu_int8`** | **CPU (4 threads)** | **16** | **128** | `35.87` | **`27.91` (`1.91x`)** | **`63.78`** | **`15.68` (`1.40x`)** | — | — |
| `student_gpu_fp32_cap24gb` | `L40S` (`24 GiB` cap) | 32 | 256 | `0.42` | `4.57` | `4.99` | `200.23` | `0.77 GiB` / `1.03 GiB` | Yes / Yes |
| **`student_gpu_fp16_cap24gb`** | **`L40S` (`24 GiB` cap)** | **32** | **256** | **`0.19` (`2.25x`)** | `4.61` | **`4.80`** | **`208.33`** | **`0.43 GiB` / `0.53 GiB`** | **Yes / Yes** |
| **`student_gpu_fp16_cap8gb_orin`** | **`L40S` (`8 GiB` cap)** | **8** | **256** | **`0.25`** | `14.50` | **`14.75`** | **`67.80`** | **`0.17 GiB` / `0.21 GiB`** | **Yes / Yes** |
| `teacher_gpu_ac_beam5_cap24gb` | `L40S` (`24 GiB` cap) | 32 | 256 | `2.47` | `34.35` | `36.82` | `27.16` | `2.57 GiB` / `2.91 GiB` | Yes / Yes |

## 3. Single-image request latency (`OCSRPredictor`, `batch=1`, `n = 100` `PMC val` images)

From [`single_image_latency.json`](single_image_latency.json):

| Mode (`batch = 1`) | Mean `ms` | `p50 ms` | `p90 ms` | `img/s` | Peak CUDA VRAM |
|---|---:|---:|---:|---:|---:|
| CPU 1-thread `fp32` | `431.18` | `407.72` | `578.61` | `2.32` | — |
| **CPU 1-thread `int8-dynamic`** | **`227.50`** | **`219.62` (`1.86x`)** | **`280.01`** | **`4.40` (`1.90x`)** | — |
| CPU 4-thread `fp32` | `313.81` | `292.93` | `448.05` | `3.19` | — |
| **CPU 4-thread `int8-dynamic`** | **`129.07`** | **`123.00` (`2.38x`)** | **`175.75`** | **`7.75` (`2.43x`)** | — |
| GPU `L40S` `fp32` (`bs=1`) | `60.21` | `54.21` | `100.83` | `16.61` | `249.1 MB` |
| **GPU `L40S` `fp16` (`bs=1`)** | **`59.95`** | **`53.83`** | **`100.37`** | **`16.68`** | **`130.6 MB` (`1.91x` smaller)** |

## 4. Edge feasibility assessment (24 GB GPU & Jetson Orin Nano Super 8 GB)

- **Rented 24 GB GPU (RTX 4090 / L4 class):** at `batch=32`, `edge-student-A-fp16.pt` peaks at **`0.43 GiB` allocated (`0.53 GiB` reserved, `2.2%` of 24 GiB)** and decodes **`208.3 img/s`**, leaving `> 23 GiB` free for co-hosted vision/LLM services.
- **Jetson Orin Nano Super (8 GB unified LPDDR5, 67 sparse INT8 TOPS / ~33.5 dense FP16 TFLOPS, 102 GB/s):** under an enforced `8.0 GiB` CUDA cap, `fp16` inference uses **`130.6 MB` (`0.13 GiB`) at `batch=1`** and **`187.8 MB` allocated (`220.2 MB` reserved, `2.7%` of 8 GiB) at `batch=8`**, leaving `> 7.5 GB` unified memory for Ubuntu/JetPack, camera capture, and robot control processes. Even CPU-only `int8-dynamic` (`123 ms` p50 at 4 threads, `220 ms` p50 at 1 thread) is fast enough for interactive single-reagent label checks without a discrete GPU.

## 5. Pure-PyTorch `edge-student-C-pure` quantization (`quantize_student_C_*.json`)

Quantizing the pure-PyTorch `C8` student (`edge-student-C-pure.pt`, zero `escnn` dependency; see [`quantize_student_C_cpu_int8.json`](quantize_student_C_cpu_int8.json) and [`quantize_student_C_gpu_fp16.json`](quantize_student_C_gpu_fp16.json)) preserves accuracy on both CPU and GPU:

| Device & method | Artifact (`bytes`, `SHA-256` prefix) | `PMC val` exact (`n=963`) | `has_stereo` (`n=259`) | Exact drop vs `fp32` | Canonical SMILES agreement | Shard `img/s` (`ms/img`) |
|---|---|---:|---:|---:|---:|---:|
| CPU `fp32` (8 threads, `bs=16`) | `edge-student-C-pure.pt` (`160.8 MB`, `3bb3f07e...`) | `31.57%` | `10.81%` | — | — | `7.04` (`142.09 ms`) |
| **CPU `int8-dynamic`** (decoder `Linear`) | `edge-student-C-pure-int8.pt` (`160.8 MB`, `1bf320be...`) | **31.78%** | **12.36%** | **`-0.21 pp` (+2 imgs)** | **92.11%** | **`8.90`** (`112.35 ms`, **`1.27x`**) |
| GPU `fp32` (`L40S`, `bs=32`) | `edge-student-C-pure.pt` (`160.8 MB`, `3bb3f07e...`) | `31.46%` | `10.81%` | — | — | `157.43` (`6.35 ms`) |
| **GPU `fp16`** (`L40S`, `bs=32`) | `edge-student-C-pure-fp16.pt` (**`80.5 MB`**, `ab929f7a...`) | **31.46%** | **10.81%** | **`0.00 pp`** | **99.17%** | `115.94` (`8.63 ms`) |
