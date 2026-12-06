# Edge Student Quantization & Latency (`edge-quantize`)

Measured CPU (`int8` dynamic decoder `Linear` quantization in `ouroboros.infer`) and GPU (`fp16` checkpoint export) receipts for the distilled single-model students (`edge-student-A` and pure-PyTorch `edge-student-C-pure`) on UCLA Hoffman2 (`NVIDIA L40S` GPU, `AMD EPYC 9634` CPU).

## 1. Accuracy & checkpoint size (`PMC val`, `n = 963`)

Receipts in [`quantize_student_cpu_int8.json`](quantize_student_cpu_int8.json), [`quantize_student_gpu_fp16.json`](quantize_student_gpu_fp16.json), [`quantize_student_C_cpu_int8.json`](quantize_student_C_cpu_int8.json), and [`quantize_student_C_gpu_fp16.json`](quantize_student_C_gpu_fp16.json):

| Model & precision | Checkpoint size | `PMC val` exact (`n=963`) | `has_stereo` (`n=259`) | Exact drop vs `fp32` | Canonical SMILES agreement |
|---|---:|---:|---:|---:|---:|
| `edge-student-A` (`fp32`) | `173.2 MB` | `40.29%` | `11.20%` | — | — |
| **`edge-student-A` (`int8-dynamic`, CPU)** | `173.2 MB` | **`40.60%`** | `11.20%` | **`-0.31 pp` (+3 imgs)** | `94.08%` |
| **`edge-student-A-fp16` (`fp16`, GPU)** | **`87.0 MB` (`0.50x`)** | **`40.29%`** | `11.20%` | **`0.00 pp`** | **`99.58%`** |
| `edge-student-C-pure` (`fp32`) | `160.8 MB` | `31.46%` | `10.81%` | — | — |
| **`edge-student-C-pure` (`int8-dynamic`, CPU)** | `160.8 MB` | **`31.78%`** | **`12.36%`** | **`-0.21 pp` (+2 imgs)** | `92.11%` |
| **`edge-student-C-pure-fp16` (`fp16`, GPU)** | **`80.5 MB` (`0.50x`)** | **`31.46%`** | `10.81%` | **`0.00 pp`** | **`99.17%`** |

## 2. Phase-level & single-image latency (`scripts/profile_infer.py`, `ouroboros.infer`)

Receipts in [`infer_student_cpu_fp32.json`](infer_student_cpu_fp32.json), [`infer_student_cpu_int8.json`](infer_student_cpu_int8.json), [`infer_student_gpu_fp16_cap24gb.json`](infer_student_gpu_fp16_cap24gb.json), [`infer_student_gpu_fp16_cap8gb_orin.json`](infer_student_gpu_fp16_cap8gb_orin.json), [`infer_teacher_gpu_ac_beam5_cap24gb.json`](infer_teacher_gpu_ac_beam5_cap24gb.json), and [`single_image_latency.json`](single_image_latency.json):

| Mode | Batch | Mean `ms/img` (`p50`) | Throughput (`img/s`) | Peak CUDA VRAM (alloc / reserved) |
|---|---:|---:|---:|---:|
| CPU 1-thread `fp32` (`OCSRPredictor`) | 1 | `431.2 ms` (`407.7 ms`) | `2.32` | — |
| **CPU 1-thread `int8-dynamic` (`OCSRPredictor`)** | **1** | **`227.5 ms` (`219.6 ms`, `1.86x`)** | **`4.40`** | — |
| **CPU 4-thread `int8-dynamic` (`OCSRPredictor`)** | **1** | **`129.1 ms` (`123.0 ms`, `2.38x`)** | **`7.75`** | — |
| GPU `L40S` `fp16` (`8 GiB` Orin Nano cap) | 8 | `14.75 ms` | `67.80` | `0.17 GiB` / `0.21 GiB` |
| **GPU `L40S` `fp16` (`24 GiB` cap)** | **32** | **`4.80 ms`** | **`208.33`** | **`0.43 GiB` / `0.53 GiB`** |
| Teacher `AC` beam-5 (`24 GiB` cap) | 32 | `36.82 ms` | `27.16` | `2.57 GiB` / `2.91 GiB` |
