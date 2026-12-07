"""Batched OCSR verifier and GRPO reward hook for shared-GPU RL loops.

    from lab.grpo_verifier import make_verifier
    verify = make_verifier(ckpt="checkpoints/ouroboros-A.pt", max_batch_size=16)
    rows = verify(["fig1.png", "fig2.png"])  # one dict per input; never drops rows

Also exposes ``lab.grpo_verifier:make_verifier`` (batched callable) and
``lab.grpo_verifier:make_profile_workload`` (``YLM/scripts/profile_gpu.py`` workload factory)
with NVTX ranges (``ocsr_verifier/{reward_hook,preprocess,encode,decode,score}``).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lab.molecule_context import from_prediction
from ouroboros.data.real import fit_to_canvas
from ouroboros.eval.standardize import standard_inchikey, standardize
from ouroboros.infer import DEFAULT_CKPT, DEFAULT_THRESHOLD, InputError, load_checkpoint, open_image


@contextlib.contextmanager
def nvtx_range(name: str, *, enabled: bool = True):
    use_nvtx = enabled and torch.cuda.is_available() and hasattr(torch.cuda, "nvtx")
    if use_nvtx:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if use_nvtx:
            torch.cuda.nvtx.range_pop()


class OCSRVerifier:
    """Small, fixed-budget batched OCSR verifier safe alongside a sleeping rollout engine."""

    def __init__(
        self,
        ckpt: str | Path = DEFAULT_CKPT,
        *,
        device: str | torch.device | None = None,
        dtype: str = "auto",
        int8_cpu: bool = False,
        threshold: float = DEFAULT_THRESHOLD,
        max_batch_size: int = 16,
        nvtx: bool = True,
        model=None,
        image_size: int | None = None,
    ):
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if model is None:
            model, cfg = load_checkpoint(ckpt, device=self.device, apply_int8=False)
            image_size = cfg.get("data", {}).get("image_size", 384)
        else:
            model = copy.deepcopy(model).to(self.device).eval()
            if hasattr(model.encoder, "export"):
                model.encoder = model.encoder.export().to(self.device)

        model_is_fp16 = next(model.parameters()).dtype == torch.float16
        is_already_int8 = any(
            isinstance(m, torch.ao.nn.quantized.dynamic.Linear) for m in model.decoder.modules()
        )
        if dtype == "auto":
            use_fp16 = self.device.type == "cuda" or (
                model_is_fp16 and not (int8_cpu and self.device.type == "cpu")
            )
        elif dtype in ("fp16", "float16"):
            use_fp16 = True
        elif dtype in ("fp32", "float32"):
            use_fp16 = False
        else:
            raise ValueError(f"unknown dtype {dtype!r}; choose auto, fp16, or fp32")

        if use_fp16:
            if not model_is_fp16:
                model = model.half()
        else:
            if model_is_fp16:
                model = model.float()
            if int8_cpu and self.device.type == "cpu" and not is_already_int8:
                model.decoder = torch.ao.quantization.quantize_dynamic(
                    model.decoder, {torch.nn.Linear}, dtype=torch.qint8
                )

        self.model = model
        self.input_dtype = torch.float16 if use_fp16 else torch.float32
        self.image_size = image_size or 384
        self.threshold = threshold
        self.max_batch_size = max_batch_size
        self.nvtx = nvtx

    def _to_tensor(self, img: Image.Image, *, ink_crop: bool = False) -> torch.Tensor:
        canvas = fit_to_canvas(img, self.image_size, ink_crop=ink_crop)
        arr = 1.0 - np.asarray(canvas, dtype=np.float32) / 255.0
        return torch.from_numpy(arr)[None]

    @torch.inference_mode()
    def verify_batch(
        self,
        images: Sequence[str | bytes | bytearray | Path | Image.Image],
        *,
        ids: Sequence[str] | None = None,
        ink_crop: bool = False,
    ) -> list[dict]:
        """Decode images in bounded mini-batches; never drop bad or low-confidence rows."""
        n = len(images)
        if ids is not None and len(ids) != n:
            raise ValueError("ids and images must have the same length")
        if n == 0:
            return []

        results: list[dict | None] = [None] * n
        valid_indices: list[int] = []
        tensors: list[torch.Tensor] = []

        with nvtx_range("ocsr_verifier/preprocess", enabled=self.nvtx):
            for idx, raw in enumerate(images):
                row_id = str(ids[idx]) if ids is not None else f"img_{idx:04d}"
                try:
                    pil = open_image(raw)
                    tensors.append(self._to_tensor(pil, ink_crop=ink_crop))
                    valid_indices.append(idx)
                except InputError as err:
                    results[idx] = {
                        "id": row_id,
                        "smiles": None,
                        "pred_raw": "",
                        "confidence": 0.0,
                        "status": "invalid",
                        "flagged": True,
                        "usable": False,
                        "reasons": [f"input_error:{err}"],
                    }

        m, tok = self.model, self.model.tokenizer
        for start in range(0, len(valid_indices), self.max_batch_size):
            sub_idx = valid_indices[start : start + self.max_batch_size]
            batch = torch.stack(tensors[start : start + self.max_batch_size]).to(
                device=self.device, dtype=self.input_dtype
            )
            with nvtx_range("ocsr_verifier/encode", enabled=self.nvtx):
                enc = m.encode(batch)
            with nvtx_range("ocsr_verifier/decode", enabled=self.nvtx):
                out_ids = m.decoder.greedy(
                    enc.tokens, tok.bos_id, tok.eos_id, padding_mask=enc.padding_mask
                )

            trimmed: list[list[int]] = []
            decoded_smiles: list[str] = []
            for row_tensor in out_ids:
                seq = row_tensor.tolist()
                if tok.eos_id in seq:
                    seq = seq[: seq.index(tok.eos_id) + 1]
                trimmed.append(seq)
                decoded_smiles.append(tok.decode(seq))

            max_t = max((len(seq) for seq in trimmed), default=1) + 1
            pad = tok.pad_id
            score_in = torch.tensor(
                [[tok.bos_id, *seq, *([pad] * (max_t - 1 - len(seq)))] for seq in trimmed],
                dtype=torch.long,
                device=self.device,
            )
            with nvtx_range("ocsr_verifier/score", enabled=self.nvtx):
                sum_logp = m.decoder.score(
                    score_in, enc.tokens, enc.padding_mask, pad_id=pad
                ).tolist()

            for local_pos, orig_idx in enumerate(sub_idx):
                row_id = str(ids[orig_idx]) if ids is not None else f"img_{orig_idx:04d}"
                raw_smi = decoded_smiles[local_pos]
                tok_len = max(len(trimmed[local_pos]), 1)
                conf = math.exp(float(sum_logp[local_pos]) / tok_len)
                low_tok = conf < self.threshold
                ctx = from_prediction(
                    {
                        "id": row_id,
                        "pred": raw_smi,
                        "accepted": "false" if low_tok else "true",
                        "rejection_reason": "low_token_probability" if low_tok else "",
                    }
                )
                results[orig_idx] = {
                    "id": row_id,
                    "smiles": ctx.smiles,
                    "pred_raw": raw_smi,
                    "inchikey": ctx.inchikey,
                    "formula": ctx.formula,
                    "confidence": round(conf, 6),
                    "status": ctx.status,
                    "flagged": ctx.status != "ok",
                    "usable": ctx.usable,
                    "reasons": ctx.reasons,
                }

        return [r for r in results if r is not None]

    def reward_batch(
        self,
        images: Sequence[str | bytes | bytearray | Path | Image.Image],
        proposed_smiles: Sequence[str],
    ) -> list[dict]:
        """Agreement with this verifier's own decode: 1.0 on exact stereo match; flagged abstain.

        This is a model pseudo-label (self-agreement with the OCSR model), not ground truth: a
        policy that learns to copy the verifier's mistakes scores 1.0. Use it as a monitor or for
        distillation. For a training reward against references use ``gold_reward_batch``.
        """
        if len(images) != len(proposed_smiles):
            raise ValueError("images and proposed_smiles must have the same length")
        verified = self.verify_batch(images)
        out: list[dict] = []
        for row, prop in zip(verified, proposed_smiles, strict=True):
            if row["flagged"] or not row["smiles"]:
                out.append(
                    {
                        **row,
                        "reward": 0.0,
                        "abstained": True,
                        "matched": False,
                        "label_source": "model_pseudo_label",
                    }
                )
                continue
            prop_std = standardize(prop)
            matched = bool(prop_std.valid and prop_std.smiles == row["smiles"])
            out.append(
                {
                    **row,
                    "reward": 1.0 if matched else 0.0,
                    "abstained": False,
                    "matched": matched,
                    "label_source": "model_pseudo_label",
                }
            )
        return out


def gold_reward_batch(
    proposed_smiles: Sequence[str | None],
    gold_smiles: Sequence[str],
    *,
    connectivity_credit: float = 0.5,
) -> list[dict]:
    """Ground-truth reward for structure reading, computed against reference SMILES.

    reward = 1.0 when the standard InChIKeys are equal (stereo layers kept),
    ``connectivity_credit`` when only the first InChIKey block (connectivity) matches,
    0.0 otherwise. An unparseable proposal is a gate failure (0.0, ``valid=False``).
    References must come from a training split; never pass evaluation-only references here.
    """
    if len(proposed_smiles) != len(gold_smiles):
        raise ValueError("proposed_smiles and gold_smiles must have the same length")
    out: list[dict] = []
    for prop, gold in zip(proposed_smiles, gold_smiles, strict=True):
        g_std = standardize(gold)
        g_key = standard_inchikey(g_std) if g_std.valid else None
        if g_key is None:
            raise ValueError(f"reference SMILES does not parse: {gold!r}")
        p_std = standardize(prop)
        p_key = standard_inchikey(p_std) if p_std.valid else None
        if p_key is None:
            out.append({"reward": 0.0, "valid": False, "inchikey": False, "connectivity": False})
            continue
        full = p_key == g_key
        conn = p_key.split("-")[0] == g_key.split("-")[0]
        reward = 1.0 if full else (connectivity_credit if conn else 0.0)
        out.append(
            {
                "reward": reward,
                "valid": True,
                "inchikey": full,
                "connectivity": conn,
                "label_source": "reference",
            }
        )
    return out


def make_verifier(
    ckpt: str | Path = DEFAULT_CKPT,
    *,
    device: str | None = None,
    dtype: str = "auto",
    int8_cpu: bool = False,
    threshold: float = DEFAULT_THRESHOLD,
    max_batch_size: int = 16,
    model=None,
    image_size: int | None = None,
) -> Callable[[Sequence], list[dict]]:
    """Factory ``lab.grpo_verifier:make_verifier`` returning a batched callable."""
    verifier = OCSRVerifier(
        ckpt=ckpt,
        device=device,
        dtype=dtype,
        int8_cpu=int8_cpu,
        threshold=threshold,
        max_batch_size=max_batch_size,
        model=model,
        image_size=image_size,
    )
    return verifier.verify_batch


def _render_probe_drawings(size: int, count: int) -> tuple[list[Image.Image], list[str]]:
    """Render deterministic RDKit depictions so GPU/CPU benchmarks decode realistic SMILES."""
    sample_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1",
        "COc1ccc2cc([C@H](C)C(=O)O)ccc2c1",
    ]
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw

        imgs: list[Image.Image] = []
        smiles: list[str] = []
        for i in range(count):
            smi = sample_smiles[i % len(sample_smiles)]
            mol = Chem.MolFromSmiles(smi)
            imgs.append(Draw.MolToImage(mol, size=(size, size)).convert("L"))
            smiles.append(smi)
        return imgs, smiles
    except Exception:
        return [Image.new("L", (size, size), 245) for _ in range(count)], [
            sample_smiles[i % len(sample_smiles)] for i in range(count)
        ]


def benchmark_batch_sizes(
    verifier: OCSRVerifier,
    batch_sizes: Sequence[int] = (1, 4, 8, 16, 32),
    *,
    repeats: int = 2,
    images: Sequence[str | bytes | bytearray | Path | Image.Image] | None = None,
    sleeping_rollout_gb: float = 0.0,
    vram_cap_gb: float | None = None,
) -> list[dict]:
    """Measure img/s and peak CUDA memory across batch sizes (optionally alongside sleeping LLM)."""
    if sleeping_rollout_gb < 0:
        raise ValueError("sleeping_rollout_gb must be >= 0")
    is_cuda = verifier.device.type == "cuda"
    if is_cuda and vram_cap_gb is not None:
        if vram_cap_gb <= 0:
            raise ValueError("vram_cap_gb must be > 0")
        total = torch.cuda.get_device_properties(verifier.device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, (vram_cap_gb * (1024**3)) / total), verifier.device.index or 0
        )

    rollout_buf = None
    sleeping_mb = 0.0
    if is_cuda and sleeping_rollout_gb > 0:
        n_elem = int(round(sleeping_rollout_gb * (1024**3) / 2))
        rollout_buf = torch.zeros(n_elem, dtype=torch.bfloat16, device=verifier.device)
        sleeping_mb = round(rollout_buf.numel() * rollout_buf.element_size() / (1024 * 1024), 2)

    max_bs = max(batch_sizes) if batch_sizes else 1
    if images is not None and len(images) > 0:
        pool = [images[i % len(images)] for i in range(max_bs)]
    else:
        pool = [Image.new("L", (verifier.image_size, verifier.image_size), 245)] * max_bs

    # Warm up once
    _ = verifier.verify_batch([pool[0]])
    if is_cuda:
        torch.cuda.synchronize(verifier.device)

    rows: list[dict] = []
    prev_max = verifier.max_batch_size
    try:
        for bs in batch_sizes:
            verifier.max_batch_size = bs
            inputs = pool[:bs]
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(verifier.device)
                torch.cuda.synchronize(verifier.device)
            t0 = time.perf_counter()
            for _ in range(repeats):
                _ = verifier.verify_batch(inputs)
            if is_cuda:
                torch.cuda.synchronize(verifier.device)
            elapsed = time.perf_counter() - t0
            total_imgs = bs * repeats
            peak_mb = (
                round(torch.cuda.max_memory_allocated(verifier.device) / (1024 * 1024), 2)
                if is_cuda
                else None
            )
            reserved_mb = (
                round(torch.cuda.max_memory_reserved(verifier.device) / (1024 * 1024), 2)
                if is_cuda
                else None
            )
            row = {
                "batch_size": bs,
                "device": str(verifier.device),
                "img_per_s": round(total_imgs / max(elapsed, 1e-9), 2),
                "ms_per_image": round(1000.0 * elapsed / max(total_imgs, 1), 2),
                "peak_cuda_mb": peak_mb,
            }
            if is_cuda and peak_mb is not None:
                row["peak_reserved_cuda_mb"] = reserved_mb
                row["sleeping_rollout_mb"] = sleeping_mb
                row["verifier_cuda_mb"] = round(max(0.0, peak_mb - sleeping_mb), 2)
            rows.append(row)
    finally:
        verifier.max_batch_size = prev_max
        del rollout_buf
    return rows


def make_profile_workload(
    *,
    torch=torch,
    device: str | torch.device = "cuda",
    dtype: str | torch.dtype | None = None,
    ckpt: str | Path | None = None,
    batch_size: int | None = None,
    sleeping_rollout_gb: float | None = None,
) -> dict:
    """Factory ``lab.grpo_verifier:make_profile_workload`` for ``YLM/scripts/profile_gpu.py``.

    Accepts ``(torch=, device=, dtype=)`` as passed by ``profile_gpu.load_workload`` and
    optional environment overrides:
      - ``OUROBOROS_PROFILE_CKPT``: checkpoint path (falls back to ``DEFAULT_CKPT`` if present,
        else builds a small baseline probe model so CPU smoke/dry runs work offline).
      - ``OUROBOROS_PROFILE_BATCH_SIZE``: verifier batch size per step (default: ``16``).
      - ``OUROBOROS_PROFILE_SLEEPING_GB``: resident BF16 reservation in GiB (default: ``0.0``).
    """
    dev = torch.device(device)
    bs = int(batch_size or os.environ.get("OUROBOROS_PROFILE_BATCH_SIZE", "16"))
    sleep_gb = (
        float(sleeping_rollout_gb)
        if sleeping_rollout_gb is not None
        else float(os.environ.get("OUROBOROS_PROFILE_SLEEPING_GB", "0.0"))
    )
    if dtype in (torch.float16, torch.bfloat16, "fp16", "bf16", "float16"):
        ver_dtype = "fp16" if dev.type == "cuda" else "fp32"
    elif dtype in (torch.float32, "fp32", "float32"):
        ver_dtype = "fp32"
    else:
        ver_dtype = "auto"

    rollout_buf = None
    if dev.type == "cuda" and sleep_gb > 0:
        n_elem = int(round(sleep_gb * (1024**3) / 2))
        rollout_buf = torch.zeros(n_elem, dtype=torch.bfloat16, device=dev)

    ckpt_env = ckpt or os.environ.get("OUROBOROS_PROFILE_CKPT")
    ckpt_path = Path(ckpt_env) if ckpt_env else Path(DEFAULT_CKPT)
    if ckpt_path.exists():
        verifier = OCSRVerifier(
            ckpt=ckpt_path,
            device=dev,
            dtype=ver_dtype,
            max_batch_size=bs,
            nvtx=True,
        )
    else:
        from ouroboros.probe import _build_small_probe_model

        probe_model, probe_cfg = _build_small_probe_model("baseline", size=64)
        verifier = OCSRVerifier(
            model=probe_model,
            image_size=probe_cfg["data"]["image_size"],
            device=dev,
            dtype=ver_dtype,
            max_batch_size=bs,
            nvtx=True,
        )

    imgs, targets = _render_probe_drawings(verifier.image_size, bs)
    param_bytes = sum(p.numel() * p.element_size() for p in verifier.model.parameters())
    input_bytes = bs * verifier.image_size * verifier.image_size * (
        2 if verifier.input_dtype == torch.float16 else 4
    )

    def step() -> None:
        _ = rollout_buf  # keep resident sleeping rollout buffer alive across profiled steps
        with nvtx_range("ocsr_verifier/reward_hook", enabled=verifier.nvtx):
            out = verifier.reward_batch(imgs, targets)
        if len(out) != bs:
            raise RuntimeError(f"verifier dropped rows: expected {bs}, got {len(out)}")

    return {
        "step": step,
        "items_per_step": bs,
        "flops_per_step": None,
        "bytes_per_step": param_bytes + input_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images", nargs="*", help="images to verify")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--max-batch-size", type=int, default=16)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--benchmark-batches", type=int, nargs="*", default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--sleeping-rollout-gb", type=float, default=0.0,
                    help="allocate resident BF16 tensor (GiB) simulating a sleeping rollout LLM")
    ap.add_argument("--vram-cap-gb", type=float, default=None,
                    help="enforce per-process CUDA memory cap (GiB)")
    ap.add_argument("--shards", default=None,
                    help="optional shard root for real-image benchmark inputs")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=None, help="optional JSON output file")
    a = ap.parse_args(argv)

    verifier = OCSRVerifier(
        ckpt=a.ckpt, max_batch_size=a.max_batch_size, threshold=a.threshold
    )
    if a.benchmark_batches is not None:
        sizes = a.benchmark_batches or [1, 4, 8, 16, 32, 64]
        bench_imgs = None
        if a.shards:
            from ouroboros.data.loader import ShardDataset

            max_n = max(sizes)
            with ShardDataset(a.shards, a.split, max_samples=max_n) as ds:
                bench_imgs = [
                    ds._read(shard, entry["png"]) for shard, entry in ds.entries[:max_n]
                ]
        else:
            bench_imgs, _ = _render_probe_drawings(verifier.image_size, max(sizes))
        rows = benchmark_batch_sizes(
            verifier,
            sizes,
            repeats=a.repeats,
            images=bench_imgs,
            sleeping_rollout_gb=a.sleeping_rollout_gb,
            vram_cap_gb=a.vram_cap_gb,
        )
        payload = json.dumps(rows, indent=2) + "\n"
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(payload, encoding="utf-8")
        print(payload, end="")
        return 0
    out = verifier.verify_batch(a.images)
    text = json.dumps(out, indent=2) + "\n"
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
