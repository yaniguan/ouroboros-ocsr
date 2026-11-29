#!/usr/bin/env python3
"""Round 04 (`R04`) Benchmark: `DecoderKVCache` & Vectorized Tensor O(2) Stereo Registration.

Measures exact Before vs After latency (`ms/img`) and numerical/accuracy parity for:
  1. `DecoderKVCache` (`use_kv_cache=False` full-prefix recomputation vs `use_kv_cache=True`
     static per-image cross-KV + incremental self-KV + grouped-beam cross-attention + tracked
     beam hidden states for `TokenAtomCIPHead`), across greedy and `beam=5` decoding.
  2. Vectorized batched `[2 * N_angles, N_points, 2]` tensor `O(2)` registration + `F.grid_sample`
     (`vectorized=False` sequential Python angle/reflection loops vs `vectorized=True`) on
     `chiral_200` (`0°` and `90°`) across `v3-stereo-A` and `v3-stereo-C-pure`.

Strict benchmark rule (`DATA.md`):
  `frozen-test-v2` is NEVER loaded or touched. Only `benchmarks/stereo-mirror/chiral_200.tsv` is
  evaluated.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ouroboros.decode.stereo_align import (
    _batched_o2_register_tasks,
    _bilinear_sample_2d,
    _build_o2_matrices,
    _candidate_2d_skeletons,
    _LayoutRegTask,
    _moments_2d_batch,
    _smooth_ink_grid_batch,
    align_smiles_with_stereo_head,
    chiral_tetrahedral_atoms,
    clear_stereo_align_caches,
    register_mol_2d_to_image,
)
from ouroboros.decode.tokenizer import SmilesTokenizer
from ouroboros.demo.rotation import tiny_config
from ouroboros.eval.standardize import standardize
from ouroboros.infer import load_checkpoint
from ouroboros.model import OCSRModel, build_model
from ouroboros.provenance import file_sha256
from ouroboros.weights import has_escnn
from scripts.eval_mirror_pairs import (
    DEFAULT_SMILES_FILE,
    ChiralPairItem,
    build_chiral_pair_items,
    evaluate_mirror_pairs,
    read_chiral_list,
)
from scripts.train_atom_cip_v4_gpu import SMOKE_SMILES, ensure_v3_checkpoints

ROOT = Path(__file__).resolve().parents[1]


def _assert_not_frozen_test(path: Path | str) -> None:
    s = str(path).lower().replace("-", "_")
    if "frozen_test" in s:
        raise ValueError(f"STRICT BENCHMARK RULE VIOLATION: refusing to touch {path}")


def _hardware_info(threads: int) -> dict[str, Any]:
    info: dict[str, Any] = {
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu_threads": threads,
        "cuda_available": bool(torch.cuda.is_available()),
        "escnn_available": bool(has_escnn()),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["vram_gib"] = round(props.total_memory / (1024**3), 2)
    return info


@torch.no_grad()
def benchmark_kv_cache_on_model(
    model: OCSRModel,
    images: torch.Tensor,
    *,
    batch_size_greedy: int = 8,
    batch_size_beam: int = 4,
    beam_size: int = 5,
    max_len: int = 128,
) -> dict[str, Any]:
    """Compare `use_kv_cache=False` vs `use_kv_cache=True` on greedy and `beam=5`."""
    model.eval()
    tok = model.tokenizer
    n_greedy = min(images.shape[0], 24)
    n_beam = min(images.shape[0], 12)
    greedy_imgs = images[:n_greedy]
    beam_imgs = images[:n_beam]

    # Warmup encoder + decoder
    _ = model.generate(greedy_imgs[:2], max_len=32, align_mode="none", use_kv_cache=True)

    # Time encoder once and keep pre-encoded memory to isolate exact decoder speedup
    t0 = time.perf_counter()
    enc_batches_greedy = []
    for start in range(0, n_greedy, batch_size_greedy):
        enc_g = model.encode(greedy_imgs[start : start + batch_size_greedy])
        enc_batches_greedy.append((enc_g.tokens, enc_g.padding_mask))
    t_encode_greedy_ms = (time.perf_counter() - t0) * 1e3 / n_greedy

    enc_batches_beam = []
    for start in range(0, n_beam, batch_size_beam):
        enc_b = model.encode(beam_imgs[start : start + batch_size_beam])
        enc_batches_beam.append((enc_b.tokens, enc_b.padding_mask))

    # 1. Greedy decoder-only: Before (use_kv_cache=False) vs After (use_kv_cache=True)
    max_logit_diff = 0.0
    t0 = time.perf_counter()
    ids_g_before, logits_g_before = [], []
    for mem_b, mask_b in enc_batches_greedy:
        ids_b, step_l_b = model.decoder.greedy(
            mem_b,
            tok.bos_id,
            tok.eos_id,
            max_len=max_len,
            padding_mask=mask_b,
            use_kv_cache=False,
            return_step_logits=True,
        )
        ids_g_before.append(ids_b)
        logits_g_before.append(step_l_b)
    t_greedy_dec_before_ms = (time.perf_counter() - t0) * 1e3 / n_greedy

    t0 = time.perf_counter()
    ids_g_after, logits_g_after = [], []
    for mem_b, mask_b in enc_batches_greedy:
        ids_a, step_l_a = model.decoder.greedy(
            mem_b,
            tok.bos_id,
            tok.eos_id,
            max_len=max_len,
            padding_mask=mask_b,
            use_kv_cache=True,
            return_step_logits=True,
        )
        ids_g_after.append(ids_a)
        logits_g_after.append(step_l_a)
    t_greedy_dec_after_ms = (time.perf_counter() - t0) * 1e3 / n_greedy

    smis_g_before: list[str] = []
    smis_g_after: list[str] = []
    mean_steps_greedy = 0.0
    total_rows = 0
    for ib, ia, lb, la in zip(
        ids_g_before, ids_g_after, logits_g_before, logits_g_after, strict=True
    ):
        min_t = min(lb.shape[1], la.shape[1])
        max_logit_diff = max(max_logit_diff, float((lb[:, :min_t] - la[:, :min_t]).abs().max()))
        mean_steps_greedy += float(ia.shape[1]) * ia.shape[0]
        total_rows += ia.shape[0]
        smis_g_before.extend(tok.decode(r) for r in ib.tolist())
        smis_g_after.extend(tok.decode(r) for r in ia.tolist())
    mean_steps_greedy /= max(total_rows, 1)
    greedy_smiles_match = sum(a == b for a, b in zip(smis_g_before, smis_g_after, strict=True))

    t_greedy_e2e_before_ms = t_encode_greedy_ms + t_greedy_dec_before_ms
    t_greedy_e2e_after_ms = t_encode_greedy_ms + t_greedy_dec_after_ms

    # 2. Beam=5 decoder-only & end-to-end: Before (use_kv_cache=False) vs After (use_kv_cache=True)
    t0 = time.perf_counter()
    beams_before = []
    for mem_b, mask_b in enc_batches_beam:
        beams_before.extend(
            model.decoder.beam(
                mem_b,
                tok.bos_id,
                tok.eos_id,
                beam_size=beam_size,
                max_len=max_len,
                padding_mask=mask_b,
                use_kv_cache=False,
            )
        )
    t_beam_dec_before_ms = (time.perf_counter() - t0) * 1e3 / n_beam

    t0 = time.perf_counter()
    beams_after = []
    for mem_b, mask_b in enc_batches_beam:
        beams_after.extend(
            model.decoder.beam(
                mem_b,
                tok.bos_id,
                tok.eos_id,
                beam_size=beam_size,
                max_len=max_len,
                padding_mask=mask_b,
                use_kv_cache=True,
            )
        )
    t_beam_dec_after_ms = (time.perf_counter() - t0) * 1e3 / n_beam

    beam_top1_match = 0
    beam_allk_match = 0
    max_beam_lp_diff = 0.0
    for hb, ha in zip(beams_before, beams_after, strict=True):
        sb = [tok.decode(ids) for ids, _ in hb]
        sa = [tok.decode(ids) for ids, _ in ha]
        if sb[0] == sa[0]:
            beam_top1_match += 1
        if sb == sa:
            beam_allk_match += 1
            for (_, lpb), (_, lpa) in zip(hb, ha, strict=True):
                max_beam_lp_diff = max(max_beam_lp_diff, abs(float(lpb) - float(lpa)))

    t_beam_e2e_before_ms = t_encode_greedy_ms + t_beam_dec_before_ms
    t_beam_e2e_after_ms = t_encode_greedy_ms + t_beam_dec_after_ms

    return {
        "n_images_greedy": n_greedy,
        "n_images_beam": n_beam,
        "beam_size": beam_size,
        "max_len": max_len,
        "mean_decoded_steps": round(mean_steps_greedy, 2),
        "greedy": {
            "decoder_only_before_ms_per_img": round(t_greedy_dec_before_ms, 3),
            "decoder_only_after_ms_per_img": round(t_greedy_dec_after_ms, 3),
            "decoder_only_speedup_x": round(
                t_greedy_dec_before_ms / max(t_greedy_dec_after_ms, 1e-6), 2
            ),
            "end_to_end_before_ms_per_img": round(t_greedy_e2e_before_ms, 3),
            "end_to_end_after_ms_per_img": round(t_greedy_e2e_after_ms, 3),
            "end_to_end_speedup_x": round(
                t_greedy_e2e_before_ms / max(t_greedy_e2e_after_ms, 1e-6), 2
            ),
            "max_step_logit_abs_diff": float(f"{max_logit_diff:.3e}"),
            "smiles_exact_parity_rate": round(greedy_smiles_match / max(n_greedy, 1), 6),
            "smiles_exact_parity_count": f"{greedy_smiles_match}/{n_greedy}",
        },
        "beam5": {
            "decoder_only_before_ms_per_img": round(t_beam_dec_before_ms, 3),
            "decoder_only_after_ms_per_img": round(t_beam_dec_after_ms, 3),
            "decoder_only_speedup_x": round(
                t_beam_dec_before_ms / max(t_beam_dec_after_ms, 1e-6), 2
            ),
            "end_to_end_before_ms_per_img": round(t_beam_e2e_before_ms, 3),
            "end_to_end_after_ms_per_img": round(t_beam_e2e_after_ms, 3),
            "end_to_end_speedup_x": round(
                t_beam_e2e_before_ms / max(t_beam_e2e_after_ms, 1e-6), 2
            ),
            "top1_smiles_parity_rate": round(beam_top1_match / max(n_beam, 1), 6),
            "all_beams_smiles_parity_rate": round(beam_allk_match / max(n_beam, 1), 6),
            "max_beam_logprob_abs_diff": float(f"{max_beam_lp_diff:.3e}"),
        },
    }


@torch.no_grad()
def benchmark_o2_bipartite_and_chiral200(
    model: OCSRModel,
    items: list[ChiralPairItem],
    *,
    angles: tuple[int, ...] = (0, 90),
    batch_size: int = 25,
) -> dict[str, Any]:
    """Measure scalar vs vectorized O(2) bipartite latency + exact `chiral_200` 0/90 deg parity."""
    model.eval()
    n_pairs = len(items)
    n_drawings = 2 * n_pairs
    norm_stack = torch.stack([it.img_normal for it in items])
    mirr_stack = torch.stack([it.img_mirror for it in items])
    imgs_0 = torch.cat([norm_stack, mirr_stack], dim=0)

    # Precompute encoder + greedy decoded SMILES + SpatialStereoHead heatmaps once per angle
    # (0 and 90 deg, 400 drawings each) since greedy KV-cache parity is already verified 100%,
    # then run full `evaluate_mirror_pairs` scoring on BOTH scalar (`vectorized=False`) and
    # vectorized (`vectorized=True`) O(2) bipartite registration across all 800 drawings!
    by_ang_cache: dict[int, tuple[torch.Tensor, list[str], torch.Tensor, float]] = {}
    for ang in angles:
        k_rot = (int(ang) // 90) % 4
        imgs_ang = imgs_0 if k_rot == 0 else torch.rot90(imgs_0, k=k_rot, dims=(-2, -1))
        t_enc_dec0 = time.perf_counter()
        smis_ang: list[str] = []
        hlogs_ang: list[torch.Tensor] = []
        for start in range(0, n_drawings, batch_size):
            chunk = imgs_ang[start : start + batch_size]
            enc, h_log, _ = model._encode_full(chunk)
            if h_log is None and model.stereo_head is not None and enc.spatial is not None:
                h_log, _, _ = model.stereo_head.forward_features(enc.spatial)
            assert h_log is not None
            out_ids = model.decoder.greedy(
                enc.tokens,
                model.tokenizer.bos_id,
                model.tokenizer.eos_id,
                padding_mask=enc.padding_mask,
                use_kv_cache=True,
            )
            smis_ang.extend(model.tokenizer.decode(r) for r in out_ids.tolist())
            hlogs_ang.append(h_log)
        t_enc_dec_s = time.perf_counter() - t_enc_dec0
        by_ang_cache[int(ang)] = (imgs_ang, smis_ang, torch.cat(hlogs_ang, dim=0), t_enc_dec_s)

    _, raw_smis_0, head_logits_0, _ = by_ang_cache[int(angles[0])]

    # Pure O(2) registration kernel timing on active chiral molecules
    reg_samples: list[tuple[Any, list[int], torch.Tensor, torch.Tensor]] = []
    for idx_d in range(min(n_drawings, 80)):
        smi_d = raw_smis_0[idx_d]
        if "@" not in smi_d:
            continue
        std_d = standardize(smi_d)
        if not std_d.valid or std_d.mol is None:
            continue
        c_idxs = chiral_tetrahedral_atoms(std_d.mol)
        if c_idxs:
            reg_samples.append(
                (std_d.mol, c_idxs, imgs_0[idx_d], torch.sigmoid(head_logits_0[idx_d].float()))
            )

    # Warmup O(2) tables
    if reg_samples:
        m0, c0, im0, sp0 = reg_samples[0]
        _ = register_mol_2d_to_image(m0, c0, image=im0, stereo_probs=sp0, vectorized=True)

    t0 = time.perf_counter()
    uv_scalar_list = [
        register_mol_2d_to_image(m, c, image=im, stereo_probs=sp.numpy(), vectorized=False)
        for m, c, im, sp in reg_samples
    ]
    t_reg_scalar_ms = (time.perf_counter() - t0) * 1e3 / max(len(reg_samples), 1)

    clear_stereo_align_caches()
    t0 = time.perf_counter()
    uv_vec_cold_list = [
        register_mol_2d_to_image(m, c, image=im, stereo_probs=sp, vectorized=True)
        for m, c, im, sp in reg_samples
    ]
    t_reg_vec_cold_ms = (time.perf_counter() - t0) * 1e3 / max(len(reg_samples), 1)

    t0 = time.perf_counter()
    for m, c, im, sp in reg_samples:
        _ = register_mol_2d_to_image(m, c, image=im, stereo_probs=sp, vectorized=True)
    t_reg_vec_warm_ms = (time.perf_counter() - t0) * 1e3 / max(len(reg_samples), 1)

    max_uv_diff = 0.0
    for u_s, u_v in zip(uv_scalar_list, uv_vec_cold_list, strict=True):
        if u_s is not None and u_v is not None:
            max_uv_diff = max(max_uv_diff, float(np.abs(u_s - u_v).max()))

    # Direct O(2) pose-scoring kernel timing (scalar Python angle/reflection loop vs batched tensor)
    pose_tasks: list[_LayoutRegTask] = []
    if reg_samples:
        rs_imgs_t = torch.stack([im for _, _, im, _ in reg_samples], dim=0)
        rs_sal_t = torch.stack(
            [torch.maximum(sp[0], sp[1])[None] for _, _, _, sp in reg_samples], dim=0
        )
        ic_t, ir_t, _ = _moments_2d_batch(rs_imgs_t, floor=0.08)
        ink_96_t = _smooth_ink_grid_batch(rs_imgs_t, target_res=96)
        ink_96_np = ink_96_t[:, 0].cpu().numpy()
        sal_np_arr = rs_sal_t[:, 0].cpu().numpy()
        for s_i, (m, c, _im, _sp) in enumerate(reg_samples):
            c_arr = np.asarray(c, dtype=np.int64)
            for axy, sxy in _candidate_2d_skeletons(m, use_cache=True):
                mu = sxy.mean(axis=0, keepdims=True)
                s0 = sxy - mu
                a0 = axy - mu
                s_rms = float(np.sqrt(float((s0**2).mean()) + 1e-8))
                pose_tasks.append(
                    _LayoutRegTask(
                        mol_slot=s_i,
                        skel_0=s0,
                        chiral_0=a0[c_arr],
                        center_uv=ic_t[s_i].numpy(),
                        base_scale=float(ir_t[s_i]) / max(s_rms, 1e-5),
                        primary_idx=s_i,
                        has_salience_bonus=True,
                    )
                )

        # Warmup batched tensor O(2) sweep
        _ = _batched_o2_register_tasks(pose_tasks[:4], ink_96_t, rs_sal_t, n_slots=len(reg_samples))
        t0 = time.perf_counter()
        _ = _batched_o2_register_tasks(pose_tasks, ink_96_t, rs_sal_t, n_slots=len(reg_samples))
        t_pose_vec_ms = (time.perf_counter() - t0) * 1e3 / max(len(reg_samples), 1)

        # Scalar Python angle/reflection pose-scoring loop on the exact same precomputed tasks
        c_ang = np.arange(0, 360, 5, dtype=np.float32)
        c_mats = _build_o2_matrices(c_ang, (1.0, -1.0))
        f_dth = np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0], dtype=np.float32)
        s_grid = np.array(
            [(dx, dy) for dx in (-0.012, 0.0, 0.012) for dy in (-0.012, 0.0, 0.012)],
            dtype=np.float32,
        )
        t0 = time.perf_counter()
        for pt in pose_tasks:
            ink_i = ink_96_np[pt.primary_idx]
            sal_i = sal_np_arr[pt.primary_idx]
            r_sk = np.einsum("pts,ms->pmt", c_mats, pt.skel_0)
            r_ch = np.einsum("pts,ks->pkt", c_mats, pt.chiral_0)
            hyps = []
            for scm in (0.93, 1.00, 1.07):
                sc = pt.base_scale * scm
                uv_s = pt.center_uv[None, None, :] + sc * r_sk
                oob = (np.maximum(-uv_s, 0.0) + np.maximum(uv_s - 1.0, 0.0)).sum(axis=(-2, -1))
                sv = _bilinear_sample_2d(ink_i, uv_s).mean(axis=-1) - 2.0 * oob
                uv_c = pt.center_uv[None, None, :] + sc * r_ch
                sv = sv + 0.30 * _bilinear_sample_2d(sal_i, uv_c).mean(axis=-1)
                for im_idx in np.argsort(sv)[-4:]:
                    hyps.append((float(sv[im_idx]), int(im_idx), float(sc)))
            hyps.sort(key=lambda x: x[0], reverse=True)
            for _, im_idx, sc0 in hyps[:4]:
                rf = 1.0 if im_idx < len(c_ang) else -1.0
                a0_deg = float(c_ang[im_idx % len(c_ang)])
                fm = _build_o2_matrices((a0_deg + f_dth) % 360.0, (rf,))
                f_sk = np.einsum("pts,ms->pmt", fm, pt.skel_0)
                f_ch = np.einsum("pts,ks->pkt", fm, pt.chiral_0)
                for dsc in (0.97, 1.00, 1.03):
                    sc = sc0 * dsc
                    uv_sf = (pt.center_uv[None, None, None, :] + s_grid[None, :, None, :]) + (
                        sc * f_sk[:, None, :, :]
                    )
                    oob_f = (np.maximum(-uv_sf, 0.0) + np.maximum(uv_sf - 1.0, 0.0)).sum(
                        axis=(-2, -1)
                    )
                    fs = _bilinear_sample_2d(ink_i, uv_sf).mean(axis=-1) - 2.0 * oob_f
                    uv_cf = (pt.center_uv[None, None, None, :] + s_grid[None, :, None, :]) + (
                        sc * f_ch[:, None, :, :]
                    )
                    _ = fs + 0.30 * _bilinear_sample_2d(sal_i, uv_cf).mean(axis=-1)
        t_pose_scalar_ms = (time.perf_counter() - t0) * 1e3 / max(len(reg_samples), 1)
    else:
        t_pose_scalar_ms = 0.0
        t_pose_vec_ms = 0.0

    # Batched `align_smiles_with_stereo_head(align_mode="bipartite")` stage timing
    t0 = time.perf_counter()
    aligned_scalar_0: list[str] = []
    for start in range(0, n_drawings, batch_size):
        aligned_scalar_0.extend(
            align_smiles_with_stereo_head(
                raw_smis_0[start : start + batch_size],
                head_logits_0[start : start + batch_size],
                images=imgs_0[start : start + batch_size],
                align_mode="bipartite",
                vectorized=False,
            )
        )
    t_align_scalar_ms = (time.perf_counter() - t0) * 1e3 / n_drawings

    clear_stereo_align_caches()
    t0 = time.perf_counter()
    aligned_vec_cold_0: list[str] = []
    for start in range(0, n_drawings, batch_size):
        aligned_vec_cold_0.extend(
            align_smiles_with_stereo_head(
                raw_smis_0[start : start + batch_size],
                head_logits_0[start : start + batch_size],
                images=imgs_0[start : start + batch_size],
                align_mode="bipartite",
                vectorized=True,
            )
        )
    t_align_vec_cold_ms = (time.perf_counter() - t0) * 1e3 / n_drawings

    t0 = time.perf_counter()
    aligned_vec_warm_0: list[str] = []
    for start in range(0, n_drawings, batch_size):
        aligned_vec_warm_0.extend(
            align_smiles_with_stereo_head(
                raw_smis_0[start : start + batch_size],
                head_logits_0[start : start + batch_size],
                images=imgs_0[start : start + batch_size],
                align_mode="bipartite",
                vectorized=True,
            )
        )
    t_align_vec_warm_ms = (time.perf_counter() - t0) * 1e3 / n_drawings

    align_exact_matches = sum(
        a == b for a, b in zip(aligned_scalar_0, aligned_vec_cold_0, strict=True)
    )

    # Full `evaluate_mirror_pairs` at 0 and 90 degrees across all 200 pairs (800 drawings):
    # Before (`vectorized=False`) vs After (`vectorized=True`)
    def _eval_cached_align(vec_flag: bool) -> tuple[dict[str, Any], float]:
        clear_stereo_align_caches()
        aligned_by_ang: dict[int, list[str]] = {}
        align_sec_total = 0.0
        enc_dec_sec_total = 0.0
        for ang in angles:
            imgs_a, smis_a, hlog_a, t_ed = by_ang_cache[int(ang)]
            enc_dec_sec_total += t_ed
            t_a0 = time.perf_counter()
            aligned_a: list[str] = []
            for start in range(0, n_drawings, batch_size):
                aligned_a.extend(
                    align_smiles_with_stereo_head(
                        smis_a[start : start + batch_size],
                        hlog_a[start : start + batch_size],
                        images=imgs_a[start : start + batch_size],
                        align_mode="bipartite",
                        vectorized=vec_flag,
                    )
                )
            align_sec_total += time.perf_counter() - t_a0
            aligned_by_ang[int(ang)] = aligned_a

        cursors = {int(ang): 0 for ang in angles}
        ang_order = [int(ang) for ang in angles]
        call_ang_idx = [0]

        def _replay_predict(batch_t: torch.Tensor) -> list[str]:
            cur_ang = ang_order[call_ang_idx[0]]
            pos = cursors[cur_ang]
            end = pos + batch_t.shape[0]
            cursors[cur_ang] = end
            if end >= n_drawings:
                call_ang_idx[0] = min(call_ang_idx[0] + 1, len(ang_order) - 1)
            return aligned_by_ang[cur_ang][pos:end]

        ev = evaluate_mirror_pairs(
            items, _replay_predict, angles=angles, batch_size=batch_size, n_boot=200
        )
        return ev, enc_dec_sec_total + align_sec_total

    eval_before, t_e2e_before_s = _eval_cached_align(False)
    eval_after, t_e2e_after_s = _eval_cached_align(True)

    n_total_eval_imgs = len(angles) * n_drawings
    angle_summary: dict[str, Any] = {}
    for ang in angles:
        k_ang = str(ang)
        rb = eval_before["by_angle"][k_ang]
        ra = eval_after["by_angle"][k_ang]
        angle_summary[k_ang] = {
            "before_rates": rb["rates"],
            "after_rates": ra["rates"],
            "before_counts": rb["counts"],
            "after_counts": ra["counts"],
            "counts_identical": rb["counts"] == ra["counts"],
            "mirror_consistency_before": rb["rates"]["mirror_consistency"],
            "mirror_consistency_after": ra["rates"]["mirror_consistency"],
            "both_exact_before": rb["rates"]["both_exact_rate"],
            "both_exact_after": ra["rates"]["both_exact_rate"],
        }

    return {
        "n_pairs": n_pairs,
        "n_drawings_per_angle": n_drawings,
        "angles": list(angles),
        "o2_pose_sweep_kernel": {
            "n_chiral_samples": len(reg_samples),
            "n_layout_tasks": len(pose_tasks),
            "scalar_ms_per_mol": round(t_pose_scalar_ms, 3),
            "vectorized_ms_per_mol": round(t_pose_vec_ms, 3),
            "speedup_x": round(t_pose_scalar_ms / max(t_pose_vec_ms, 1e-6), 2),
        },
        "o2_registration_kernel": {
            "n_chiral_samples": len(reg_samples),
            "scalar_ms_per_call": round(t_reg_scalar_ms, 3),
            "vectorized_cold_ms_per_call": round(t_reg_vec_cold_ms, 3),
            "vectorized_warm_ms_per_call": round(t_reg_vec_warm_ms, 3),
            "cold_speedup_x": round(t_reg_scalar_ms / max(t_reg_vec_cold_ms, 1e-6), 2),
            "warm_speedup_x": round(t_reg_scalar_ms / max(t_reg_vec_warm_ms, 1e-6), 2),
            "max_uv_abs_diff": float(f"{max_uv_diff:.3e}"),
        },
        "bipartite_align_stage": {
            "scalar_ms_per_img": round(t_align_scalar_ms, 3),
            "vectorized_cold_ms_per_img": round(t_align_vec_cold_ms, 3),
            "vectorized_warm_ms_per_img": round(t_align_vec_warm_ms, 3),
            "cold_speedup_x": round(t_align_scalar_ms / max(t_align_vec_cold_ms, 1e-6), 2),
            "warm_speedup_x": round(t_align_scalar_ms / max(t_align_vec_warm_ms, 1e-6), 2),
            "smiles_exact_parity_rate": round(align_exact_matches / max(n_drawings, 1), 6),
            "smiles_exact_parity_count": f"{align_exact_matches}/{n_drawings}",
        },
        "end_to_end_chiral_eval": {
            "total_drawings_evaluated": n_total_eval_imgs,
            "before_ms_per_img": round(t_e2e_before_s * 1e3 / n_total_eval_imgs, 3),
            "after_ms_per_img": round(t_e2e_after_s * 1e3 / n_total_eval_imgs, 3),
            "end_to_end_speedup_x": round(t_e2e_before_s / max(t_e2e_after_s, 1e-6), 2),
            "by_angle": angle_summary,
        },
    }


@torch.no_grad()
def benchmark_token_cip_head_nbest_parity(images: torch.Tensor, vocab: list[str]) -> dict[str, Any]:
    """Verify `TokenAtomCIPHead` + `beam=5` parity & speedup (`use_kv_cache=False` vs `True`)."""
    tok = SmilesTokenizer(vocab)
    cfg = tiny_config(order=4, pure_torch=True)
    cfg["data"]["image_size"] = int(images.shape[-1])
    cfg["model"]["decoder"] = {
        "d_model": 128,
        "n_layers": 4,
        "n_heads": 4,
        "d_ff": 512,
        "max_len": 96,
    }
    cfg["model"]["stereo_head"] = {
        "enabled": True,
        "hidden": 32,
        "out_channels": 4,
        "feedback": True,
        "loss_weight": 0.5,
    }
    cfg["model"]["atom_cip_head"] = {
        "enabled": True,
        "d_cip": 64,
        "n_heads": 4,
        "dropout": 0.0,
        "decode_align": True,
    }
    torch.manual_seed(17)
    m_v4 = build_model(cfg, tok).eval()
    # Boost chiral token logits slightly so random untrained beams exercise @/@@ TokenAtomCIPHead
    with torch.no_grad():
        for idx_v, s_tok in enumerate(tok.itos):
            if "@" in s_tok and not s_tok.startswith("<"):
                m_v4.decoder.tok.weight.data[idx_v] *= 2.5

    sub = images[:8]
    _ = m_v4.generate_nbest(sub[:2], beam_size=5, max_len=48, use_kv_cache=True)

    t0 = time.perf_counter()
    nb_before = m_v4.generate_nbest(
        sub,
        beam_size=5,
        max_len=48,
        align_mode="token_cip_fusion",
        use_kv_cache=False,
        vectorized_stereo=False,
    )
    t_before_ms = (time.perf_counter() - t0) * 1e3 / sub.shape[0]

    clear_stereo_align_caches()
    t0 = time.perf_counter()
    nb_after = m_v4.generate_nbest(
        sub,
        beam_size=5,
        max_len=48,
        align_mode="token_cip_fusion",
        use_kv_cache=True,
        vectorized_stereo=True,
    )
    t_after_ms = (time.perf_counter() - t0) * 1e3 / sub.shape[0]

    exact_top1 = sum(b[0][0] == a[0][0] for b, a in zip(nb_before, nb_after, strict=True))
    exact_all = sum(
        [s for s, _ in b] == [s for s, _ in a]
        for b, a in zip(nb_before, nb_after, strict=True)
    )
    return {
        "n_images": int(sub.shape[0]),
        "beam_size": 5,
        "max_len": 48,
        "before_ms_per_img": round(t_before_ms, 3),
        "after_ms_per_img": round(t_after_ms, 3),
        "speedup_x": round(t_before_ms / max(t_after_ms, 1e-6), 2),
        "top1_smiles_parity_rate": round(exact_top1 / sub.shape[0], 6),
        "all_beams_smiles_parity_rate": round(exact_all / sub.shape[0], 6),
    }


def run_smoke(out_path: Path, threads: int) -> dict[str, Any]:
    """Fast offline smoke verification (< 10s) without downloading checkpoints."""
    torch.set_num_threads(threads)
    chiral_rows = [(f"smoke_{i}", s) for i, s in enumerate(SMOKE_SMILES[:4])]
    items = build_chiral_pair_items(chiral_rows, image_size=128)
    tok = SmilesTokenizer.build(SMOKE_SMILES)
    cfg = tiny_config(order=4, pure_torch=True)
    cfg["data"]["image_size"] = 128
    cfg["model"]["decoder"]["max_len"] = 48
    cfg["model"]["stereo_head"] = {
        "enabled": True,
        "hidden": 16,
        "out_channels": 4,
        "feedback": True,
    }
    torch.manual_seed(7)
    model = build_model(cfg, tok).eval()
    imgs = torch.cat(
        [
            torch.stack([it.img_normal for it in items]),
            torch.stack([it.img_mirror for it in items]),
        ],
        dim=0,
    )
    kv_res = benchmark_kv_cache_on_model(
        model, imgs, batch_size_greedy=4, batch_size_beam=4, beam_size=5, max_len=32
    )
    o2_res = benchmark_o2_bipartite_and_chiral200(model, items, angles=(0, 90), batch_size=4)
    cip_res = benchmark_token_cip_head_nbest_parity(imgs, tok.itos)
    receipt = {
        "benchmark": "r04_kvcache_and_o2_speedup_smoke",
        "hardware": _hardware_info(threads),
        "kv_cache": kv_res,
        "o2_bipartite": o2_res,
        "token_cip_head_beam5": cip_res,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--smiles-file", type=Path, default=DEFAULT_SMILES_FILE)
    ap.add_argument("--n-pairs", type=int, default=200)
    ap.add_argument("--n-kv-images", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "stereo-mirror" / "r04_kvcache_and_o2_speedup.json",
    )
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    _assert_not_frozen_test(args.smiles_file)
    _assert_not_frozen_test(args.out)

    if args.smoke:
        run_smoke(args.out, threads=max(args.threads, 1))
        return 0

    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)

    t_start = time.perf_counter()
    ckpts = ensure_v3_checkpoints(args.ckpt_dir)
    rows = read_chiral_list(args.smiles_file, limit=args.n_pairs)
    items = build_chiral_pair_items(rows, image_size=384)

    all_imgs_0 = torch.cat(
        [
            torch.stack([it.img_normal for it in items]),
            torch.stack([it.img_mirror for it in items]),
        ],
        dim=0,
    ).to(dev)
    kv_imgs = all_imgs_0[: min(args.n_kv_images, all_imgs_0.shape[0])]

    arms_out: dict[str, Any] = {}
    vocab_for_cip: list[str] | None = None
    for arm_key in ("A", "C-pure"):
        ckpt_path = ckpts[arm_key]
        _assert_not_frozen_test(ckpt_path)
        model, _cfg = load_checkpoint(ckpt_path, device=str(dev), apply_int8=False)
        model.eval()
        if vocab_for_cip is None:
            vocab_for_cip = list(model.tokenizer.itos)

        print(f"[R04] Benchmarking DecoderKVCache on v3-stereo-{arm_key}...", flush=True)
        kv_metrics = benchmark_kv_cache_on_model(
            model,
            kv_imgs,
            batch_size_greedy=16,
            batch_size_beam=8,
            beam_size=5,
            max_len=128,
        )

        print(
            f"[R04] Benchmarking O(2) bipartite + chiral_{len(items)} "
            f"(0/90 deg) on v3-stereo-{arm_key}...",
            flush=True,
        )
        o2_metrics = benchmark_o2_bipartite_and_chiral200(
            model,
            items,
            angles=(0, 90),
            batch_size=args.batch_size,
        )

        arms_out[arm_key] = {
            "checkpoint": ckpt_path.name,
            "checkpoint_sha256": file_sha256(ckpt_path),
            "decoder_kv_cache": kv_metrics,
            "o2_bipartite_and_chiral200": o2_metrics,
        }

    assert vocab_for_cip is not None
    cip_beam_metrics = benchmark_token_cip_head_nbest_parity(kv_imgs[:8].cpu(), vocab_for_cip)

    receipt = {
        "benchmark": "r04_kvcache_and_o2_speedup",
        "round": "R04",
        "hardware": _hardware_info(args.threads),
        "elapsed_total_sec": round(time.perf_counter() - t_start, 2),
        "strict_frozen_test_untouched": True,
        "arms": arms_out,
        "v4_token_cip_head_beam5_parity": cip_beam_metrics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[R04] Wrote receipt -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
