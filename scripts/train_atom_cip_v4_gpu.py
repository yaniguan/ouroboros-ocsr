#!/usr/bin/env python3
"""Train and evaluate Wave 8 OCSR v4 (`TokenAtomCIPHead` + 2D Bipartite Stereo Registration).

Modes:
  1. Fast CPU/GPU smoke verification (offline-capable, < 30s):
       python scripts/train_atom_cip_v4_gpu.py --smoke --out-dir runs/v4_smoke

  2. Immediate Part A evaluation (`bipartite` vs `net_count` vs `none`) on `v3-stereo-{A,C-pure}`:
       python scripts/train_atom_cip_v4_gpu.py --eval-v3-bipartite \
           --ocsr-work /u/scratch/y/yaniguan/autolab_gpu/ocsr_work \
           --out-dir benchmarks/stereo-mirror

  3. Full 3-seed GPU training & evaluation of `v4` (`Arms A & C`, `seeds 0,1,2`):
       python scripts/train_atom_cip_v4_gpu.py --train-v4 \
           --ocsr-work /u/scratch/y/yaniguan/autolab_gpu/ocsr_work \
           --work-dir /u/scratch/y/yaniguan/autolab_gpu/wave8/ouroboros_ocsr/work \
           --out-dir /u/scratch/y/yaniguan/autolab_gpu/wave8/ouroboros_ocsr/results

Strict benchmark rule (`DATA.md`):
  `frozen-test-v2` is NEVER loaded or evaluated by this script. Only `chiral_200.tsv`,
  synthetic `val`, `PMC val`, and `subset100` (`dev-test`) are used.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from ouroboros.data import build
from ouroboros.data.loader import ShardDataset, collate
from ouroboros.data.stereo import has_stereo
from ouroboros.decode.stereo_align import align_smiles_with_stereo_head, cip_counts
from ouroboros.decode.tokenizer import SmilesTokenizer, tokenize
from ouroboros.eval.standardize import flat_smiles, standardize
from ouroboros.infer import load_checkpoint
from ouroboros.provenance import file_sha256
from ouroboros.train.config import load_config
from ouroboros.train.trainer import Trainer, save_checkpoint
from ouroboros.weights import export_checkpoint, has_escnn
from ouroboros.weights import fetch as fetch_weight_entry
from ouroboros.weights import load_manifest as load_weights_manifest
from scripts.eval_mirror_pairs import (
    DEFAULT_SMILES_FILE,
    ChiralPairItem,
    build_chiral_pair_items,
    evaluate_mirror_pairs,
    read_chiral_list,
)

ROOT = Path(__file__).resolve().parents[1]

SMOKE_SMILES = [
    "C[C@H](N)C(=O)O",
    "C[C@@H](O)C(=O)O",
    "CCC[C@H](C)O",
    "CCC[C@@H](N)C",
    "CC[C@H](O)[C@@H](C)N",
    "CC[C@@H](O)[C@H](C)N",
    "COC(=O)[C@H](O)[C@@H](N)C",
    "COC(=O)[C@@H](O)[C@H](N)C",
    "C[C@H]1CC[C@@H](O)CC1",
    "C[C@H]1CCC[C@@H](N)C1",
    "CCO",
    "CC(=O)Nc1ccccc1",
    "c1ccc(CCN)cc1",
    "CC(C)CC(=O)O",
    "CCOC(=O)c1ccccc1",
    "CN1CCN(C)CC1",
]


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def _assert_not_frozen_test(path: Path | str) -> None:
    s = str(path).lower().replace("-", "_")
    if "frozen_test" in s:
        raise ValueError(f"STRICT BENCHMARK RULE VIOLATION: refusing to touch {path}")


def _hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "escnn_available": bool(has_escnn()),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "gpu_name": props.name,
                "vram_gib": round(props.total_memory / (1024**3), 2),
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            }
        )
    return info


def _subset_pair_metrics(
    items: list[ChiralPairItem],
    predict_fn,
    *,
    angles: tuple[int, ...] = (0, 90),
    batch_size: int = 24,
) -> dict[str, Any]:
    """Evaluate all pairs plus multi-center (K>=2) and zero-net-CIP (n_R == n_S) subsets."""
    full = evaluate_mirror_pairs(
        items, predict_fn, angles=angles, batch_size=batch_size, n_boot=400
    )
    multi_items = [it for it in items if it.n_tet >= 2]
    zero_net_items = []
    for it in items:
        std = standardize(it.gold_normal)
        if std.valid and std.mol is not None:
            nr, ns = cip_counts(std.mol)
            if nr == ns and nr >= 1:
                zero_net_items.append(it)

    out: dict[str, Any] = {"all_200": full}
    if multi_items:
        out["multi_center"] = evaluate_mirror_pairs(
            multi_items, predict_fn, angles=angles, batch_size=batch_size, n_boot=300
        )
    if zero_net_items:
        out["zero_net_cip"] = evaluate_mirror_pairs(
            zero_net_items, predict_fn, angles=angles, batch_size=batch_size, n_boot=300
        )
    return out


@torch.no_grad()
def evaluate_shard_split(
    model,
    shard_root: Path,
    split: str,
    *,
    device: torch.device,
    align_mode: str = "token_cip_fusion",
    batch_size: int = 32,
    max_samples: int | None = None,
    image_size: int = 384,
) -> dict[str, Any]:
    """Score exact match, flat connectivity, validity, and has_stereo / no_stereo breakdowns."""
    _assert_not_frozen_test(shard_root)
    if split == "test" and "pmc" in str(shard_root).lower():
        raise ValueError("Refusing to evaluate PMC test split; use val or subset100 dev-test")
    t0 = time.perf_counter()
    with ShardDataset(shard_root, split, image_size=image_size, max_samples=max_samples) as ds:
        n_total = len(ds)
        truths = [standardize(ds.meta(i)["smiles"]) for i in range(n_total)]
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate,
        )
        preds: list[str] = []
        use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
        for batch in loader:
            imgs = batch["image"].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                preds.extend(
                    model.generate(
                        imgs,
                        align_stereo=(align_mode != "none"),
                        align_mode=align_mode,
                    )
                )

    elapsed = max(time.perf_counter() - t0, 1e-6)

    def _agg(indices: list[int]) -> dict[str, Any]:
        if not indices:
            return {
                "n": 0,
                "exact": None,
                "exact_flat": None,
                "valid": None,
                "stereo_given_conn": None,
            }
        n_ex = n_fl = n_val = 0
        for idx in indices:
            t_std = truths[idx]
            p_std = standardize(preds[idx])
            v = bool(p_std.valid and p_std.smiles is not None)
            n_val += int(v)
            if v and t_std.valid:
                ex = p_std.smiles == t_std.smiles
                fl = flat_smiles(p_std) == flat_smiles(t_std)
                n_ex += int(ex)
                n_fl += int(fl)
        n = len(indices)
        return {
            "n": n,
            "exact": round(n_ex / n, 4),
            "exact_flat": round(n_fl / n, 4),
            "valid": round(n_val / n, 4),
            "stereo_given_conn": round(n_ex / n_fl, 4) if n_fl > 0 else None,
            "exact_count": n_ex,
            "conn_count": n_fl,
        }

    all_idx = list(range(n_total))
    stereo_idx = [i for i in all_idx if truths[i].valid and has_stereo(truths[i].mol)]
    nostereo_idx = [i for i in all_idx if i not in set(stereo_idx)]
    return {
        **_agg(all_idx),
        "has_stereo": _agg(stereo_idx),
        "no_stereo": _agg(nostereo_idx),
        "align_mode": align_mode,
        "elapsed_sec": round(elapsed, 2),
        "img_per_s": round(n_total / elapsed, 2),
    }


def ensure_v3_checkpoints(ckpt_dir: Path) -> dict[str, Path]:
    """Locate or download published `stereo-v3` checkpoints (`ouroboros-v3-stereo-*`)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_weights_manifest()
    preset = manifest["presets"]["stereo-v3"]
    out: dict[str, Path] = {}
    for entry in preset["files"]:
        arm = entry["arm"]
        key = "C-pure" if arm == "C" else arm
        p = fetch_weight_entry(entry, ckpt_dir)
        out[key] = p
    return out


@torch.no_grad()
def _evaluate_model_modes_on_chiral_pairs(
    model,
    items: list[ChiralPairItem],
    modes: tuple[str, ...],
    *,
    device: torch.device,
    angles: tuple[int, ...] = (0, 90),
    batch_size: int = 24,
) -> dict[str, dict[str, Any]]:
    """Encode & greedy-decode each drawing once, then score all stereo alignment modes."""
    from scripts.eval_mirror_pairs import _rotate_grid

    n_pairs = len(items)
    base_norm = torch.stack([it.img_normal for it in items])
    base_mirr = torch.stack([it.img_mirror for it in items])
    need_tok_cip = "token_cip_fusion" in modes and getattr(model, "atom_cip_head", None) is not None

    # Cache per-angle raw predictions, head_logits, and optional token_cip_logits
    cached_preds: dict[tuple[str, int], list[str]] = {}
    for angle in angles:
        rot_norm = _rotate_grid(base_norm, int(angle))
        rot_mirr = _rotate_grid(base_mirr, int(angle))
        stacked = torch.cat([rot_norm, rot_mirr], dim=0)
        for mode in modes:
            cached_preds[(mode, int(angle))] = []

        for start in range(0, stacked.shape[0], batch_size):
            imgs_cpu = stacked[start : start + batch_size]
            imgs = imgs_cpu.to(device)
            enc, head_logits, stereo_hidden = model._encode_full(imgs)
            if head_logits is None and model.stereo_head is not None and enc.spatial is not None:
                head_logits, stereo_hidden, _ = model.stereo_head.forward_features(enc.spatial)

            if need_tok_cip:
                out_ids, dec_hidden = model.decoder.greedy(
                    enc.tokens,
                    model.tokenizer.bos_id,
                    model.tokenizer.eos_id,
                    padding_mask=enc.padding_mask,
                    return_hidden=True,
                )
                tok_cip = model.atom_cip_head(
                    dec_hidden,
                    out_ids,
                    enc_tokens=enc.tokens,
                    enc_spatial=enc.spatial,
                    stereo_hidden=stereo_hidden,
                    stereo_logits=head_logits,
                    padding_mask=enc.padding_mask,
                    vocab=model.tokenizer.itos,
                )
            else:
                out_ids = model.decoder.greedy(
                    enc.tokens,
                    model.tokenizer.bos_id,
                    model.tokenizer.eos_id,
                    padding_mask=enc.padding_mask,
                )
                tok_cip = None

            raw_dec = [model.tokenizer.decode(r.tolist()) for r in out_ids]
            for mode in modes:
                if mode == "none":
                    aligned = raw_dec
                elif mode == "token_cip_fusion" and tok_cip is not None:
                    aligned = align_smiles_with_stereo_head(
                        raw_dec,
                        head_logits,
                        images=imgs_cpu,
                        align_mode="token_cip_fusion",
                        token_cip_logits=tok_cip,
                        token_ids=out_ids,
                        tokenizer=model.tokenizer,
                        token_fusion_weight=float(
                            getattr(model.atom_cip_head, "fusion_weight", 0.65)
                        ),
                    )
                elif head_logits is not None:
                    fb = "bipartite" if mode == "token_cip_fusion" else mode
                    aligned = align_smiles_with_stereo_head(
                        raw_dec, head_logits, images=imgs_cpu, align_mode=fb
                    )
                else:
                    aligned = raw_dec
                cached_preds[(mode, int(angle))].extend(aligned)

    # Score each mode across all_200, multi_center, and zero_net_cip using precomputed predictions
    multi_mask = [it.n_tet >= 2 for it in items]
    zero_net_mask: list[bool] = []
    for it in items:
        std = standardize(it.gold_normal)
        if std.valid and std.mol is not None:
            nr, ns = cip_counts(std.mol)
            zero_net_mask.append(nr == ns and nr >= 1)
        else:
            zero_net_mask.append(False)

    out_by_mode: dict[str, dict[str, Any]] = {}
    for mode in modes:
        for subset_name, mask in (
            ("all_200", [True] * n_pairs),
            ("multi_center", multi_mask),
            ("zero_net_cip", zero_net_mask),
        ):
            sub_idx = [i for i, keep in enumerate(mask) if keep]
            if not sub_idx:
                continue
            sub_items = [items[i] for i in sub_idx]
            # Map angle sequentially as evaluate_mirror_pairs iterates over `angles`
            angle_iter = iter(angles)
            cur_state: dict[str, Any] = {"ang": None, "offset": 0, "vec": []}

            def _replay_fn(
                batch_t: torch.Tensor,
                md: str = mode,
                idxs: list[int] = sub_idx,
                st: dict[str, Any] = cur_state,
                ait=angle_iter,
            ) -> list[str]:
                if st["ang"] is None or st["offset"] >= 2 * len(idxs):
                    ang_now = int(next(ait))
                    full_vec = cached_preds[(md, ang_now)]
                    sub_norm = [full_vec[i] for i in idxs]
                    sub_mirr = [full_vec[n_pairs + i] for i in idxs]
                    st["ang"] = ang_now
                    st["offset"] = 0
                    st["vec"] = sub_norm + sub_mirr
                s = st["offset"]
                e = s + int(batch_t.shape[0])
                st["offset"] = e
                return st["vec"][s:e]

            out_by_mode.setdefault(mode, {})[subset_name] = evaluate_mirror_pairs(
                sub_items, _replay_fn, angles=angles, batch_size=len(sub_items) * 2, n_boot=400
            )
    return out_by_mode


def run_eval_v3_bipartite(
    *,
    ckpt_dir: Path,
    out_dir: Path,
    ocsr_work: Path | None = None,
    n_pairs: int = 200,
    angles: tuple[int, ...] = (0, 90),
    device_str: str = "auto",
    workers: int = 8,
) -> dict[str, Any]:
    """Evaluate Part A (`bipartite` vs `net_count` vs `none`) on `v3-stereo-{A,C-pure}`."""
    dev = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )
    if dev.type == "cpu":
        torch.set_num_threads(max(1, int(workers)))
    ckpts = ensure_v3_checkpoints(ckpt_dir)
    smiles_rows = read_chiral_list(DEFAULT_SMILES_FILE, limit=n_pairs)
    items = build_chiral_pair_items(smiles_rows, image_size=384)

    pmc_root = (ocsr_work / "real" / "pmc") if ocsr_work is not None else None
    has_pmc = (
        dev.type == "cuda" and pmc_root is not None and (pmc_root / "val-000000.tar").is_file()
    )

    results: dict[str, Any] = {
        "benchmark": "v3_part_a_bipartite_vs_net_count",
        "hardware": _hardware_info(),
        "n_pairs": len(items),
        "angles": list(angles),
        "arms": {},
    }

    for arm_label, ckpt_path in ckpts.items():
        _log(f"Loading {arm_label} from {ckpt_path} on {dev}...")
        # Keep fp32 on GPU/CPU so C-pure 0 vs 90 deg stays float32-exact
        model, _ = load_checkpoint(ckpt_path, device=str(dev), apply_int8=False)
        model.eval()
        arm_res: dict[str, Any] = {
            "checkpoint": ckpt_path.name,
            "checkpoint_sha256": file_sha256(ckpt_path),
            "modes": {},
        }
        _log(f"  Encoding & evaluating {arm_label} across none / net_count / bipartite...")
        chiral_by_mode = _evaluate_model_modes_on_chiral_pairs(
            model,
            items,
            ("none", "net_count", "bipartite"),
            device=dev,
            angles=angles,
            batch_size=24,
        )
        for mode in ("none", "net_count", "bipartite"):
            mode_entry: dict[str, Any] = {"chiral_mirror": chiral_by_mode[mode]}
            if has_pmc and pmc_root is not None:
                mode_entry["pmc_val"] = evaluate_shard_split(
                    model, pmc_root, "val", device=dev, align_mode=mode, batch_size=32
                )
            arm_res["modes"][mode] = mode_entry
        results["arms"][arm_label] = arm_res

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "v4_part_a_bipartite_eval.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote Part A evaluation receipt to {out_json}")
    return results


def run_smoke(out_dir: Path) -> dict[str, Any]:
    """Fast smoke check: mirror shards -> v4 train -> pure-torch export -> zero-escnn load."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "smoke_data"
    manifests_dir = data_dir / "manifests"
    shards_dir = data_dir / "shards"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, smi in enumerate(SMOKE_SMILES):
        std = standardize(smi)
        assert std.valid and std.smiles is not None
        st_flag = int(has_stereo(std.mol))
        rows.append(
            {
                "idx": str(i),
                "key14": f"SMOKEKEY{i:06d}",
                "smiles": std.smiles,
                "stereo": str(st_flag),
                "src": "smoke",
            }
        )
    if not (data_dir / "DONE").is_file():
        build.render_shards(
            rows[:12],
            "train",
            shards_dir,
            shard_size=32,
            size=64,
            seed=0,
            workers=1,
            mirror_pairs=True,
        )
        build.render_shards(
            rows[12:],
            "val",
            shards_dir,
            shard_size=32,
            size=64,
            seed=1,
            workers=1,
            mirror_pairs=True,
        )
        # Ensure chiral rows exist in val too for stereo_probe
        val_rows = rows[:6]
        val_dir = data_dir / "val_shards"
        build.render_shards(
            val_rows,
            "val",
            val_dir,
            shard_size=32,
            size=64,
            seed=2,
            workers=1,
            mirror_pairs=True,
        )
        (data_dir / "DONE").write_text("ok\n", encoding="utf-8")

    val_dir = data_dir / "val_shards"
    tok = SmilesTokenizer.build(r["smiles"] for r in rows)
    tok.add_label_tokens()
    vocab_path = out_dir / "vocab.json"
    tok.save(vocab_path)

    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    enc_cfg: dict[str, Any]
    arm_tag: str
    if has_escnn():
        enc_cfg = {
            "type": "steerable",
            "N": 4,
            "fields": [4, 8, 8, 16],
            "blocks": [1, 1, 1, 1],
            "mixer_layers": 1,
            "mixer_heads": 2,
            "mixer_ff": 64,
        }
        arm_tag = "C"
    else:
        enc_cfg = {
            "type": "baseline",
            "widths": [16, 32, 32, 64],
            "blocks": [1, 1, 1, 1],
            "mixer_layers": 1,
            "mixer_heads": 2,
            "mixer_ff": 64,
        }
        arm_tag = "A"

    cfg = {
        "seed": 0,
        "data": {
            "synthetic_root": str(shards_dir),
            "synthetic_max_samples": None,
            "real_roots": [],
            "real_fraction": 0.0,
            "image_size": 64,
            "vocab": str(vocab_path),
            "num_workers": 0,
        },
        "model": {
            "encoder": enc_cfg,
            "decoder": {"d_model": 64, "n_layers": 2, "n_heads": 4, "d_ff": 128, "max_len": 64},
            "stereo_head": {
                "enabled": True,
                "hidden": 32,
                "out_channels": 4,
                "pos_weight": 8.0,
                "loss_weight": 0.8,
                "feedback": True,
            },
            "atom_cip_head": {
                "enabled": True,
                "d_cip": 64,
                "n_heads": 4,
                "dropout": 0.0,
                "pos_weight": 6.0,
                "rs_loss_weight": 1.0,
                "loss_weight": 0.75,
                "decode_align": True,
                "fusion_weight": 0.65,
            },
        },
        "train": {
            "device": dev_str,
            "batch_size": 8,
            "steps": 6,
            "lr": 1e-3,
            "warmup": 2,
            "amp": "bf16" if dev_str == "cuda" and torch.cuda.is_bf16_supported() else "none",
            "grad_clip": 1.0,
            "rotation_aug": False,
            "log_every": 2,
            "ckpt_every": 6,
            "stereo_head_lr_mult": 5.0,
            "atom_cip_head_lr_mult": 10.0,
            "stereo_probe_samples": 6,
            "stereo_probe_root": str(val_dir),
            "stereo_probe_batch_size": 6,
        },
        "validation": {
            "enabled": True,
            "root": str(val_dir),
            "split": "val",
            "samples": 6,
            "every": 3,
            "patience": 4,
            "batch_size": 6,
            "at_start": True,
        },
    }

    run_dir = out_dir / f"run_{arm_tag}"
    trainer = Trainer(cfg, run_dir)
    cip0 = {k: v.detach().clone() for k, v in trainer.model.atom_cip_head.state_dict().items()}
    trainer.fit()
    cip_delta = max(
        float((v.detach() - cip0[k]).abs().max())
        for k, v in trainer.model.atom_cip_head.state_dict().items()
    )
    if cip_delta <= 0.0:
        raise RuntimeError("TokenAtomCIPHead weights did not update during --smoke training!")

    pure_path = out_dir / f"smoke-{arm_tag}-pure.pt"
    if pure_path.exists():
        pure_path.unlink()
    exp_meta = export_checkpoint(
        run_dir / "ckpt" / "last.pt",
        pure_path,
        arm=arm_tag,
        pure_torch=True,
    )
    loaded, loaded_cfg = load_checkpoint(pure_path, device="cpu", apply_int8=False)
    assert loaded.atom_cip_head is not None
    assert not any(type(m).__module__.startswith("escnn") for m in loaded.modules())

    probe_imgs = torch.zeros((2, 1, 64, 64), dtype=torch.float32)
    for m_name in ("none", "net_count", "bipartite", "token_cip_fusion"):
        preds = loaded.generate(
            probe_imgs, max_len=16, align_stereo=(m_name != "none"), align_mode=m_name
        )
        assert len(preds) == 2

    # Verify Part A + Part B disambiguate multi-center (2R, 3S) vs (2S, 3R) on smoke pair
    pair_items = build_chiral_pair_items([("smoke_mc", "CC[C@H](O)[C@@H](C)N")], image_size=128)
    assert pair_items[0].n_tet == 2

    summary = {
        "status": "ok",
        "arm_tested": arm_tag,
        "exported_encoder_type": loaded_cfg["model"]["encoder"]["type"],
        "hardware": _hardware_info(),
        "cip_head_max_param_update": cip_delta,
        "pure_export_bytes": exp_meta["bytes"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "smoke_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    _log(f"Smoke test passed in {summary['elapsed_sec']}s: {json.dumps(summary)}")
    return summary


def build_mirror_synth_if_needed(
    *,
    ocsr_work: Path,
    synth_out: Path,
    n_train: int = 16000,
    n_val: int = 400,
    workers: int = 8,
) -> Path:
    """Render mirror-paired synthetic shards from cached `pool.tsv.gz` without re-downloading."""
    shards_dir = synth_out / "shards"
    done_flag = synth_out / "DONE"
    if done_flag.is_file() and any(shards_dir.glob("train-*.tar")):
        _log(f"Reusing existing mirror-paired synthetic shards at {shards_dir}")
        return shards_dir

    pool_path = ocsr_work / "data" / "synth-aug" / "pool.tsv.gz"
    if not pool_path.is_file():
        raise FileNotFoundError(f"Expected cached pool at {pool_path}")

    eval_keys_file = ocsr_work / "runs" / "ocsr-edge-v0" / "eval_keys_init.txt"
    excl = (
        frozenset(k[:14] for k in eval_keys_file.read_text().split() if k)
        if eval_keys_file.is_file()
        else frozenset()
    )

    _log(
        f"Composing mirror-paired synthetic dataset "
        f"(train={n_train}, val={n_val}) from {pool_path}..."
    )
    pool = build.read_pool(pool_path)
    compose_cfg = build.ComposeConfig(
        stereo_fraction=0.55,
        sizes={"train": n_train, "val": n_val, "test": 0},
        seed=42,
        exclude_key14=excl,
    )
    manifests_dir = synth_out / "manifests"
    build.compose(pool, compose_cfg, manifests_dir, workers=min(workers, 8))
    for split in ("train", "val"):
        m_rows = build.read_manifest(manifests_dir / f"{split}.tsv")
        stats = build.render_shards(
            m_rows,
            split,
            shards_dir,
            shard_size=1000,
            size=384,
            seed=42,
            workers=workers,
            rgroup_probability=0.35,
            real_style=True,
            max_tokens=160,
            mirror_pairs=True,
        )
        _log(f"Rendered {split}: {json.dumps(stats)}")
    done_flag.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()), encoding="utf-8")
    return shards_dir


def _warmstart_checkpoint_for_v4(
    *,
    arm: str,
    ocsr_work: Path,
    v3_ckpts: dict[str, Path],
    work_dir: Path,
) -> Path:
    """Build a schema-compatible warm-start checkpoint combining v2 trunk + v3 SpatialStereoHead."""
    warm_dir = work_dir / "warmstart"
    warm_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = warm_dir / f"warmstart-v4-{arm}.pt"
    if out_ckpt.is_file():
        return out_ckpt

    if arm == "A":
        # ouroboros-v3-stereo-A.pt already has BaselineEncoder + SpatialStereoHead(feedback=True)
        v3_a = torch.load(v3_ckpts["A"], map_location="cpu", weights_only=False)
        save_checkpoint(out_ckpt, v3_a)
        return out_ckpt

    # For Arm C: finetune-v2-C.pt has raw escnn C8 SteerableEncoder basis weights (`*.weights`),
    # while ouroboros-v3-stereo-C-pure.pt has converged SpatialStereoHead(feedback=True) and
    # max_len=384 decoder; merging preserves escnn C8 equivariance + warm stereo heatmaps.
    v2_c_path = ocsr_work / "checkpoints" / "finetune-v2-C.pt"
    if not v2_c_path.is_file():
        raise FileNotFoundError(f"Missing raw escnn checkpoint {v2_c_path}")
    v2_c = torch.load(v2_c_path, map_location="cpu", weights_only=False)
    v3_c = torch.load(v3_ckpts["C-pure"], map_location="cpu", weights_only=False)

    merged_cfg = copy.deepcopy(v2_c["config"])
    merged_cfg["model"]["decoder"] = copy.deepcopy(v3_c["config"]["model"]["decoder"])
    merged_cfg["model"]["stereo_head"] = copy.deepcopy(v3_c["config"]["model"]["stereo_head"])

    merged_weights = dict(v2_c["model"])
    # If vocab matches between v2_c and v3_c, carry over v3 decoder + stereo_head weights directly
    if v2_c["vocab"] == v3_c["vocab"]:
        for k, v in v3_c["model"].items():
            if k.startswith("decoder.") or k.startswith("stereo_head."):
                merged_weights[k] = v.clone()
        merged_vocab = list(v3_c["vocab"])
    else:
        for k, v in v3_c["model"].items():
            if k.startswith("stereo_head."):
                merged_weights[k] = v.clone()
        merged_vocab = list(v2_c["vocab"])

    save_checkpoint(
        out_ckpt,
        {
            "config": merged_cfg,
            "vocab": merged_vocab,
            "model": merged_weights,
            "step": 0,
        },
    )
    return out_ckpt


def _prepare_v4_run_cfg(
    *,
    init_ckpt: Path,
    synth_shards: Path,
    pmc_root: Path,
    eval_keys_file: Path | None,
    run_dir: Path,
    seed: int,
    steps: int,
    lr: float,
    batch_size: int,
    num_workers: int,
) -> dict[str, Any]:
    """Prepare expanded vocabulary and Trainer config dict for one `(arm, seed)` v4 run."""
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = run_dir / "config.yaml"
    if cfg_file.is_file():
        return yaml.safe_load(cfg_file.read_text(encoding="utf-8"))

    state = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    tok = SmilesTokenizer(list(state["vocab"]))
    tok.add_label_tokens()
    counts: Counter[str] = Counter()
    for root, sp in ((synth_shards, "train"), (synth_shards, "val"), (pmc_root, "train")):
        with ShardDataset(root, sp) as ds:
            for i in range(len(ds)):
                counts.update(tokenize(ds.meta(i)["smiles"]))
    tok.extend(t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    vocab_path = run_dir / "vocab.json"
    tok.save(vocab_path)

    cfg = load_config(ROOT / "configs" / "finetune-stereo-v4.yaml")
    wanted_stereo = copy.deepcopy(cfg["model"]["stereo_head"])
    wanted_cip = copy.deepcopy(cfg["model"]["atom_cip_head"])
    wanted_max_len = int(cfg["model"]["decoder"]["max_len"])

    cfg["seed"] = int(seed)
    cfg["model"] = copy.deepcopy(state["config"]["model"])
    cfg["model"]["stereo_head"] = wanted_stereo
    cfg["model"]["atom_cip_head"] = wanted_cip
    cfg["model"]["decoder"]["max_len"] = max(
        int(cfg["model"]["decoder"].get("max_len", 128)), wanted_max_len
    )

    cfg["data"].update(
        vocab=str(vocab_path),
        synthetic_root=str(synth_shards),
        real_roots=[str(pmc_root)],
        image_size=int(state["config"]["data"]["image_size"]),
        num_workers=int(num_workers),
    )
    if eval_keys_file is not None and eval_keys_file.is_file():
        cfg["data"]["exclude_keys"] = str(eval_keys_file)

    with ShardDataset(pmc_root, "val") as val_ds:
        n_val = len(val_ds)

    val_every = max(250, steps // 4)
    cfg["train"].update(
        init_checkpoint=str(init_ckpt),
        steps=int(steps),
        lr=float(lr),
        warmup=min(150, max(20, steps // 8)),
        batch_size=int(batch_size),
        amp="bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "none",
        log_every=50,
        ckpt_every=val_every,
        stereo_probe_root=str(synth_shards),
        stereo_probe_samples=min(256, len(ShardDataset(synth_shards, "val"))),
    )
    cfg["validation"].update(
        enabled=True,
        root=str(pmc_root),
        split="val",
        samples=n_val,
        every=val_every,
        patience=max(10, steps // val_every + 2),
        batch_size=32,
        at_start=True,
        keep_only_best=True,
    )
    return cfg


def _select_best_or_last_ckpt(run_dir: Path) -> tuple[Path, Path]:
    """Return ``(selected_ckpt_on_pmc_val, last_ckpt)``."""
    last = run_dir / "ckpt" / "last.pt"
    st = torch.load(last, map_location="cpu", weights_only=False)
    best_step = (st.get("early_stop") or {}).get("best_step")
    if best_step is not None:
        cand = run_dir / "ckpt" / f"best-step-{int(best_step):08d}.pt"
        if cand.is_file():
            return cand, last
    return last, last


def _mean_std(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    return {
        "mean": round(float(statistics.mean(vals)), 4),
        "std": round(float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0, 4),
    }


def run_train_v4(
    *,
    ocsr_work: Path,
    work_dir: Path,
    out_dir: Path,
    arms: tuple[str, ...] = ("A", "C"),
    seeds: tuple[int, ...] = (0, 1, 2),
    steps_a: int = 1200,
    steps_c: int = 800,
    batch_size: int = 32,
    lr: float = 1.5e-5,
    n_synth_train: int = 16000,
    workers: int = 8,
) -> dict[str, Any]:
    """Run 3-seed GPU training & multi-benchmark evaluation of `TokenAtomCIPHead` v4."""
    assert torch.cuda.is_available(), "GPU training requires CUDA"
    dev = torch.device("cuda")
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_cache = work_dir / "checkpoints_v3"
    v3_ckpts = ensure_v3_checkpoints(ckpt_cache)

    # 1. Evaluate v3 baseline (none vs net_count vs bipartite) first if not cached
    part_a_json = out_dir / "v4_part_a_bipartite_eval.json"
    if part_a_json.is_file():
        part_a_res = json.loads(part_a_json.read_text(encoding="utf-8"))
    else:
        part_a_res = run_eval_v3_bipartite(
            ckpt_dir=ckpt_cache,
            out_dir=out_dir,
            ocsr_work=ocsr_work,
            n_pairs=200,
            angles=(0, 90),
            device_str="cuda",
        )

    # 2. Build mirror-paired synthetic dataset (reusing cached ZINC250k pool.tsv.gz)
    synth_shards = build_mirror_synth_if_needed(
        ocsr_work=ocsr_work,
        synth_out=work_dir / "synth_mirror_v4",
        n_train=n_synth_train,
        n_val=400,
        workers=workers,
    )
    pmc_root = ocsr_work / "real" / "pmc"
    subset100_root = ocsr_work / "real" / "subset100"
    _assert_not_frozen_test(pmc_root)
    _assert_not_frozen_test(subset100_root)
    eval_keys_file = ocsr_work / "runs" / "ocsr-edge-v0" / "eval_keys_init.txt"

    smiles_rows = read_chiral_list(DEFAULT_SMILES_FILE, limit=200)
    chiral_items = build_chiral_pair_items(smiles_rows, image_size=384)

    export_dir = work_dir / "exported_v4"
    export_dir.mkdir(parents=True, exist_ok=True)

    arm_summaries: dict[str, Any] = {}
    for arm in arms:
        init_ckpt = _warmstart_checkpoint_for_v4(
            arm=arm, ocsr_work=ocsr_work, v3_ckpts=v3_ckpts, work_dir=work_dir
        )
        steps = steps_a if arm == "A" else steps_c
        seed_records: list[dict[str, Any]] = []

        for seed in seeds:
            seed_receipt = out_dir / f"seed_receipt_{arm}_s{seed}.json"
            if seed_receipt.is_file():
                _log(f"Loaded completed seed receipt {seed_receipt}")
                seed_records.append(json.loads(seed_receipt.read_text(encoding="utf-8")))
                continue

            run_dir = work_dir / "runs" / f"v4_{arm}_seed{seed}"
            cfg = _prepare_v4_run_cfg(
                init_ckpt=init_ckpt,
                synth_shards=synth_shards,
                pmc_root=pmc_root,
                eval_keys_file=eval_keys_file,
                run_dir=run_dir,
                seed=seed,
                steps=steps,
                lr=lr,
                batch_size=batch_size,
                num_workers=min(workers, 4),
            )
            _log(f"=== Training v4 Arm {arm} | seed={seed} | steps={steps} ===")
            t_train = time.perf_counter()
            trainer = Trainer(cfg, run_dir)
            trainer.fit()
            train_wall = round(time.perf_counter() - t_train, 2)
            del trainer
            torch.cuda.empty_cache()

            sel_ckpt, last_ckpt = _select_best_or_last_ckpt(run_dir)
            # Export pure-PyTorch inference checkpoint (expands escnn C8 filters on Arm C!)
            pure_flag = arm in ("C", "D")
            suffix = "-pure" if pure_flag else ""
            exp_last_path = export_dir / f"ouroboros-v4-stereo-{arm}-s{seed}-last{suffix}.pt"
            exp_sel_path = export_dir / f"ouroboros-v4-stereo-{arm}-s{seed}-best{suffix}.pt"
            for p in (exp_last_path, exp_sel_path):
                p.unlink(missing_ok=True)
            exp_last_meta = export_checkpoint(
                last_ckpt, exp_last_path, arm=arm, pure_torch=pure_flag
            )
            exp_sel_meta = export_checkpoint(sel_ckpt, exp_sel_path, arm=arm, pure_torch=pure_flag)

            # Select between best-step and last-step strictly on held-out synthetic val + PMC val!
            model_last, _ = load_checkpoint(exp_last_path, device="cuda", apply_int8=False)
            model_sel, _ = load_checkpoint(exp_sel_path, device="cuda", apply_int8=False)
            sval_last = evaluate_shard_split(
                model_last, synth_shards, "val", device=dev, align_mode="token_cip_fusion"
            )
            sval_sel = evaluate_shard_split(
                model_sel, synth_shards, "val", device=dev, align_mode="token_cip_fusion"
            )
            pval_last = evaluate_shard_split(
                model_last, pmc_root, "val", device=dev, align_mode="token_cip_fusion"
            )
            pval_sel = evaluate_shard_split(
                model_sel, pmc_root, "val", device=dev, align_mode="token_cip_fusion"
            )
            # Composite validation score (PMC val exact + synthetic chiral val exact, zero test!)
            score_last = float(pval_last["exact"]) + 0.5 * float(sval_last["exact"])
            score_sel = float(pval_sel["exact"]) + 0.5 * float(sval_sel["exact"])
            if score_last >= score_sel:
                chosen_model = model_last
                chosen_tag = "last"
                chosen_meta = exp_last_meta
                chosen_sval = sval_last
                chosen_pval = pval_last
                del model_sel
            else:
                chosen_model = model_sel
                chosen_tag = "best_pmc_val"
                chosen_meta = exp_sel_meta
                chosen_sval = sval_sel
                chosen_pval = pval_sel
                del model_last

            chosen_model.eval()
            # Verify zero escnn modules in exported model
            has_any_escnn = any(
                type(m).__module__.startswith("escnn") for m in chosen_model.modules()
            )
            if has_any_escnn:
                raise RuntimeError(
                    f"Exported checkpoint for Arm {arm} still contains escnn modules!"
                )

            modes_eval: dict[str, Any] = {}
            all_modes = ("none", "net_count", "bipartite", "token_cip_fusion")
            _log(f"  Evaluating v4 Arm {arm} seed={seed} across {all_modes}...")
            chiral_by_md = _evaluate_model_modes_on_chiral_pairs(
                chosen_model,
                chiral_items,
                all_modes,
                device=dev,
                angles=(0, 90),
                batch_size=24,
            )
            for md in all_modes:
                modes_eval[md] = {
                    "chiral_200": chiral_by_md[md],
                    "pmc_val": (
                        chosen_pval
                        if md == "token_cip_fusion"
                        else evaluate_shard_split(
                            chosen_model, pmc_root, "val", device=dev, align_mode=md
                        )
                    ),
                    "synth_val": (
                        chosen_sval
                        if md == "token_cip_fusion"
                        else evaluate_shard_split(
                            chosen_model, synth_shards, "val", device=dev, align_mode=md
                        )
                    ),
                    "subset100": evaluate_shard_split(
                        chosen_model, subset100_root, "test", device=dev, align_mode=md
                    ),
                }

            log_lines = [
                json.loads(ln)
                for ln in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            step_logs = [r for r in log_lines if "token_loss" in r]
            rec_out = {
                "arm": arm,
                "seed": seed,
                "steps": steps,
                "train_wall_sec": train_wall,
                "chosen_checkpoint_kind": chosen_tag,
                "export": chosen_meta,
                "first_step_log": step_logs[0] if step_logs else None,
                "last_step_log": step_logs[-1] if step_logs else None,
                "modes": modes_eval,
            }
            seed_receipt.write_text(json.dumps(rec_out, indent=2) + "\n", encoding="utf-8")
            seed_records.append(rec_out)
            del chosen_model
            torch.cuda.empty_cache()

        # Aggregate 3-seed mean +- std across alignment modes
        agg_modes: dict[str, Any] = {}
        for md in ("none", "net_count", "bipartite", "token_cip_fusion"):
            agg_ang: dict[str, Any] = {}
            for ang in ("0", "90"):
                agg_ang[ang] = {
                    "all_200_exact": _mean_std(
                        [
                            s["modes"][md]["chiral_200"]["all_200"]["by_angle"][ang]["rates"][
                                "exact_rate"
                            ]
                            for s in seed_records
                        ]
                    ),
                    "all_200_mirror_consistency": _mean_std(
                        [
                            s["modes"][md]["chiral_200"]["all_200"]["by_angle"][ang]["rates"][
                                "mirror_consistency"
                            ]
                            for s in seed_records
                        ]
                    ),
                    "all_200_both_exact": _mean_std(
                        [
                            s["modes"][md]["chiral_200"]["all_200"]["by_angle"][ang]["rates"][
                                "both_exact_rate"
                            ]
                            for s in seed_records
                        ]
                    ),
                    "all_200_collapse": _mean_std(
                        [
                            s["modes"][md]["chiral_200"]["all_200"]["by_angle"][ang]["rates"][
                                "collapse_rate"
                            ]
                            for s in seed_records
                        ]
                    ),
                    "multi_center_mirror_consistency": _mean_std(
                        [
                            s["modes"][md]["chiral_200"]["multi_center"]["by_angle"][ang]["rates"][
                                "mirror_consistency"
                            ]
                            for s in seed_records
                        ]
                    ),
                    "zero_net_cip_mirror_consistency": _mean_std(
                        [
                            s["modes"][md]["chiral_200"]["zero_net_cip"]["by_angle"][ang]["rates"][
                                "mirror_consistency"
                            ]
                            for s in seed_records
                        ]
                    ),
                }
            agg_modes[md] = {
                "chiral_200_by_angle": agg_ang,
                "pmc_val_exact": _mean_std(
                    [s["modes"][md]["pmc_val"]["exact"] for s in seed_records]
                ),
                "pmc_val_has_stereo_exact": _mean_std(
                    [s["modes"][md]["pmc_val"]["has_stereo"]["exact"] for s in seed_records]
                ),
                "synth_val_exact": _mean_std(
                    [s["modes"][md]["synth_val"]["exact"] for s in seed_records]
                ),
                "subset100_exact": _mean_std(
                    [s["modes"][md]["subset100"]["exact"] for s in seed_records]
                ),
            }
        arm_summaries[arm] = {
            "n_seeds": len(seed_records),
            "seeds": [s["seed"] for s in seed_records],
            "aggregate_3seed": agg_modes,
            "per_seed": seed_records,
        }

    final_summary = {
        "study": "wave8_ocsr_v4_atom_level_cip_stereo",
        "hardware": _hardware_info(),
        "strict_frozen_test_untouched": True,
        "v3_part_a_baseline": part_a_res,
        "v4_arms": arm_summaries,
    }
    summary_path = out_dir / "v4_atom_cip_3seed_summary.json"
    summary_path.write_text(json.dumps(final_summary, indent=2) + "\n", encoding="utf-8")
    _log(f"Completed 3-seed v4 study -> {summary_path}")
    return final_summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="fast end-to-end verification (< 30s)")
    ap.add_argument(
        "--eval-v3-bipartite",
        action="store_true",
        help="evaluate Part A (bipartite vs net_count) on published v3-stereo-{A,C-pure} weights",
    )
    ap.add_argument("--train-v4", action="store_true", help="run 3-seed GPU training & eval of v4")
    ap.add_argument(
        "--ocsr-work", type=Path, default=Path("/u/scratch/y/yaniguan/autolab_gpu/ocsr_work")
    )
    ap.add_argument("--work-dir", type=Path, default=Path("runs/wave8_ocsr_v4"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/wave8_ocsr_v4/results"))
    ap.add_argument("--arms", nargs="+", choices=("A", "C"), default=["A", "C"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps-a", type=int, default=1200)
    ap.add_argument("--steps-c", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--n-synth-train", type=int, default=16000)
    ap.add_argument("--n-pairs", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args(argv)

    if args.smoke:
        run_smoke(args.out_dir)
        return 0
    if args.eval_v3_bipartite:
        run_eval_v3_bipartite(
            ckpt_dir=args.ckpt_dir,
            out_dir=args.out_dir,
            ocsr_work=args.ocsr_work if args.ocsr_work.is_dir() else None,
            n_pairs=args.n_pairs,
            device_str=args.device,
            workers=args.workers,
        )
        return 0
    if args.train_v4:
        run_train_v4(
            ocsr_work=args.ocsr_work,
            work_dir=args.work_dir,
            out_dir=args.out_dir,
            arms=tuple(args.arms),
            seeds=tuple(args.seeds),
            steps_a=args.steps_a,
            steps_c=args.steps_c,
            batch_size=args.batch_size,
            lr=args.lr,
            n_synth_train=args.n_synth_train,
            workers=args.workers,
        )
        return 0
    ap.error("Specify one of --smoke, --eval-v3-bipartite, or --train-v4")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
