"""Distill the OCSR teacher into a small edge student: check the config, print the plan.

    python -m lab.edge_plan --dry-run                      # default config
    python -m lab.edge_plan lab/configs/edge_distill.json --dry-run --json

Only ``--dry-run`` exists today. It runs nothing, loads no model and downloads nothing.
Each step is marked ``exists`` (an existing repo command) or ``todo`` (code still to write).

Teacher: the fine-tuned A + C ensemble with beam search and TTA (the strongest decoding in
benchmarks/finetune-v2-oct30/). Student: one arm, greedy, then quantized for an edge box.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "edge_distill.json"
ARMS = ("A", "B", "C")
DECODING = ("greedy", "beam")
QUANT = ("none", "fp16", "int8-dynamic")
DEVICES = ("cpu", "jetson-orin-nano-super", "jetson-agx-orin-64gb", "gpu-24gb")
TTA = ("pad", "sharpen")  # same views as ouroboros/decode/ensemble.py
# Repo rule (DATA.md): test sets are never used to select checkpoints or limits.
TEST_SET_TOKENS = frozenset({"subset100", "frozen", "dev", "test"})


class PlanError(ValueError):
    pass


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _is_num(val) -> bool:
    return isinstance(val, int | float) and not isinstance(val, bool)


def _looks_like_test_set(shards: str, split: str) -> bool:
    if split.strip().lower() == "test":
        return True
    leaf = Path(shards).name.lower()
    tokens = {t for t in re.split(r"[^a-z0-9]+", leaf) if t}
    return bool(tokens & TEST_SET_TOKENS)


def validate(cfg: dict) -> dict:
    """Raise PlanError with every problem found; return cfg unchanged if fine."""
    errs = []
    t, s, pl = cfg.get("teacher", {}), cfg.get("student", {}), cfg.get("pseudo_labels", {})
    sel, q, tgt = cfg.get("selection", {}), cfg.get("quantize", {}), cfg.get("target", {})
    acc = cfg.get("acceptance", {})
    if not isinstance(acc, dict):
        errs.append("acceptance: must be an object when present")
    else:
        drop_pp = acc.get("max_exact_drop_pp")
        if drop_pp is not None and (
            not _is_num(drop_pp) or not math.isfinite(drop_pp) or drop_pp < 0
        ):
            errs.append("acceptance.max_exact_drop_pp: must be finite and >= 0")
        speedup = acc.get("min_speedup_vs_teacher")
        if speedup is not None and (
            not _is_num(speedup) or not math.isfinite(speedup) or speedup <= 0
        ):
            errs.append("acceptance.min_speedup_vs_teacher: must be finite and > 0")
    if not t.get("checkpoints"):
        errs.append("teacher.checkpoints: need at least one checkpoint")
    beam_val = t.get("beam", 1)
    if isinstance(beam_val, bool) or not isinstance(beam_val, int) or beam_val < 1:
        errs.append("teacher.beam: must be an integer >= 1")
    bad_tta = [v for v in t.get("tta", []) if v not in TTA]
    if bad_tta:
        errs.append(f"teacher.tta: unknown views {bad_tta}; allowed {list(TTA)}")
    if s.get("arm") not in ARMS:
        errs.append(f"student.arm: must be one of {list(ARMS)}")
    if s.get("decoding", "greedy") not in DECODING:
        errs.append(f"student.decoding: must be one of {list(DECODING)}")
    if not isinstance(s.get("config"), str) or not s.get("config", "").strip():
        errs.append("student.config: need a non-empty config path")
    m = pl.get("min_margin")
    if m is not None and (not _is_num(m) or not math.isfinite(m) or m < 0):
        errs.append("pseudo_labels.min_margin: must be finite and >= 0")
    d = pl.get("max_disagreement")
    if d is not None and (not _is_num(d) or not 0 <= d <= 1):
        errs.append("pseudo_labels.max_disagreement: must be in [0, 1]")
    for key, block in (("pseudo_labels", pl), ("selection", sel)):
        sh, sp = block.get("shards"), block.get("split")
        if not isinstance(sh, str) or not sh.strip() or not isinstance(sp, str) or not sp.strip():
            errs.append(f"{key}: shards and split must be non-empty strings")
            continue
        if _looks_like_test_set(sh, sp):
            errs.append(f"{key}: uses a test set ({sh}:{sp}); use train/val data only")
    if not cfg.get("leakage_eval_sets"):
        errs.append("leakage_eval_sets: list the eval sets the pseudo-labels must not overlap")
    if q.get("method", "none") not in QUANT:
        errs.append(f"quantize.method: must be one of {list(QUANT)}")
    if tgt.get("device") not in DEVICES:
        errs.append(f"target.device: must be one of {list(DEVICES)}")
    if errs:
        raise PlanError("; ".join(errs))
    return cfg


def plan(cfg: dict) -> list[dict]:
    """Ordered steps. Commands use real repo scripts where they exist."""
    t, s, pl = cfg["teacher"], cfg["student"], cfg["pseudo_labels"]
    sel, q, tgt = cfg["selection"], cfg.get("quantize", {}), cfg["target"]
    run = f"runs/{cfg.get('name', 'edge')}"
    ckpts = " ".join(f"--ckpt {c}" for c in t["checkpoints"])
    tta = f" --tta {','.join(t['tta'])}" if t.get("tta") else ""
    gate = ""
    if pl.get("min_margin") is not None:
        gate += f" --min-margin {pl['min_margin']}"
    if pl.get("max_disagreement") is not None:
        gate += f" --max-disagreement {pl['max_disagreement']}"
    student_ckpt = f"{run}/student/ckpt/best-step-<N>.pt"
    pseudo = f"{run}/pseudo"
    real_roots = list(s.get("real_roots") or [sel["shards"]])
    primary_real = real_roots[0]
    extra_real = [*real_roots[1:], f"{pseudo}/shards"]
    synth_root = s.get("synthetic_root", "data/synth-aug/shards")
    eval_keys = f"{run}/eval_keys.txt"
    val_spec = f"val={sel['shards']}:{sel['split']}"
    eval_specs = [*cfg["leakage_eval_sets"], val_spec]
    beam = "" if s.get("decoding", "greedy") == "greedy" else " --beam 5"
    q_method = q.get("method", "none")
    q_ckpt = f"{run}/student_quantized.pt" if q_method != "none" else student_ckpt
    q_out = f" --out {q_ckpt}" if q_method != "none" else ""
    if s.get("init"):
        extra_arg = f" --extra-real-root {' '.join(extra_real)}" if extra_real else ""
        train_cmd = (
            f"python scripts/prepare_real_finetune.py --ckpt {s['init']} --config {s['config']} "
            f"--synthetic-root {synth_root} --real-root {primary_real}{extra_arg} "
            f"--exclude-keys {eval_keys} --out-dir {run}/student_cfg "
            f"&& python -m ouroboros.train --config {run}/student_cfg/finetune.yaml "
            f"--out {run}/student"
        )
    else:
        roots_csv = ",".join([primary_real, *extra_real])
        train_cmd = (
            f"python -m ouroboros.train --config {s['config']} --out {run}/student "
            f"--set data.real_roots=[{roots_csv}] data.exclude_keys={eval_keys}"
        )
    steps = [
        dict(name="choose gate limits on validation", status="exists",
             cmd=f"python scripts/predict_real.py {ckpts} --beam {t.get('beam', 1)}{tta} "
                 f"--shards {sel['shards']} --split {sel['split']} --out {run}/val_teacher.csv "
                 f"--nbest-out {run}/val_teacher.jsonl && python scripts/eval_selective.py "
                 f"{run}/val_teacher.jsonl --margins 0 0.03 0.05 0.08 0.10 0.15 0.20"),
        dict(name="teacher pseudo-labels on unlabeled figures", status="exists",
             cmd=f"python scripts/predict_real.py {ckpts} --beam {t.get('beam', 1)}{tta}{gate} "
                 f"--unlabeled --shards {pl['shards']} --split {pl['split']} "
                 f"--out {run}/teacher.csv"),
        dict(name="keep usable rows -> pseudo-label manifest -> shards", status="exists",
             cmd=f"python -m lab.molecule_context {run}/teacher.csv --out {run}/teacher.jsonl "
                 f"--manifest-out {pseudo}/manifest.csv "
                 f"--source-shards {pl['shards']}:{pl['split']} "
                 f"&& python scripts/ingest_real.py --ink-crop --manifest {pseudo}/manifest.csv "
                 f"--out {pseudo}/shards"),
        dict(name="leakage gate vs all eval sets", status="exists",
             cmd="python scripts/check_leakage.py --eval "
                 + " ".join(eval_specs)
                 + f" --train pseudo={pseudo}/manifest.csv --dump-eval-keys {eval_keys}"
                 + " --fail-on-connectivity"),
        dict(name=f"train student arm {s['arm']}", status="exists",
             cmd=train_cmd),
        dict(name="score student on validation", status="exists",
             cmd=f"python scripts/predict_real.py --ckpt {student_ckpt}{beam} "
                 f"--shards {sel['shards']} --split {sel['split']} --out {run}/val_student.csv "
                 f"&& python scripts/eval_predictions.py {run}/val_student.csv "
                 f"--json {run}/val_student.json"),
        dict(name=f"quantize ({q_method})", status="exists",
             cmd=f"python -m lab.quantize {student_ckpt} --method {q_method} "
                 f"--shards {sel['shards']} --split {sel['split']} "
                 f"--report {run}/val_quantized.json{q_out}"),
        dict(name=f"latency on {tgt['device']}", status="exists",
             cmd=f"python scripts/profile_infer.py --ckpt {q_ckpt} --shards {sel['shards']} "
                 f"--split {sel['split']} --beam 1 --name student --out-dir {run}/profile"),
    ]
    for i, step in enumerate(steps, 1):
        step["step"] = i
    return steps


def emit_shell_script(cfg: dict, steps: list[dict]) -> str:
    """Render validated distillation steps into a reproducible bash script."""
    lines = [
        "#!/usr/bin/env bash",
        f"# Generated by lab.edge_plan for {cfg.get('name', 'edge')}",
        "set -euo pipefail",
        "",
    ]
    for st in steps:
        lines.append(f"# Step {st['step']}: {st['name']}")
        lines.append(st["cmd"])
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config", nargs="?", default=str(DEFAULT_CONFIG))
    p.add_argument("--dry-run", action="store_true", help="check the config and print the plan")
    p.add_argument("--json", action="store_true", help="print the plan as JSON")
    p.add_argument(
        "--emit-shell",
        type=Path,
        default=None,
        help="write validated steps as an executable .sh script",
    )
    p.add_argument(
        "--run-step",
        type=int,
        default=None,
        help="validate config and execute single step N (1-based)",
    )
    a = p.parse_args(argv)
    if not a.dry_run and a.emit_shell is None and a.run_step is None:
        print(
            "Only --dry-run (or --emit-shell / --run-step) is supported. Nothing was run.",
            file=sys.stderr,
        )
        return 2
    try:
        cfg = validate(load_config(a.config))
    except PlanError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 1
    steps = plan(cfg)
    if a.emit_shell is not None:
        a.emit_shell.parent.mkdir(parents=True, exist_ok=True)
        a.emit_shell.write_text(emit_shell_script(cfg, steps), encoding="utf-8")
        if not a.dry_run and a.run_step is None:
            print(f"wrote {len(steps)} steps to {a.emit_shell}")
            return 0
    if a.run_step is not None:
        match = next((s for s in steps if s["step"] == a.run_step), None)
        if match is None:
            print(f"step {a.run_step} out of range (1..{len(steps)})", file=sys.stderr)
            return 1
        res = subprocess.run(match["cmd"], shell=True, check=False)
        return int(res.returncode)
    if a.json:
        print(json.dumps({"name": cfg.get("name"), "dry_run": True, "steps": steps}, indent=1))
        return 0
    print(f"plan {cfg.get('name')} (dry run, nothing executed; no metrics yet)")
    for st in steps:
        print(f"{st['step']}. [{st['status']}] {st['name']}\n   $ {st['cmd']}")
        if st.get("todo"):
            print(f"   todo: {st['todo']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
