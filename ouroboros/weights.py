"""Export trusted training checkpoints, or fetch checksum-verified release weights.

python -m ouroboros.weights fetch --arm C
python -m ouroboros.weights fetch --arm C --pure-torch
python -m ouroboros.weights info
python -m ouroboros.weights export --checkpoint RUN/ckpt/best-step-00010000.pt --arm C --pure-torch
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import urllib.request
import warnings
from pathlib import Path


def has_escnn() -> bool:
    """Return True when escnn is importable in the current Python environment."""
    if "escnn" in sys.modules:
        return sys.modules["escnn"] is not None
    return importlib.util.find_spec("escnn") is not None


def resolve_checkpoint_path(path: str | Path) -> Path:
    """Prefer ``ouroboros-C-pure.pt`` when ``ouroboros-C.pt`` is requested without ``escnn``."""
    p = Path(path)
    if p.name == "ouroboros-C.pt" and (not p.is_file() or not has_escnn()):
        pure = p.with_name("ouroboros-C-pure.pt")
        if pure.is_file() and (not p.is_file() or not has_escnn()):
            return pure
    return p


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_checkpoint(
    checkpoint: Path, output: Path, arm: str, *, pure_torch: bool = False
) -> dict:
    """Input must be trusted: training states include Python/NumPy RNG objects."""
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model_cfg = {
        "data": {"image_size": cfg["data"]["image_size"]},
        "model": copy.deepcopy(cfg["model"]),
    }
    weights = state["model"]
    if pure_torch:
        from ouroboros.decode.tokenizer import SmilesTokenizer
        from ouroboros.hf import EXPORTED_ENCODER_TYPES, inference_state
        from ouroboros.model import build_model, load_model_state

        tok = SmilesTokenizer(state["vocab"])
        built = build_model(model_cfg, tok).cpu()
        cpu_weights = {k: v.cpu() if hasattr(v, "cpu") else v for k, v in weights.items()}
        load_model_state(built, cpu_weights)
        built.eval()
        enc_type = model_cfg["model"]["encoder"]["type"]
        if enc_type in EXPORTED_ENCODER_TYPES and hasattr(built.encoder, "export"):
            built.encoder = built.encoder.export()
            model_cfg["model"]["encoder"]["type"] = EXPORTED_ENCODER_TYPES[enc_type]
        weights = inference_state(built.state_dict())

    # Keep only inference configuration: no machine paths, optimizer, RNG or training data.
    inference = {
        "format": "ouroboros-inference-v1",
        "arm": arm,
        "model": weights,
        "config": model_cfg,
        "vocab": state["vocab"],
        "step": state["step"],
        "source_checkpoint_sha256": digest(checkpoint),
    }
    if pure_torch:
        inference["pure_torch"] = True
        if arm in ("C", "D") and output.name == f"ouroboros-{arm}.pt":
            warnings.warn(
                f"Writing pure-PyTorch export to escnn filename {output.name!r}; "
                f"use 'ouroboros-{arm}-pure.pt' so escnn callers do not confuse formats.",
                UserWarning,
                stacklevel=2,
            )
    # Config/vocabulary should be plain JSON, and every weight a tensor.
    json.dumps({k: v for k, v in inference.items() if k != "model"})
    if not all(isinstance(value, torch.Tensor) for value in inference["model"].values()):
        raise ValueError("Unexpected non-tensor model state")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    torch.save(inference, output)
    restored = torch.load(output, map_location="cpu", weights_only=True)
    for key, value in inference["model"].items():
        if not torch.equal(value, restored["model"][key]):
            raise ValueError(f"Export changed weight {key}")
    return {
        "arm": arm,
        "filename": output.name,
        "bytes": output.stat().st_size,
        "sha256": digest(output),
        "step": state["step"],
        "source_checkpoint_sha256": inference["source_checkpoint_sha256"],
    }


def resolve_weight_entry(manifest: dict, arm: str, *, mode: str = "auto") -> dict:
    """Select the manifest entry for ``arm`` under ``mode`` ('auto', 'pure-torch', 'escnn')."""
    if arm == "C-pure":
        return manifest["weights"]["C"]["pure_torch"]
    entry = manifest["weights"][arm]
    if arm == "C" and "pure_torch" in entry:
        if mode == "pure-torch":
            return entry["pure_torch"]
        if mode == "auto" and not has_escnn():
            return entry["pure_torch"]
    return entry


def fetch(entry: dict, directory: Path) -> Path:
    filename = entry["filename"]
    if Path(filename).name != filename or filename in ("", ".", ".."):
        raise ValueError("Invalid weight filename")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / filename
    if target.exists():
        if target.stat().st_size == entry["bytes"] and digest(target) == entry["sha256"]:
            return target
        raise ValueError(
            f"Existing file has a different checksum: {target}; move it before retrying"
        )
    url = entry["url"]
    if not url.startswith("https://github.com/yaniguan/ouroboros-ocsr/releases/download/"):
        raise ValueError("Weight URL is outside the project's release assets")
    fd, name = tempfile.mkstemp(prefix=filename + ".", suffix=".part", dir=directory)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as output, urllib.request.urlopen(url, timeout=120) as response:
            count = 0
            while chunk := response.read(1024 * 1024):
                count += len(chunk)
                if count > entry["bytes"]:
                    raise ValueError("Download exceeds the expected weight size")
                output.write(chunk)
        if temporary.stat().st_size != entry["bytes"] or digest(temporary) != entry["sha256"]:
            raise ValueError("Weight download checksum mismatch; no checkpoint installed")
        temporary.replace(target)
        return target
    finally:
        temporary.unlink(missing_ok=True)


PRESETS = ("param-matched", "real-v2", "handdrawn", "stereo-v3", "stereo-v4", "edge")


def load_manifest() -> dict:
    return json.loads(Path(__file__).with_name("weights.json").read_text(encoding="utf-8"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    download = sub.add_parser("fetch", help="download published weights and verify SHA256")
    download.add_argument(
        "--arm",
        choices=("A", "B", "C", "C-pure", "D", "all"),
        default=None,
        help="checkpoint arm to fetch (default: C, or all files in --preset)",
    )
    download.add_argument(
        "--preset",
        choices=PRESETS,
        default=None,
        help="named v0.2.0 bundle (MIT param-matched, or CC-BY-NC-4.0 real/handdrawn/stereo/edge)",
    )
    download.add_argument("--out", type=Path, default=Path("checkpoints"))
    fmt = download.add_mutually_exclusive_group()
    fmt.add_argument(
        "--pure-torch",
        action="store_true",
        help="prefer zero-escnn pure-PyTorch inference weights when available",
    )
    fmt.add_argument(
        "--escnn",
        action="store_true",
        help="require raw escnn steerable basis weights (for fine-tuning)",
    )
    sub.add_parser("info", help="show published release weight domain, licenses, and checksums")
    export = sub.add_parser("export", help="export a TRUSTED training checkpoint for inference")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--arm", choices=("A", "B", "C", "D"), required=True)
    export.add_argument("--out", type=Path, default=Path("dist/weights"))
    export.add_argument(
        "--pure-torch",
        action="store_true",
        help="expand steerable filters into pure-PyTorch Conv2d weights (zero escnn at inference)",
    )
    args = ap.parse_args(argv)
    if args.command == "export":
        suffix = "-pure" if args.pure_torch else ""
        out_file = args.out / f"ouroboros-{args.arm}{suffix}.pt"
        receipt_file = args.out / f"{args.arm}{suffix}-receipt.json"
        escnn_file = args.out / f"ouroboros-{args.arm}.pt"
        if args.pure_torch and escnn_file != out_file and escnn_file.is_file():
            try:
                import torch

                existing = torch.load(escnn_file, map_location="cpu", weights_only=True)
                if isinstance(existing, dict) and existing.get("pure_torch"):
                    msg = (
                        f"[ouroboros.weights] WARNING: {escnn_file} contains a pure-PyTorch "
                        f"export under the escnn filename; writing pure export to {out_file}."
                    )
                    warnings.warn(msg, UserWarning, stacklevel=2)
                    print(msg, file=sys.stderr)
            except Exception:
                pass
        result = export_checkpoint(
            args.checkpoint,
            out_file,
            args.arm,
            pure_torch=args.pure_torch,
        )
        receipt_file.write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2))
    elif args.command == "info":
        manifest = load_manifest()
        info = {
            "version": manifest["version"],
            "training_domain": manifest.get("training_domain"),
            "license": manifest.get("license"),
            "escnn_installed": has_escnn(),
            "note": manifest.get("real_benchmark_note"),
            "arms": {
                arm: {
                    "filename": e["filename"],
                    "bytes": e["bytes"],
                    "sha256": e["sha256"],
                    "requires_escnn": e.get("requires_escnn", False),
                    "pure_torch_filename": e.get("pure_torch", {}).get("filename"),
                }
                for arm, e in manifest["weights"].items()
            },
            "presets": {
                pname: {
                    "version": p["version"],
                    "license": p["license"],
                    "training_domain": p["training_domain"],
                    "files": [f["filename"] for f in p["files"]],
                }
                for pname, p in manifest.get("presets", {}).items()
            },
        }
        print(json.dumps(info, indent=2))
    elif args.preset is not None:
        manifest = load_manifest()
        preset = manifest.get("presets", {}).get(args.preset)
        if preset is None:
            raise SystemExit(f"Preset {args.preset!r} is not configured in weights.json")
        print(
            f"[ouroboros.weights] Preset {args.preset} ({preset['version']}) · "
            f"{preset['training_domain']} · License: {preset['license']}",
            file=sys.stderr,
        )
        if pnote := preset.get("note"):
            print(f"[ouroboros.weights] Note: {pnote}", file=sys.stderr)
        entries = list(preset["files"])
        if args.arm and args.arm != "all":
            target_arm = "C" if args.arm == "C-pure" else args.arm
            entries = [e for e in entries if e.get("arm") == target_arm]
            if not entries:
                raise SystemExit(
                    f"No arm {args.arm!r} checkpoint in preset {args.preset!r}"
                )
        for entry in entries:
            print(fetch(entry, args.out))
    else:
        manifest = load_manifest()
        mode = "pure-torch" if args.pure_torch else ("escnn" if args.escnn else "auto")
        arm_sel = args.arm or "C"
        if arm_sel == "D":
            raise SystemExit(
                "Arm D is part of the v0.2.0-mit suite; use: "
                "python -m ouroboros.weights fetch --preset param-matched --arm D"
            )
        arms = ("A", "B", "C") if arm_sel == "all" else (arm_sel,)
        print(
            f"[ouroboros.weights] Release {manifest['version']} · "
            f"{manifest.get('training_domain', 'synthetic pilot')} · "
            f"License: {manifest.get('license', 'MIT')}",
            file=sys.stderr,
        )
        if note := manifest.get("real_benchmark_note"):
            print(f"[ouroboros.weights] Note: {note}", file=sys.stderr)
        for arm in arms:
            entry = resolve_weight_entry(manifest, arm, mode=mode)
            if arm == "C" and mode == "auto" and not has_escnn():
                print(
                    "[ouroboros.weights] escnn not installed -> fetching pure-PyTorch "
                    f"{entry['filename']} (zero gfortran/escnn needed).",
                    file=sys.stderr,
                )
            print(fetch(entry, args.out))


if __name__ == "__main__":
    main()
