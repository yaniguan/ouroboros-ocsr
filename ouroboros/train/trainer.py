"""Training loop with exact, resumable state (for Colab disconnects).

Everything that influences the next step is restored from the checkpoint:
  * model, optimizer, LR scheduler, AMP-free (bf16 autocast needs no scaler) step counter;
  * data position: samplers are pure functions of (seed, position) -> position = step * batch;
  * augmentation randomness: rotation angles are drawn from a generator seeded by (seed, step);
  * dropout randomness: global torch (CPU + CUDA), numpy and python RNG states;
  * DataLoader worker seeding uses a private generator, so re-creating the loader on resume does
    not consume the global torch RNG.

Run directory layout: ``{out_dir}/config.yaml``, ``ckpt/last.pt``, ``log.jsonl`` (one JSON per
logged step; on resume, lines after the checkpoint step are dropped so logs never duplicate).
"""

from __future__ import annotations

import copy
import functools
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader

from ouroboros.data.loader import ShardDataset, StereoOversampled, collate, rotate_batch
from ouroboros.data.mixture import MixtureSampler
from ouroboros.decode.decoder import DecoderConfig
from ouroboros.decode.tokenizer import SmilesTokenizer
from ouroboros.eval.standardize import standardize
from ouroboros.model import (
    OCSRModel,
    build_model,
    count_params,
    initialize_finetune,
    load_model_state,
)
from ouroboros.provenance import json_sha256

_COMPILE_MODES = frozenset(
    {"default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"}
)


def _parse_channels_last(train_config: dict) -> bool:
    val = train_config.get("channels_last", False)
    if not isinstance(val, bool):
        raise ValueError("train.channels_last must be a boolean")
    return val


def _resolve_fused_adamw(train_config: dict, device: torch.device) -> bool:
    val = train_config.get("fused_adamw", False)
    if isinstance(val, bool):
        if val and device.type != "cuda":
            raise ValueError(
                "train.fused_adamw=True requires a CUDA device (use 'auto' for CPU fallback)"
            )
        return val
    if val == "auto":
        return device.type == "cuda"
    raise ValueError("train.fused_adamw must be False, True, or 'auto'")


def _parse_compile_config(train_config: dict) -> dict | None:
    backend = train_config.get("compile_backend")
    if backend is not None and (not isinstance(backend, str) or not backend):
        raise ValueError("train.compile_backend must be a non-empty string when set")
    dynamic = train_config.get("compile_dynamic", True)
    if not isinstance(dynamic, bool):
        raise ValueError("train.compile_dynamic must be a boolean")
    raw = train_config.get("compile", False)
    if isinstance(raw, bool):
        if not raw:
            return None
        mode = "default"
    elif raw == "none":
        return None
    elif isinstance(raw, str) and raw in _COMPILE_MODES:
        mode = raw
    else:
        modes = sorted(_COMPILE_MODES)
        raise ValueError(f"train.compile must be False, True, 'none', or one of {modes}")
    return {"mode": mode, "backend": backend, "dynamic": dynamic}


def _compile_callable(fn, spec: dict):
    if spec["backend"] is not None:
        return torch.compile(fn, backend=spec["backend"], dynamic=spec["dynamic"])
    return torch.compile(fn, mode=spec["mode"], dynamic=spec["dynamic"])


def _resolve_amp(train_config: dict, dev: torch.device) -> tuple[bool, torch.dtype, bool]:
    """Return ``(enabled, autocast_dtype, use_grad_scaler)`` for ``train.amp``."""
    raw = train_config.get("amp", "bf16")
    if raw in (False, None, "none", "fp32", "off"):
        return False, torch.float32, False
    if raw == "auto":
        if dev.type == "cuda":
            if torch.cuda.is_bf16_supported():
                return True, torch.bfloat16, False
            return True, torch.float16, True
        return False, torch.float32, False
    if raw == "bf16":
        if dev.type == "cuda" and not torch.cuda.is_bf16_supported():
            return True, torch.float16, True
        return True, torch.bfloat16, False
    if raw == "fp16":
        return dev.type == "cuda", torch.float16, dev.type == "cuda"
    raise ValueError(f"train.amp must be 'bf16', 'fp16', 'auto', or 'none', got {raw!r}")


def _device(cfg: dict) -> torch.device:
    want = cfg["train"].get("device", "auto")
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


def lr_lambda(step: int, warmup: int, total: int, min_ratio: float = 0.0) -> float:
    if step < warmup:
        return (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))


def rng_state() -> dict:
    st = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def save_checkpoint(path: Path, state: dict) -> float:
    """Atomic save (write temp file, then rename). Returns seconds taken."""
    t0 = time.perf_counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
        try:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return time.perf_counter() - t0


def load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def build_datasets(cfg: dict, tok: SmilesTokenizer):
    d = cfg["data"]
    excl = None
    if d.get("exclude_keys"):
        excl = frozenset(k[:14] for k in Path(d["exclude_keys"]).read_text().split())
    want_stereo = bool((cfg.get("model", {}).get("stereo_head") or {}).get("enabled", False))
    want_cip = bool((cfg.get("model", {}).get("atom_cip_head") or {}).get("enabled", False))
    synth = ShardDataset(
        d["synthetic_root"],
        "train",
        tokenizer=tok,
        max_samples=d.get("synthetic_max_samples"),
        image_size=d["image_size"],
        exclude_key14=excl,
        stereo_targets=want_stereo,
        cip_targets=want_cip,
    )
    reals = [
        ShardDataset(
            r,
            "train",
            tokenizer=tok,
            image_size=d["image_size"],
            exclude_key14=excl,
            stereo_targets=want_stereo,
            cip_targets=want_cip,
        )
        for r in d.get("real_roots", []) or []
    ]
    oversample = int(d.get("real_stereo_oversample", 1))
    if oversample < 1:
        raise ValueError("data.real_stereo_oversample must be a positive integer")
    if oversample > 1:
        reals = [StereoOversampled(ds, oversample) for ds in reals]
    real = ConcatDataset(reals) if reals else None
    return synth, real


def _validate_finetune_model_config(pretrained_model: dict, target_model: dict) -> None:
    """Allow documented ``initialize_finetune`` growth (larger ``max_len``, newly enabled
    ``stereo_head`` / ``atom_cip_head``) while rejecting incompatible architecture changes."""
    allowed_keys = {"encoder", "decoder", "stereo_head", "atom_cip_head"}
    if (set(pretrained_model) | set(target_model)) - allowed_keys:
        raise ValueError("Fine-tuning model config must match the pretrained architecture")
    if pretrained_model.get("encoder") != target_model.get("encoder"):
        raise ValueError("Fine-tuning model config must match the pretrained architecture")
    try:
        old_dec = DecoderConfig(vocab_size=1, **(pretrained_model.get("decoder") or {}))
        new_dec = DecoderConfig(vocab_size=1, **(target_model.get("decoder") or {}))
    except TypeError as exc:
        raise ValueError(
            "Fine-tuning model config must match the pretrained architecture"
        ) from exc
    if (old_dec.d_model, old_dec.n_layers, old_dec.n_heads, old_dec.d_ff) != (
        new_dec.d_model,
        new_dec.n_layers,
        new_dec.n_heads,
        new_dec.d_ff,
    ):
        raise ValueError("Fine-tuning model config must match the pretrained architecture")
    if new_dec.max_len < old_dec.max_len:
        raise ValueError(
            "Fine-tuning model config must match the pretrained architecture "
            f"(decoder max_len {new_dec.max_len} < pretrained {old_dec.max_len})"
        )
    old_sh = pretrained_model.get("stereo_head") or {}
    new_sh = target_model.get("stereo_head") or {}
    old_on = bool(old_sh.get("enabled", False))
    new_on = bool(new_sh.get("enabled", False))
    if old_on and not new_on:
        raise ValueError(
            "Fine-tuning model config must match the pretrained architecture "
            "(cannot disable pretrained stereo_head)"
        )
    if old_on and bool(old_sh.get("feedback", False)) and not bool(new_sh.get("feedback", False)):
        raise ValueError(
            "Fine-tuning model config must match the pretrained architecture "
            "(cannot disable pretrained stereo_head feedback)"
        )
    if old_on and new_on:
        if int(old_sh.get("hidden", 128)) != int(new_sh.get("hidden", 128)) or int(
            old_sh.get("out_channels", 4)
        ) != int(new_sh.get("out_channels", 4)):
            raise ValueError("Fine-tuning model config must match the pretrained architecture")
    old_cip = pretrained_model.get("atom_cip_head") or {}
    new_cip = target_model.get("atom_cip_head") or {}
    if bool(old_cip.get("enabled", False)) and not bool(new_cip.get("enabled", False)):
        raise ValueError(
            "Fine-tuning model config must match the pretrained architecture "
            "(cannot disable pretrained atom_cip_head)"
        )
    if bool(old_cip.get("enabled", False)) and bool(new_cip.get("enabled", False)):
        if int(old_cip.get("d_cip", 192)) != int(new_cip.get("d_cip", 192)) or int(
            old_cip.get("n_heads", 4)
        ) != int(new_cip.get("n_heads", 4)):
            raise ValueError("Fine-tuning model config must match the pretrained architecture")


def build_optimizer(model, train_config, device: torch.device | str | None = None):
    if device is not None:
        dev = torch.device(device)
    else:
        first_param = next(model.parameters(), None)
        dev = first_param.device if first_param is not None else torch.device("cpu")
    use_fused = _resolve_fused_adamw(train_config, dev)
    decay, no_decay = [], []
    head_decay, head_no_decay = [], []
    cip_decay, cip_no_decay = [], []
    head_mult = float(train_config.get("stereo_head_lr_mult", 1.0))
    cip_mult = float(train_config.get("atom_cip_head_lr_mult", head_mult))
    if head_mult <= 0 or cip_mult <= 0:
        raise ValueError("train.stereo_head_lr_mult and atom_cip_head_lr_mult must be positive")
    for name, parameter in model.named_parameters():
        # escnn convolutions store their filters as a flat (1-D) coefficient vector named
        # ``weights``; they are real kernels and must be decayed like ordinary conv weights.
        kernel = name.endswith(".weights")
        no_decay_param = (
            (parameter.ndim < 2 and not kernel) or name.endswith(".pos") or "norm" in name
        )
        if head_mult != 1.0 and name.startswith("stereo_head."):
            (head_no_decay if no_decay_param else head_decay).append(parameter)
        elif cip_mult != 1.0 and name.startswith("atom_cip_head."):
            (cip_no_decay if no_decay_param else cip_decay).append(parameter)
        else:
            (no_decay if no_decay_param else decay).append(parameter)
    extra = {"fused": True} if use_fused else {}
    wd = train_config.get("weight_decay", 0.05)
    groups = [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]
    if head_decay or head_no_decay:
        lr = train_config["lr"] * head_mult
        groups += [
            {"params": head_decay, "weight_decay": wd, "lr": lr},
            {"params": head_no_decay, "weight_decay": 0.0, "lr": lr},
        ]
    if cip_decay or cip_no_decay:
        lr_cip = train_config["lr"] * cip_mult
        groups += [
            {"params": cip_decay, "weight_decay": wd, "lr": lr_cip},
            {"params": cip_no_decay, "weight_decay": 0.0, "lr": lr_cip},
        ]
    return torch.optim.AdamW(
        groups,
        lr=train_config["lr"],
        betas=(0.9, 0.98),
        **extra,
    )


def build_scheduler(optimizer, train_config):
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: lr_lambda(step, train_config.get("warmup", 1000), train_config["steps"]),
    )


class Trainer:
    def __init__(self, cfg: dict, out_dir: str | Path):
        self.cfg = cfg = copy.deepcopy(cfg)
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.ckpt_path = self.out / "ckpt" / "last.pt"
        previous = load_checkpoint(self.ckpt_path) if self.ckpt_path.exists() else None
        self.config_identity = json_sha256(cfg)
        if previous is not None:
            if previous.get("schema") != 1 or "identity" not in previous:
                raise ValueError("Legacy checkpoint has no data identity; use a new run directory")
            if previous["identity"]["config"] != self.config_identity:
                raise ValueError("Checkpoint configuration mismatch (including scheduler horizon)")
        config_path = self.out / "config.yaml"
        if config_path.exists() and json_sha256(yaml.safe_load(config_path.read_text())) != (
            self.config_identity
        ):
            raise ValueError("Run directory already contains a different configuration")
        self.dev = _device(cfg)
        t = cfg["train"]
        self.channels_last = _parse_channels_last(t)
        self.compile_spec = _parse_compile_config(t)
        _resolve_fused_adamw(t, self.dev)
        self.amp_enabled, self.amp_dtype, use_scaler = _resolve_amp(t, self.dev)
        self.scaler = torch.amp.GradScaler("cuda") if use_scaler else None
        self.seed = int(cfg.get("seed", 0))
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        self.tok = SmilesTokenizer.load(cfg["data"]["vocab"])
        if cfg["data"].get("extended_smiles", False):
            from ouroboros.data.extended_smiles import extended_vocab_tokens

            self.tok.extend(extended_vocab_tokens())
        if previous is not None and previous["vocab"] != self.tok.itos:
            raise ValueError("Checkpoint vocabulary mismatch")
        self.model: OCSRModel = build_model(cfg, self.tok).to(self.dev)
        if previous is None and t.get("init_checkpoint"):
            pretrained = load_checkpoint(Path(t["init_checkpoint"]))
            _validate_finetune_model_config(pretrained["config"]["model"], cfg["model"])
            initialize_finetune(self.model, pretrained)
            del pretrained
        if self.channels_last:
            self.model.to(memory_format=torch.channels_last)
        self._compiled_loss = (
            _compile_callable(self._loss_step, self.compile_spec)
            if self.compile_spec is not None
            else None
        )
        self.opt = build_optimizer(self.model, t, device=self.dev)
        self.sched = build_scheduler(self.opt, t)
        self.step = 0
        self.synth, self.real = build_datasets(cfg, self.tok)
        f = float(cfg["data"].get("real_fraction", 0.0))
        self.sampler = MixtureSampler(
            len(self.synth), len(self.real) if self.real else 0, f, t["batch_size"], seed=self.seed
        )
        self.dataset = ConcatDataset([self.synth, self.real]) if self.real else self.synth
        self.identity = {
            "config": self.config_identity,
            "synthetic": self.synth.identity(),
            "real": [ds.identity() for ds in self.real.datasets] if self.real else [],
        }
        self.last_loss_parts = {"token_loss": 0.0, "stereo_loss": 0.0, "stereo_rows": 0}
        self.stereo_probe = None
        self._stereo_probe_batches = None
        n_probe = int(t.get("stereo_probe_samples", 0) or 0)
        if n_probe > 0:
            if self.model.stereo_head is None:
                raise ValueError("train.stereo_probe_samples needs model.stereo_head.enabled")
            # Fixed synthetic val rows: real figures have no 2D stereo targets, so the
            # held-out stereo loss is measured on rendered images whose atom positions are known.
            self.stereo_probe = ShardDataset(
                t.get("stereo_probe_root") or cfg["data"]["synthetic_root"],
                "val",
                tokenizer=self.tok,
                image_size=cfg["data"]["image_size"],
                max_samples=n_probe,
                stereo_targets=True,
            )
        self.validation = None
        self.early_stop = None
        self.validation_cfg = cfg.get("validation", {})
        if self.validation_cfg.get("enabled", False):
            v = self.validation_cfg
            for key in ("samples", "every", "patience", "batch_size"):
                if not isinstance(v.get(key), int) or isinstance(v[key], bool) or v[key] < 1:
                    raise ValueError(f"validation.{key} must be a positive integer")
            if not math.isfinite(v.get("min_delta", 0.0)) or v.get("min_delta", 0.0) < 0:
                raise ValueError("validation.min_delta must be finite and nonnegative")
            if v.get("split", "val") != "val":
                raise ValueError("Early stopping must use the val split, never train or test")
            self.validation = ShardDataset(
                v["root"],
                "val",
                image_size=cfg["data"]["image_size"],
                max_samples=v["samples"],
            )
            if len(self.validation) != v["samples"]:
                raise ValueError("Insufficient fixed validation samples")
            self.validation_truths = []
            from ouroboros.data.extended_smiles import SEP

            for i in range(len(self.validation)):
                raw_label = self.validation.meta(i)["smiles"]
                if SEP in raw_label:
                    raise ValueError(
                        "Early stopping requires plain validation labels (e.g. PMC val); "
                        "score extended attachment splits with eval_predictions.py --markush"
                    )
                truth = standardize(raw_label)
                if not truth.valid:
                    raise ValueError(f"Invalid validation label at index {i}")
                self.validation_truths.append(truth.smiles)
            self.identity["validation"] = self.validation.identity()
            self.early_stop = {
                "best_score": None,
                "best_step": None,
                "progress_score": None,
                "bad_checks": 0,
                "last_step": None,
                "stopped": False,
            }
        if previous is not None:
            self._resume(previous)
        if not config_path.exists():
            config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        out = {
            "schema": 1,
            "identity": self.identity,
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "step": self.step,
            "sampler_position": self.step * self.cfg["train"]["batch_size"],
            "rng": rng_state(),
            "config": self.cfg,
            "vocab": self.tok.itos,
            "early_stop": copy.deepcopy(self.early_stop),
        }
        if self.scaler is not None:
            out["scaler"] = self.scaler.state_dict()
        return out

    def _resume(self, st: dict) -> None:
        if st["identity"] != self.identity:
            raise ValueError("Checkpoint dataset content or sample order mismatch")
        if st["sampler_position"] != st["step"] * self.cfg["train"]["batch_size"]:
            raise ValueError("Checkpoint sampler position is inconsistent")
        if self.validation is not None:
            if st.get("early_stop") is None:
                raise ValueError("Checkpoint lacks validation/early-stop state")
            self.early_stop = copy.deepcopy(st["early_stop"])
            best_step = self.early_stop["best_step"]
            if best_step is not None and not self.best_checkpoint_path(best_step).is_file():
                raise ValueError("Best validation checkpoint is missing; restore the run bundle")
        load_model_state(self.model, st["model"])
        if self.channels_last:
            self.model.to(memory_format=torch.channels_last)
        self.opt.load_state_dict(st["opt"])
        self.sched.load_state_dict(st["sched"])
        if self.scaler is not None and "scaler" in st:
            self.scaler.load_state_dict(st["scaler"])
        self.step = st["step"]
        set_rng_state(st["rng"])
        log = self.out / "log.jsonl"
        if log.exists():  # drop log lines written after the checkpoint by the interrupted run
            keep = []
            for ln in log.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except ValueError:
                    continue
                if rec.get("step", 0) <= self.step:
                    keep.append(ln)
            log.write_text("".join(ln + "\n" for ln in keep), encoding="utf-8")
        print(f"resumed from {self.ckpt_path} at step {self.step}")

    def save(self) -> float:
        return save_checkpoint(self.ckpt_path, self.state())

    def best_checkpoint_path(self, step):
        return self.out / "ckpt" / f"best-step-{step:08d}.pt"

    @torch.no_grad()
    def validate(self) -> float:
        """Score a fixed, unaugmented val prefix without consuming training RNG."""
        if self.validation is None:
            raise ValueError("Validation is not configured")
        rng, was_training = rng_state(), self.model.training
        correct, consumed = 0, 0
        try:
            self.model.eval()
            loader = DataLoader(
                self.validation,
                batch_size=self.validation_cfg["batch_size"],
                shuffle=False,
                num_workers=0,
                generator=torch.Generator().manual_seed(12345),
            )
            for batch in loader:
                images = batch["image"].to(self.dev)
                if self.channels_last and images.ndim == 4:
                    images = images.contiguous(memory_format=torch.channels_last)
                with torch.autocast(
                    self.dev.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    predictions = self.model.generate(images)
                if len(predictions) != len(images):
                    raise ValueError("Validation predictions do not match batch size")
                for prediction in predictions:
                    pred = standardize(prediction)
                    correct += pred.valid and pred.smiles == self.validation_truths[consumed]
                    consumed += 1
        finally:
            self.model.train(was_training)
            set_rng_state(rng)
        if consumed != len(self.validation):
            raise ValueError("Validation did not score the full fixed prefix")
        return correct / consumed

    def check_validation(self) -> None:
        """Commit a validation boundary; strict best score and patience have separate rules."""
        score = self.validate()
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Validation exact match must be finite and in [0, 1]")
        state = self.early_stop
        improved = state["best_score"] is None or score > state["best_score"]
        if improved:
            state["best_score"], state["best_step"] = score, self.step
        # Small gains may update the best checkpoint without resetting patience.
        if state["progress_score"] is None or score > (
            state["progress_score"] + self.validation_cfg.get("min_delta", 0.0)
        ):
            state["progress_score"], state["bad_checks"] = score, 0
        else:
            state["bad_checks"] += 1
        state["last_step"] = self.step
        state["stopped"] = state["bad_checks"] >= self.validation_cfg["patience"]
        if improved:
            # Publish best first. last.pt then commits its pointer and patience state.
            # A crash in between leaves an unreferenced candidate; evaluation follows last.pt.
            save_checkpoint(self.best_checkpoint_path(self.step), self.state())
        self.save()
        if improved and self.validation_cfg.get("keep_only_best", False):
            # last.pt now points at the new best; superseded best files are never needed again.
            for old in (self.out / "ckpt").glob("best-step-*.pt"):
                if old != self.best_checkpoint_path(self.step):
                    old.unlink(missing_ok=True)
        self.log(
            {
                "step": self.step,
                "event": "validation",
                "exact": score,
                "count": len(self.validation),
                "early_stop": copy.deepcopy(state),
            }
        )

    # ------------------------------------------------------------------ loop
    def loader(self) -> DataLoader:
        self.sampler.set_position(self.step * self.cfg["train"]["batch_size"])
        # Runtime resource override for constrained CPU/sandbox environments.
        nw = int(os.environ.get("OUROBOROS_NUM_WORKERS", self.cfg["data"].get("num_workers", 4)))
        if nw < 0:
            raise ValueError("OUROBOROS_NUM_WORKERS must be nonnegative")
        return DataLoader(
            self.dataset,
            batch_size=self.cfg["train"]["batch_size"],
            sampler=self.sampler,
            num_workers=nw,
            collate_fn=functools.partial(collate, pad_id=self.tok.pad_id),
            pin_memory=self.dev.type == "cuda",
            prefetch_factor=4 if nw > 0 else None,
            persistent_workers=False,
            generator=torch.Generator().manual_seed(12345),  # private: keeps global RNG untouched
        )

    def augment_with_angles(self, images: torch.Tensor):
        """Arm B / C+: uniform random rotation in [0, 360) (angles depend only on seed, step).
        Returns (images, angles) with angles None when augmentation is off."""
        if not self.cfg["train"].get("rotation_aug", False):
            return images, None
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.step)
        angles = torch.rand(images.shape[0], generator=g) * 360.0
        return rotate_batch(images, angles), angles

    def augment(self, images: torch.Tensor) -> torch.Tensor:
        return self.augment_with_angles(images)[0]

    def _loss_step(
        self,
        images: torch.Tensor,
        ids: torch.Tensor,
        angles: torch.Tensor | None,
        stereo_targets: torch.Tensor | None = None,
        stereo_valid: torch.Tensor | None = None,
        cip_targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(total_loss, token_loss, stereo_loss)``; the last two are for logging."""
        loss, token_loss, stereo_loss = self.model.loss(
            images,
            ids,
            self.cfg["train"].get("label_smoothing", 0.0),
            stereo_targets=stereo_targets,
            stereo_mask=stereo_valid,
            stereo_token_weight=float(self.cfg["train"].get("stereo_token_weight", 1.0)),
            cip_targets=cip_targets,
            return_parts=True,
        )
        if hasattr(self.model.encoder, "prior_loss"):  # arm E: canonicalization prior
            loss = loss + self.model.encoder.prior_loss(angles)
        return loss, token_loss, stereo_loss

    def train_step(self, batch: dict) -> float:
        t = self.cfg["train"]
        self.model.train()
        images, angles = self.augment_with_angles(batch["image"].to(self.dev, non_blocking=True))
        if self.channels_last and images.ndim == 4:
            images = images.contiguous(memory_format=torch.channels_last)
        ids = batch["ids"].to(self.dev, non_blocking=True)
        stereo_targets = None
        stereo_valid = None
        if self.model.stereo_head is not None and "stereo_targets" in batch:
            stereo_targets = batch["stereo_targets"].to(self.dev, non_blocking=True)
            if angles is not None:
                stereo_targets = rotate_batch(stereo_targets, angles)
            if "stereo_valid" in batch:
                stereo_valid = batch["stereo_valid"].to(self.dev, non_blocking=True)
        cip_targets = (
            batch["cip_targets"].to(self.dev, non_blocking=True)
            if self.model.atom_cip_head is not None and "cip_targets" in batch
            else None
        )
        loss_fn = self._compiled_loss if self._compiled_loss is not None else self._loss_step
        with torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
            if cip_targets is not None:
                loss, token_loss, stereo_loss = loss_fn(
                    images, ids, angles, stereo_targets, stereo_valid, cip_targets
                )
            else:
                loss, token_loss, stereo_loss = loss_fn(
                    images, ids, angles, stereo_targets, stereo_valid
                )
        cip_stats = getattr(self.model, "last_cip_stats", None) or {}
        self.last_loss_parts = {
            "token_loss": float(token_loss.detach()),
            "stereo_loss": float(stereo_loss.detach()),
            "stereo_rows": int(stereo_valid.sum()) if stereo_valid is not None else (
                int(stereo_targets.shape[0]) if stereo_targets is not None else 0
            ),
            "cip_loss": float(cip_stats.get("cip_loss", 0.0)),
            "cip_rs_acc": float(cip_stats.get("cip_rs_acc", 0.0)),
            "cip_centers": int(cip_stats.get("cip_centers", 0)),
        }
        self.opt.zero_grad(set_to_none=True)
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            if t.get("grad_clip"):
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), t["grad_clip"])
            self.scaler.step(self.opt)
            self.scaler.update()
        else:
            loss.backward()
            if t.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), t["grad_clip"])
            self.opt.step()
        self.sched.step()
        self.step += 1
        return float(loss.detach())

    @torch.no_grad()
    def stereo_probe_metrics(self) -> dict:
        """Held-out stereo heatmap loss and peak hit rate on the fixed synthetic probe rows.

        ``stereo_probe_hit`` is the fraction of target peaks (cells with target >= 0.5) whose
        predicted probability is >= 0.5. Does not consume training RNG."""
        rng, was_training = rng_state(), self.model.training
        loss_sum, n_rows, hits, peaks = 0.0, 0, 0, 0
        if self._stereo_probe_batches is None:  # draw the fixed rows and targets once
            loader = DataLoader(
                self.stereo_probe,
                batch_size=int(self.cfg["train"].get("stereo_probe_batch_size", 32)),
                shuffle=False,
                num_workers=0,
                collate_fn=functools.partial(collate, pad_id=self.tok.pad_id),
            )
            self._stereo_probe_batches = [
                (b["image"][b["stereo_valid"]], b["stereo_targets"][b["stereo_valid"]])
                for b in loader
                if bool(b["stereo_valid"].any())
            ]
            set_rng_state(rng)
        try:
            self.model.eval()
            for cpu_images, cpu_targets in self._stereo_probe_batches:
                images = cpu_images.to(self.dev)
                targets = cpu_targets.to(self.dev)
                if self.channels_last:
                    images = images.contiguous(memory_format=torch.channels_last)
                with torch.autocast(
                    self.dev.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    spatial = self.model.encoder(images).spatial
                    head = self.model.stereo_head
                    loss = head.loss(spatial, targets)
                    probs = head.predict_probs(spatial).float()
                if targets.shape[-2:] != probs.shape[-2:]:
                    targets = torch.nn.functional.interpolate(
                        targets, size=probs.shape[-2:], mode="bilinear", align_corners=False
                    )
                peak = targets >= 0.5
                hits += int((probs[peak] >= 0.5).sum())
                peaks += int(peak.sum())
                loss_sum += float(loss) * images.shape[0]
                n_rows += images.shape[0]
        finally:
            self.model.train(was_training)
            set_rng_state(rng)
        return {
            "stereo_probe_loss": loss_sum / n_rows if n_rows else None,
            "stereo_probe_hit": hits / peaks if peaks else None,
            "stereo_probe_rows": n_rows,
        }

    def log(self, rec: dict) -> None:
        with open(self.out / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    def fit(self, stop_at: int | None = None, callback=None) -> None:
        """Train until ``train.steps`` (or ``stop_at``, used to simulate a disconnect)."""
        t = self.cfg["train"]
        end = min(t["steps"], stop_at) if stop_at is not None else t["steps"]
        if self.early_stop is not None and self.early_stop["stopped"]:
            return
        if self.step >= end:
            return
        if self.step == 0:
            self.log(
                {
                    "step": 0,
                    "event": "start",
                    "params": count_params(self.model),
                    "params_encoder": count_params(self.model.encoder),
                    "params_decoder": count_params(self.model.decoder),
                    "n_synth": len(self.synth),
                    "n_real": len(self.real) if self.real else 0,
                    "real_fraction": float(self.cfg["data"].get("real_fraction", 0.0)),
                    "n_validation": len(self.validation) if self.validation is not None else 0,
                }
            )
        if (
            self.validation is not None
            and self.validation_cfg.get("at_start", False)
            and self.step == 0
            and self.early_stop["last_step"] is None
        ):
            # Score the initial (e.g. released) weights first: if fine-tuning never beats them on
            # validation, the selected checkpoint is the step-0 initialization, not a regression.
            self.check_validation()
            if self.early_stop["stopped"]:
                return
        it = iter(self.loader())
        t0, n_img = time.perf_counter(), 0
        window = {
            "token_loss": 0.0,
            "stereo_loss": 0.0,
            "cip_loss": 0.0,
            "cip_rs_acc": 0.0,
            "n": 0,
            "stereo_n": 0,
            "cip_n": 0,
        }
        while self.step < end:
            batch = next(it)
            loss = self.train_step(batch)
            n_img += batch["image"].shape[0]
            parts = self.last_loss_parts
            window["token_loss"] += parts["token_loss"]
            window["n"] += 1
            if parts["stereo_rows"] > 0:
                window["stereo_loss"] += parts["stereo_loss"]
                window["stereo_n"] += 1
            if parts.get("cip_centers", 0) > 0:
                window["cip_loss"] += parts["cip_loss"]
                window["cip_rs_acc"] += parts["cip_rs_acc"]
                window["cip_n"] += 1
            if self.step % t.get("log_every", 50) == 0 or self.step == end:
                dt = time.perf_counter() - t0
                rec = {
                    "step": self.step,
                    "loss": loss,
                    "lr": self.sched.get_last_lr()[0],
                    "img_per_s": n_img / max(dt, 1e-9),
                    # means over the steps since the last log line
                    "token_loss": window["token_loss"] / max(window["n"], 1),
                }
                if self.model.stereo_head is not None:
                    rec["stereo_loss"] = (
                        window["stereo_loss"] / window["stereo_n"] if window["stereo_n"] else None
                    )
                    rec["stereo_steps"] = window["stereo_n"]
                    if self.stereo_probe is not None:
                        rec.update(self.stereo_probe_metrics())
                if self.model.atom_cip_head is not None:
                    rec["cip_loss"] = (
                        window["cip_loss"] / window["cip_n"] if window["cip_n"] else None
                    )
                    rec["cip_rs_acc"] = (
                        window["cip_rs_acc"] / window["cip_n"] if window["cip_n"] else None
                    )
                    rec["cip_steps"] = window["cip_n"]
                self.log(rec)
                t0, n_img = time.perf_counter(), 0
                window = {
                    "token_loss": 0.0,
                    "stereo_loss": 0.0,
                    "cip_loss": 0.0,
                    "cip_rs_acc": 0.0,
                    "n": 0,
                    "stereo_n": 0,
                    "cip_n": 0,
                }
            if callback is not None:
                callback(self, loss)
            if self.validation is not None and (
                self.step % self.validation_cfg["every"] == 0 or self.step == t["steps"]
            ):
                self.check_validation()
                if self.early_stop["stopped"]:
                    break
            elif self.step % t.get("ckpt_every", 1000) == 0 or self.step == t["steps"]:
                self.log({"step": self.step, "event": "ckpt", "save_sec": self.save()})
