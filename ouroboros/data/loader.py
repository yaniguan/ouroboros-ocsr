"""Map-style dataset over WebDataset tar shards, with exact (resumable) sample order.

The shards follow the WebDataset layout (``{key}.png`` + ``{key}.json`` per sample), so they
also stream with ``webdataset.WebDataset``. For training we instead index the tar members once
(offsets cached in ``{shard}.idx.json``) and read samples by random access. That makes the data
order a pure function of (seed, epoch, position), so a resumed run consumes the exact same
samples an uninterrupted run would have.

Image convention: ``ink = 1 - gray / 255`` in [0, 1], background = 0. Zero background means
rotating an image with zero fill introduces no artificial border.
"""

from __future__ import annotations

import io
import json
import math
import os
import tarfile
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from ouroboros.data.render import RenderStyle, postprocess, stereo_heatmap_from_meta
from ouroboros.decode.tokenizer import SmilesTokenizer
from ouroboros.provenance import atomic_json, file_sha256, json_sha256


def index_shard(path: str | Path) -> list[dict]:
    """Return ``[{key, png: (offset, size), json: (offset, size)}, ...]``; cached on disk."""
    path = Path(path)
    idx_path = path.with_suffix(".idx.json")
    digest = file_sha256(path)
    if idx_path.exists():
        try:
            cached = json.loads(idx_path.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and cached.get("sha256") == digest
                and cached.get("entries_sha256") == json_sha256(cached["entries"])
            ):
                return cached["entries"]
        except (ValueError, KeyError, OSError):
            pass  # old, interrupted or corrupt index: rebuild from the tar itself
    samples: dict[str, dict] = {}
    with tarfile.open(path, "r:") as tar:
        for m in tar:
            key, ext = m.name.split(".", 1)
            samples.setdefault(key, {"key": key})[ext] = (m.offset_data, m.size)
    out = [s for s in samples.values() if "png" in s and "json" in s]
    try:
        atomic_json(
            idx_path, {"sha256": digest, "entries": out, "entries_sha256": json_sha256(out)}
        )
    except OSError:
        pass  # read-only location (e.g. Drive mount): just don't cache
    return out


def list_shards(root: str | Path, split: str) -> list[Path]:
    shards = sorted(Path(root).glob(f"{split}-*.tar"))
    if not shards:
        raise FileNotFoundError(f"no {split}-*.tar shards under {root}")
    return shards


def sample_key14(meta: dict) -> str | None:
    """InChIKey connectivity block of a sample (stored for synthetic data, computed for real)."""
    if meta.get("key14"):
        return meta["key14"]
    from ouroboros.eval.standardize import leakage_key, standardize

    key = leakage_key(standardize(meta["smiles"]))
    return key[:14] if key else None


class ShardDataset(Dataset):
    """Random-access dataset over tar shards. ``max_samples`` takes a prefix (nested sizes)."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        tokenizer: SmilesTokenizer | None = None,
        max_samples: int | None = None,
        image_size: int | None = None,
        exclude_key14: frozenset | set | None = None,
        labeled: bool = True,
        stereo_targets: bool = False,
        stereo_grid_size: int | None = None,
        cip_targets: bool = False,
    ):
        """``exclude_key14``: InChIKey connectivity blocks to skip at load time (leakage control
        when shards were rendered before the real eval sets were known). The prefix of length
        ``max_samples`` is taken AFTER exclusion.

        ``labeled=False``: the shards may have no ``smiles`` metadata (images only). Samples then
        get ``smiles = ""``; leakage keys and target tokens need a label, so ``exclude_key14``
        and ``tokenizer`` are not allowed."""
        if not labeled and (
            exclude_key14 or tokenizer is not None or stereo_targets or cip_targets
        ):
            raise ValueError(
                "labeled=False cannot use exclude_key14, tokenizer, stereo_targets, or cip_targets"
            )
        if cip_targets and tokenizer is None:
            raise ValueError("cip_targets=True requires a tokenizer")
        self.split = split
        self.labeled = labeled
        self.stereo_targets = bool(stereo_targets)
        self.stereo_grid_size = stereo_grid_size
        self.cip_targets = bool(cip_targets)
        self.entries: list[tuple[Path, dict]] = []
        self._fh: dict[Path, io.BufferedReader] = {}
        self._fh_pid: int | None = os.getpid()
        self._fh_lock = threading.Lock()
        self.n_excluded = 0
        for shard in list_shards(root, split):
            for s in index_shard(shard):
                if exclude_key14 and sample_key14(self._meta_of(shard, s)) in exclude_key14:
                    self.n_excluded += 1
                    continue
                self.entries.append((shard, s))
                if max_samples is not None and len(self.entries) >= max_samples:
                    break
            if max_samples is not None and len(self.entries) >= max_samples:
                break
        self.tokenizer = tokenizer
        self.image_size = image_size

    def identity(self) -> dict:
        """Hash actual shard bytes and the selected sample order; paths may be relocated."""
        shards = list(dict.fromkeys(path for path, _ in self.entries))
        indices = {path: i for i, path in enumerate(shards)}
        return {
            "shards": [file_sha256(path) for path in shards],
            "selection": json_sha256([(indices[p], entry) for p, entry in self.entries]),
            "count": len(self),
            "image_size": self.image_size,
        }

    def __len__(self) -> int:
        return len(self.entries)

    def _read(self, shard: Path, off_size) -> bytes:
        # Handles are per process. DataLoader workers are *forked* on Linux (no pickling, so
        # __getstate__ is not called) and would otherwise inherit the parent's open file
        # objects, which share one OS file offset across all workers: concurrent seek()+read()
        # then returns bytes from another sample (e.g. PNG bytes parsed as JSON). Handles
        # opened in the parent (exclude_key14 filtering, validation truths) are therefore never
        # reused in a child, and os.pread reads at an explicit offset without touching the
        # shared position at all.
        pid = os.getpid()
        if self._fh_pid != pid:
            self._fh, self._fh_pid = {}, pid  # inherited handles belong to the parent
            self._fh_lock = threading.Lock()
        fh = self._fh.get(shard)
        if fh is None:  # opened lazily per process
            with self._fh_lock:
                fh = self._fh.get(shard)
                if fh is None:
                    fh = self._fh[shard] = open(shard, "rb")  # noqa: SIM115
        offset, size = off_size
        if hasattr(os, "pread"):
            data = os.pread(fh.fileno(), size, offset)
        else:  # pragma: no cover - Windows
            with self._fh_lock:
                fh.seek(offset)
                data = fh.read(size)
        if len(data) != size:
            raise OSError(f"short read from {shard} at {offset}: {len(data)} of {size} bytes")
        return data

    def close(self) -> None:
        with self._fh_lock:
            for fh in self._fh.values():
                fh.close()
            self._fh.clear()

    def __enter__(self) -> ShardDataset:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_fh"] = {}
        d["_fh_pid"] = None
        d["_fh_lock"] = None
        return d

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self._fh_lock is None:
            self._fh_lock = threading.Lock()

    def _meta_of(self, shard: Path, s: dict) -> dict:
        return json.loads(self._read(shard, s["json"]))

    def meta(self, i: int) -> dict:
        return self._meta_of(*self.entries[i])

    def __getitem__(self, i: int) -> dict:
        shard, s = self.entries[i]
        img = Image.open(io.BytesIO(self._read(shard, s["png"]))).convert("L")
        raw_size = img.size[0]
        meta = json.loads(self._read(shard, s["json"]))
        if (
            self.split == "train"
            and meta.get("extended")
            and meta.get("attachment_split") != "train"
        ):
            raise ValueError(
                f"refusing to load attachment_split={meta.get('attachment_split')!r} into train"
            )
        post = meta.get("post")
        if post and post.get("deferred"):  # synthetic: apply the sample's stored degradation
            img = postprocess(
                img, RenderStyle(**meta["style"]), np.random.default_rng(post["seed"])
            )
        if self.image_size is not None and img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        ink = 1.0 - torch.from_numpy(np.asarray(img, dtype=np.float32)) / 255.0
        smiles = meta["smiles"] if self.labeled else ""
        out = {"image": ink[None], "smiles": smiles, "key": s["key"], "index": i}
        if self.tokenizer is not None:
            out["ids"] = torch.tensor(self.tokenizer.encode(meta["smiles"]), dtype=torch.long)
            if getattr(self, "cip_targets", False):
                from ouroboros.data.extended_smiles import SEP
                from ouroboros.decode.stereo_align import token_cip_labels

                core_smiles = meta["smiles"].partition(SEP)[0]
                _, cip_seq = token_cip_labels(core_smiles)
                # Align with out["ids"][1:] = [*core_tokens, *suffix_tokens, <eos>]
                pad_len = len(out["ids"]) - 1 - len(cip_seq)
                out["cip_targets"] = torch.tensor(
                    [*cip_seq, *([0] * max(0, pad_len))], dtype=torch.long
                )
        if getattr(self, "stereo_targets", False):
            eff_size = self.image_size if self.image_size is not None else raw_size
            g_size = self.stereo_grid_size or max(1, eff_size // 32)
            hm, valid_2d = stereo_heatmap_from_meta(meta, raw_size=raw_size, grid_size=g_size)
            out["stereo_targets"] = torch.from_numpy(hm)
            out["stereo_valid"] = valid_2d
        return out


class ResumableSampler(Sampler[int]):
    """Infinite stream of indices: a fresh seeded permutation per epoch.

    State = number of samples already yielded; ``set_position`` makes the next yielded index
    identical to the one an uninterrupted run would have produced.
    """

    def __init__(self, n: int, seed: int = 0, shuffle: bool = True):
        self.n, self.seed, self.shuffle = n, seed, shuffle
        self.position = 0

    def set_position(self, position: int) -> None:
        self.position = position

    def _perm(self, epoch: int) -> torch.Tensor:
        if not self.shuffle:
            return torch.arange(self.n)
        g = torch.Generator().manual_seed(self.seed * 100_003 + epoch)
        return torch.randperm(self.n, generator=g)

    def __iter__(self):
        pos = self.position
        while True:
            epoch, off = divmod(pos, self.n)
            perm = self._perm(epoch)
            for j in range(off, self.n):
                yield int(perm[j])
            pos = (epoch + 1) * self.n

    def __len__(self) -> int:  # nominal (one epoch); the stream is infinite
        return self.n


def has_stereo_label(smiles: str) -> bool:
    """True when a label SMILES carries tetrahedral (@, @@) or double-bond (/, \\) stereo."""
    return any(c in smiles for c in ("@", "/", "\\"))


class StereoOversampled(Dataset):
    """``base`` with every row whose label has stereo listed ``factor`` times in total."""

    def __init__(self, base: ShardDataset, factor: int):
        if factor < 1:
            raise ValueError("factor must be a positive integer")
        self.base, self.factor = base, int(factor)
        stereo = [i for i in range(len(base)) if has_stereo_label(base.meta(i)["smiles"])]
        self.n_stereo = len(stereo)
        self.index = list(range(len(base))) + stereo * (self.factor - 1)

    def identity(self) -> dict:
        return {**self.base.identity(), "stereo_oversample": self.factor, "count": len(self)}

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        return self.base[self.index[i]]

    def meta(self, i: int) -> dict:
        return self.base.meta(self.index[i])


def collate(batch: list[dict], pad_id: int = 0) -> dict:
    images = torch.stack([b["image"] for b in batch])
    out = {
        "image": images,
        "smiles": [b["smiles"] for b in batch],
        "index": torch.tensor([b["index"] for b in batch]),
    }
    if "ids" in batch[0]:
        L = max(len(b["ids"]) for b in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        for k, b in enumerate(batch):
            ids[k, : len(b["ids"])] = b["ids"]
        out["ids"] = ids
    if "cip_targets" in batch[0]:
        L_cip = max(len(b["cip_targets"]) for b in batch)
        cip = torch.full((len(batch), L_cip), -100, dtype=torch.long)
        for k, b in enumerate(batch):
            cip[k, : len(b["cip_targets"])] = b["cip_targets"]
        out["cip_targets"] = cip
    if "stereo_targets" in batch[0]:
        out["stereo_targets"] = torch.stack([b["stereo_targets"] for b in batch])
        out["stereo_valid"] = torch.tensor(
            [bool(b.get("stereo_valid", True)) for b in batch], dtype=torch.bool
        )
    return out


def rotate_images(images: torch.Tensor, angles_deg: torch.Tensor) -> torch.Tensor:
    """Rotate a batch ``[B, C, H, W]`` counter-clockwise about the image centre (zero fill).

    Multiples of 90 deg use ``torch.rot90`` (exact pixel permutation, needed for equivariance
    tests); other angles use bilinear resampling. Content is kept inside the inscribed circle by
    the renderer, so nothing is cropped.
    """
    out = torch.empty_like(images)
    for k in range(images.shape[0]):
        a = float(angles_deg[k]) % 360.0
        q = a / 90.0
        if abs(q - round(q)) < 1e-9:
            turns = int(round(q)) % 4
            if turns % 2 == 1 and images.shape[-2] != images.shape[-1]:
                raise ValueError(
                    f"a {turns * 90} deg turn of a non-square batch {tuple(images.shape[-2:])} "
                    "would change its shape; pad the images to a square first"
                )
            out[k] = torch.rot90(images[k], turns, dims=(-2, -1))
            continue
        t = math.radians(a)
        c, s = math.cos(t), math.sin(t)
        # affine_grid maps output coords -> input coords (normalized, x right, y down). This
        # theta reproduces torch.rot90(k=1) exactly at t = 90 deg (checked in tests), so both
        # branches share one rotation convention.
        theta = torch.tensor(
            [[c, -s, 0.0], [s, c, 0.0]], dtype=torch.float32, device=images.device
        )
        grid = torch.nn.functional.affine_grid(
            theta[None], [1, *images.shape[1:]], align_corners=False
        )
        out[k] = torch.nn.functional.grid_sample(
            images[k : k + 1].float(),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )[0].to(images.dtype)
    return out


def rotate_batch(images: torch.Tensor, angles_deg: torch.Tensor) -> torch.Tensor:
    """Vectorized bilinear rotation (same convention as ``rotate_images``), for augmentation."""
    t = torch.deg2rad(angles_deg.to(images.device, torch.float32))
    c, s = torch.cos(t), torch.sin(t)
    z = torch.zeros_like(c)
    theta = torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1)], 1)
    grid = torch.nn.functional.affine_grid(theta, list(images.shape), align_corners=False)
    return torch.nn.functional.grid_sample(
        images.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
    ).to(images.dtype)
