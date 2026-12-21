"""Align decoded SMILES stereocenters with 2D SpatialStereoHead heatmaps and TokenAtomCIPHead.

Modes (``align_mode``):
  * ``"net_count"`` (v3 baseline):
      Compares net scalar ``n_R - n_S`` across the whole molecule against the global ``(R) - (S)``
      activation of ``SpatialStereoHead`` and flips ``smi -> mirror_smiles(smi)`` when opposite.
      Exact on 1-center and homochiral molecules, but blind whenever ``n_R == n_S`` (e.g.
      heterochiral ``(2R, 3S)`` vs ``(2S, 3R)`` pairs).
  * ``"bipartite"`` (v4 Part A — 2D graph-to-heatmap registration + Hungarian assignment):
      Computes 2D RDKit depiction coordinates of ``mol``, registers the heavy-atom + bond skeleton
      onto the input image ink distribution (and handedness-blind stereo salience) over ``O(2)``
      (rotations + reflections + isotropic scale/translation) using batched ``[2 * N_angles,
      N_points, 2]`` tensor transforms + ``F.grid_sample`` bilinear evaluation, matches the ``K``
      projected tetrahedral stereocenters to sub-cell ``(R)/(S)`` heatmap peaks via Hungarian
      bipartite assignment + local bilinear readout, and sets RDKit ``CHI_TETRAHEDRAL_CW`` /
      ``CCW`` tags so every individual stereocenter achieves its target ``(R)/(S)`` CIP
      configuration.
  * ``"token_cip_fusion"`` (v4 Part B — TokenAtomCIPHead + 2D bipartite fusion):
      Maps ``TokenAtomCIPHead`` per-token ``(none, R, S)`` log-odds directly to the corresponding
      RDKit atom via exact SMILES token-order tracking, fused with ``"bipartite"`` 2D spatial
      log-odds when ``head_logits`` are available.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem, rdCIPLabeler, rdDepictor, rdMolDescriptors

from ouroboros.decode.tokenizer import SmilesTokenizer, tokenize
from ouroboros.eval.standardize import standardize
from ouroboros.geometry.propagation import mirror_smiles
from ouroboros.labels import (
    _BRACKET,
    LABEL_ISOTOPES,
    labelled_smiles,
    normalize_labels,
    set_draw_labels,
)

ALIGN_MODES = ("net_count", "bipartite", "token_cip_fusion")

_ORGANIC_ATOM_TOKENS = frozenset(
    {"B", "Br", "C", "Cl", "N", "O", "S", "P", "F", "I", "b", "c", "n", "o", "s", "p", "*"}
)


def is_atom_token(tok: str) -> bool:
    """True when token ``tok`` creates an atom in ``MolFromSmiles(..., sanitize=False)``."""
    return tok.startswith("[") or tok in _ORGANIC_ATOM_TOKENS


def cip_counts(mol: Chem.Mol) -> tuple[int, int]:
    """Return ``(n_R, n_S)`` CIP tetrahedral counts for ``mol``."""
    m = Chem.Mol(mol)
    rdCIPLabeler.AssignCIPLabels(m)
    n_r = 0
    n_s = 0
    for atom in m.GetAtoms():
        if atom.HasProp("_CIPCode"):
            code = atom.GetProp("_CIPCode").upper()
            if code == "R":
                n_r += 1
            elif code == "S":
                n_s += 1
    return n_r, n_s


def atom_cip_map(mol: Chem.Mol) -> dict[int, str]:
    """Return ``{atom_idx: 'R' | 'S'}`` for enantiomorphic CIP tetrahedral centers in ``mol``.

    Pseudoasymmetric / achiral cis-trans descriptors (lowercase ``'r'`` / ``'s'`` in IUPAC 2013,
    which are invariant under reflection) are intentionally excluded.
    """
    m = Chem.Mol(mol)
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    rdCIPLabeler.AssignCIPLabels(m)
    out: dict[int, str] = {}
    for atom in m.GetAtoms():
        if atom.HasProp("_CIPCode"):
            code = atom.GetProp("_CIPCode")
            if code in ("R", "S"):
                out[atom.GetIdx()] = code
    return out


def parse_smiles_with_token_positions(smiles: str) -> tuple[Chem.Mol | None, list[str]]:
    """Parse ``smiles`` stamping ``_tok_pos`` (index in ``tokenize(smiles)``) on each atom."""
    if not smiles or not smiles.strip():
        return None, []
    try:
        toks = tokenize(smiles.strip())
    except ValueError:
        return None, []
    norm_s = normalize_labels(smiles.strip())
    mapped_s = _BRACKET.sub(
        lambda m: f"[{LABEL_ISOTOPES[m[1]]}*]" if m[1] in LABEL_ISOTOPES else m[0],
        norm_s,
    )
    mol = Chem.MolFromSmiles(mapped_s, sanitize=False)
    if mol is None or mol.GetNumAtoms() == 0:
        return None, toks
    atom_tok_positions = [i for i, t in enumerate(toks) if is_atom_token(t)]
    if len(atom_tok_positions) != mol.GetNumAtoms():
        return None, toks
    for atom_idx, tok_pos in enumerate(atom_tok_positions):
        atom = mol.GetAtomWithIdx(atom_idx)
        atom.SetIntProp("_tok_pos", int(tok_pos))
        if atom.GetAtomicNum() == 0 and atom.HasProp("atomLabel"):
            lbl = atom.GetProp("atomLabel")
            if lbl not in LABEL_ISOTOPES:
                return None, toks
            atom.SetIsotope(LABEL_ISOTOPES[lbl])
    try:
        Chem.SanitizeMol(mol)
        mol = Chem.RemoveHs(mol)
    except Exception:  # noqa: BLE001
        return None, toks
    set_draw_labels(mol)
    return mol, toks


def token_cip_labels(smiles: str) -> tuple[list[str], list[int]]:
    """Compute per-token CIP targets ``y_t in {0: none, 1: R, 2: S}`` for ``tokenize(smiles)``."""
    mol, toks = parse_smiles_with_token_positions(smiles)
    if not toks:
        return [], []
    y = [0] * len(toks)
    if mol is None:
        return toks, y
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    rdCIPLabeler.AssignCIPLabels(mol)
    for atom in mol.GetAtoms():
        if atom.HasProp("_tok_pos") and atom.HasProp("_CIPCode"):
            tpos = int(atom.GetIntProp("_tok_pos"))
            code = atom.GetProp("_CIPCode")
            if 0 <= tpos < len(y):
                if code == "R":
                    y[tpos] = 1
                elif code == "S":
                    y[tpos] = 2
    return toks, y


def chiral_tetrahedral_atoms_with_cips(
    mol: Chem.Mol, *, include_unspecified: bool = False
) -> tuple[list[int], dict[int, str]]:
    """Return ``(chiral_atom_indices, initial_cip_map)`` avoiding duplicate CIP labeling."""
    candidates: list[int] = []
    seen: set[int] = set()
    for info in Chem.FindPotentialStereo(
        Chem.Mol(mol), cleanIt=True, flagPossible=include_unspecified
    ):
        if info.type != Chem.StereoType.Atom_Tetrahedral:
            continue
        if not include_unspecified and info.specified != Chem.StereoSpecified.Specified:
            continue
        idx = int(info.centeredOn)
        if idx not in seen:
            seen.add(idx)
            candidates.append(idx)
    if not candidates:
        for atom in mol.GetAtoms():
            if atom.GetChiralTag() in (
                Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
            ):
                idx = atom.GetIdx()
                if idx not in seen:
                    seen.add(idx)
                    candidates.append(idx)
    if not candidates:
        return [], {}

    cips = atom_cip_map(mol)
    out: list[int] = []
    for idx in candidates:
        if idx in cips:
            out.append(idx)
            continue
        probe = Chem.Mol(mol)
        for tag in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            probe.GetAtomWithIdx(idx).SetChiralTag(tag)
            if idx in atom_cip_map(probe):
                out.append(idx)
                break
    return out, cips


def chiral_tetrahedral_atoms(mol: Chem.Mol, *, include_unspecified: bool = False) -> list[int]:
    """Return atom indices of tetrahedral stereocenters that admit CIP ``(R)``/``(S)`` labels.

    Achiral ring cis/trans centers (which carry ``@``/``@@`` without ``(R)``/``(S)`` CIP codes)
    are intentionally excluded so their relative ring geometry is preserved untouched.
    """
    return chiral_tetrahedral_atoms_with_cips(mol, include_unspecified=include_unspecified)[0]


def _bridged_feasible(mol: Chem.Mol) -> bool:
    """Verify bridged ring stereochemistry is 3D-embeddable to avoid impossible cages."""
    if rdMolDescriptors.CalcNumBridgeheadAtoms(mol) == 0:
        return True
    m = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xF00D
    params.maxIterations = 4
    params.enforceChirality = True
    return AllChem.EmbedMolecule(m, params) == 0


def _set_target_atom_cip_labels_with_flag(
    mol: Chem.Mol,
    desired_cip: dict[int, str],
    *,
    initial_cips: dict[int, str] | None = None,
) -> tuple[Chem.Mol, bool]:
    """Return ``(aligned_mol, was_modified)`` with ``CW``/``CCW`` tags matching ``desired_cip``."""
    if not desired_cip:
        return Chem.Mol(mol), False
    m = Chem.Mol(mol)
    active: dict[int, str] = {}
    any_tag_modified = False
    for idx, code in desired_cip.items():
        c = code.upper()
        if c not in ("R", "S") or not (0 <= idx < m.GetNumAtoms()):
            continue
        atom = m.GetAtomWithIdx(idx)
        if atom.GetChiralTag() not in (
            Chem.ChiralType.CHI_TETRAHEDRAL_CW,
            Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
        ):
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
            any_tag_modified = True
        active[idx] = c
    if not active:
        return Chem.Mol(mol), False

    cur_cips = (
        dict(initial_cips)
        if (initial_cips is not None and not any_tag_modified)
        else atom_cip_map(m)
    )
    for _pass in range(2):
        changed = False
        for idx, want in active.items():
            got = cur_cips.get(idx)
            if got in ("R", "S") and got != want:
                atom = m.GetAtomWithIdx(idx)
                cur_tag = atom.GetChiralTag()
                atom.SetChiralTag(
                    Chem.ChiralType.CHI_TETRAHEDRAL_CCW
                    if cur_tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW
                    else Chem.ChiralType.CHI_TETRAHEDRAL_CW
                )
                changed = True
                any_tag_modified = True
        if not changed:
            break
        cur_cips = atom_cip_map(m)

    if not any_tag_modified and all(cur_cips.get(idx) == want for idx, want in active.items()):
        return m, False

    unresolved = [idx for idx, want in active.items() if cur_cips.get(idx) != want]
    if unresolved and len(active) <= 6:
        idxs = list(active.keys())
        best_mol = m
        best_hits = sum(1 for k, w in active.items() if cur_cips.get(k) == w)
        tags = (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        for bits in range(1 << len(idxs)):
            cand = Chem.Mol(m)
            for j, idx in enumerate(idxs):
                cand.GetAtomWithIdx(idx).SetChiralTag(tags[(bits >> j) & 1])
            c_map = atom_cip_map(cand)
            hits = sum(1 for k, w in active.items() if c_map.get(k) == w)
            if hits > best_hits:
                best_hits = hits
                best_mol = cand
                if hits == len(active):
                    break
        m = best_mol

    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    if not _bridged_feasible(m):
        return Chem.Mol(mol), False
    return m, True


def set_target_atom_cip_labels(mol: Chem.Mol, desired_cip: dict[int, str]) -> Chem.Mol:
    """Return a copy of ``mol`` with ``CHI_TETRAHEDRAL_CW``/``CCW`` set to match ``desired_cip``."""
    return _set_target_atom_cip_labels_with_flag(mol, desired_cip)[0]


def hungarian_assign(cost: np.ndarray) -> list[tuple[int, int]]:
    """Exact minimum-cost bipartite matching on rectangular ``[N, M]`` cost matrix (zero scipy)."""
    c = np.asarray(cost, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] == 0 or c.shape[1] == 0:
        return []
    transposed = False
    if c.shape[0] > c.shape[1]:
        c = c.T
        transposed = True
    n, m = c.shape
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int64)
    way = np.zeros(m + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            row = c[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, m + 1):
        if p[j] > 0:
            r_idx = int(p[j] - 1)
            c_idx = int(j - 1)
            pairs.append((c_idx, r_idx) if transposed else (r_idx, c_idx))
    pairs.sort(key=lambda rc: rc[0])
    return pairs


def _bilinear_sample_2d(grid: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Sample ``grid [H, W]`` at normalized ``uv [..., 2]`` in ``[0, 1]^2`` (pixel-centered)."""
    h, w = grid.shape
    gx = np.clip(uv[..., 0] * w - 0.5, 0.0, max(w - 1, 0))
    gy = np.clip(uv[..., 1] * h - 0.5, 0.0, max(h - 1, 0))
    x0 = np.floor(gx).astype(np.int64)
    y0 = np.floor(gy).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = gx - x0
    wy = gy - y0
    v00 = grid[y0, x0]
    v10 = grid[y0, x1]
    v01 = grid[y1, x0]
    v11 = grid[y1, x1]
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) + wy * ((1.0 - wx) * v01 + wx * v11)


_BINOMIAL_KERNEL_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_binomial_kernel(device: torch.device) -> torch.Tensor:
    k = _BINOMIAL_KERNEL_CACHE.get(device)
    if k is None:
        k1 = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32, device=device)
        k = (k1[:, None] * k1[None, :] / 16.0)[None, None]
        _BINOMIAL_KERNEL_CACHE[device] = k
    return k


def _smooth_ink_grid_batch(images: torch.Tensor, target_res: int = 96) -> torch.Tensor:
    """Batched C4-symmetric downsample + 3-pass binomial blur -> ``[B, 1, S, S]`` in ``[0, 1]``."""
    x = images.detach().to(dtype=torch.float32)
    if x.ndim == 2:
        x = x[None, None]
    elif x.ndim == 3:
        x = x[:, None]
    elif x.ndim == 4 and x.shape[1] != 1:
        x = x[:, :1]
    h, w = x.shape[-2:]
    if h == w and h > target_res and h % target_res == 0:
        stride = h // target_res
        x = F.avg_pool2d(x, kernel_size=stride, stride=stride)
    elif (h, w) != (target_res, target_res):
        x = F.interpolate(x, size=(target_res, target_res), mode="bilinear", align_corners=False)
    k2 = _get_binomial_kernel(x.device)
    for _ in range(3):
        x = F.conv2d(x, k2, padding=1)
    mx = x.amax(dim=(-2, -1), keepdim=True)
    return torch.where(mx > 1e-6, x / mx.clamp_min(1e-6), x)


def _smooth_ink_grid(image: torch.Tensor | np.ndarray, target_res: int = 96) -> np.ndarray:
    """Downsample & C4-symmetrically blur ``image`` to ``[S, S]`` float32 ink in ``[0, 1]``."""
    t = torch.as_tensor(image, dtype=torch.float32).detach().cpu()
    if t.ndim == 3:
        t = t[0]
    if t.ndim != 2:
        raise ValueError(f"Expected 2D or [1, H, W] image, got {tuple(t.shape)}")
    return _smooth_ink_grid_batch(t, target_res=target_res)[0, 0].numpy()


def _moments_2d_batch(
    fields: torch.Tensor, floor: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched 1D-marginal ``O(2)``-equivariant centroid & RMS radius on ``[B, H, W]``.

    Uses separable row/column marginals ``wx = sum_y w``, ``wy = sum_x w`` in float64 to avoid
    allocating ``[B, H, W]`` 2D meshgrids while matching full 2D float64 moments to ``< 1e-14``.
    Returns ``(centers [B, 2], rms [B], valid [B])`` on CPU.
    """
    f = fields.detach()
    if f.ndim == 4:
        f = f[:, 0]
    w = (f.to(dtype=torch.float32) - float(floor)).clamp_min(0.0)
    b, h, wd = w.shape
    wx = w.sum(dim=-2).to(dtype=torch.float64).cpu()  # [B, W]
    wy = w.sum(dim=-1).to(dtype=torch.float64).cpu()  # [B, H]
    mass = wy.sum(dim=-1)  # [B]
    valid = mass > 1e-8
    safe_mass = torch.where(valid, mass, torch.ones_like(mass))

    xs = (torch.arange(wd, dtype=torch.float64) + 0.5) / float(wd)
    ys = (torch.arange(h, dtype=torch.float64) + 0.5) / float(h)
    cx = (wx * xs[None, :]).sum(dim=-1) / safe_mass
    cy = (wy * ys[None, :]).sum(dim=-1) / safe_mass
    rx2 = (wx * (xs[None, :] - cx[:, None]).square()).sum(dim=-1)
    ry2 = (wy * (ys[None, :] - cy[:, None]).square()).sum(dim=-1)
    r2 = ((rx2 + ry2) / safe_mass).clamp_min(1e-8)
    centers = torch.stack([cx, cy], dim=-1).to(dtype=torch.float32)
    rms = torch.sqrt(r2).to(dtype=torch.float32)
    return centers, rms, valid


def _radial_rms(pts_0: np.ndarray) -> float:
    """RMS distance of centred points ``[M, 2]`` from the origin.

    This is the source-side counterpart of the radial RMS of ``_moments_2d`` /
    ``_moments_2d_batch`` (``sqrt(E[dx^2 + dy^2])``), so their ratio is the layout scale. The
    per-coordinate RMS ``sqrt(mean(pts_0**2))`` is smaller by ``sqrt(2)`` and would start every
    registration ~41% too large, beyond what the +-10% scale search can undo.
    """
    return float(math.sqrt(float((pts_0**2).sum(axis=-1).mean()) + 1e-8))


def _moments_2d(field: np.ndarray, floor: float) -> tuple[np.ndarray, float] | None:
    """O(2)-equivariant centroid ``(ux, uy)`` and RMS radius of ``clamp(field - floor, 0)``."""
    w = np.maximum(field - floor, 0.0).astype(np.float64)
    mass = float(w.sum())
    if mass <= 1e-8:
        return None
    h, wd = field.shape
    xs = (np.arange(wd, dtype=np.float64) + 0.5) / float(wd)
    ys = (np.arange(h, dtype=np.float64) + 0.5) / float(h)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    cx = float((w * xx).sum() / mass)
    cy = float((w * yy).sum() / mass)
    r2 = float((w * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / mass)
    return np.array([cx, cy], dtype=np.float32), float(math.sqrt(max(r2, 1e-8)))


@functools.lru_cache(maxsize=2048)
def _cached_2d_skeletons_from_molblock_key(
    atom_order_smiles: str,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    mol = Chem.MolFromSmiles(atom_order_smiles, sanitize=True)
    if mol is None:
        return ()
    return tuple(_compute_2d_skeletons_uncached(mol))


def clear_stereo_align_caches() -> None:
    """Clear 2D RDKit layout cache (used for cold-start latency benchmarks)."""
    _cached_2d_skeletons_from_molblock_key.cache_clear()


def _compute_2d_skeletons_uncached(mol: Chem.Mol) -> list[tuple[np.ndarray, np.ndarray]]:
    base = Chem.RemoveHs(Chem.Mol(mol))
    n_atoms = base.GetNumAtoms()
    if n_atoms == 0:
        return []
    layouts: list[tuple[np.ndarray, np.ndarray]] = []
    try_coordgen = (False, True) if 4 <= n_atoms <= 64 else (False,)
    b_idx = (
        np.array(
            [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in base.GetBonds()], dtype=np.int64
        )
        if base.GetNumBonds() > 0
        else None
    )
    for use_cg in try_coordgen:
        m2d = Chem.Mol(base)
        rdDepictor.SetPreferCoordGen(use_cg)
        try:
            rdDepictor.Compute2DCoords(m2d)
        except Exception:  # noqa: BLE001
            continue
        finally:
            rdDepictor.SetPreferCoordGen(False)
        conf = m2d.GetConformer()
        # Extract all 3D conformer positions at once via C++ GetPositions()
        pos3d = conf.GetPositions().astype(np.float32)
        atom_xy = np.empty((n_atoms, 2), dtype=np.float32)
        atom_xy[:, 0] = pos3d[:, 0]
        atom_xy[:, 1] = -pos3d[:, 1]
        if b_idx is not None:
            p0 = atom_xy[b_idx[:, 0]]
            p1 = atom_xy[b_idx[:, 1]]
            skel_xy = np.concatenate(
                [
                    atom_xy,
                    0.75 * p0 + 0.25 * p1,
                    0.50 * p0 + 0.50 * p1,
                    0.25 * p0 + 0.75 * p1,
                ],
                axis=0,
            )
        else:
            skel_xy = atom_xy
        layouts.append((atom_xy, skel_xy))
    return layouts


def _candidate_2d_skeletons(
    mol: Chem.Mol, *, use_cache: bool = False
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 1-2 candidate ``(atom_xy [N, 2], skeleton_xy [M, 2])`` 2D layouts for ``mol``."""
    if not use_cache:
        return _compute_2d_skeletons_uncached(mol)
    base = Chem.RemoveHs(Chem.Mol(mol))
    if base.GetNumAtoms() == 0:
        return []
    # Preserve exact input atom order and tetrahedral/E-Z stereochemistry
    has_dummy_isotopes = any(a.GetAtomicNum() == 0 and a.GetIsotope() > 0 for a in base.GetAtoms())
    if has_dummy_isotopes:
        return _compute_2d_skeletons_uncached(base)
    key = Chem.MolToSmiles(base, canonical=False, isomericSmiles=True)
    cached = _cached_2d_skeletons_from_molblock_key(key)
    if cached and cached[0][0].shape[0] == base.GetNumAtoms():
        return list(cached)
    return _compute_2d_skeletons_uncached(base)


def _build_o2_matrices(
    angles_deg: np.ndarray, reflections: Sequence[float] = (1.0, -1.0)
) -> np.ndarray:
    """Build ``[N_ang * N_ref, 2, 2]`` orthogonal matrices ``R(theta) @ diag(s, 1)``."""
    rad = np.deg2rad(angles_deg.astype(np.float32))
    c = np.cos(rad)
    s = np.sin(rad)
    mats = []
    for refl in reflections:
        rf = float(refl)
        # x' = c*(rf*x) - s*y ; y' = s*(rf*x) + c*y
        m = np.stack(
            [np.stack([c * rf, -s], axis=-1), np.stack([s * rf, c], axis=-1)],
            axis=-2,
        )
        mats.append(m)
    return np.concatenate(mats, axis=0)


@dataclass(frozen=True)
class _O2TensorTables:
    coarse_mats: torch.Tensor  # [144, 2, 2] (2 * 72 angles)
    coarse_scales: torch.Tensor  # [3]
    coarse_scaled_mats: torch.Tensor  # [432, 2, 2] (3 scales * 144 O(2) poses)
    fine_scaled_lookup: torch.Tensor  # [144, 21, 2, 2] (3 fine_dscale * 7 fine_dtheta)
    shift_grid: torch.Tensor  # [9, 2]


_O2_TABLES_CACHE: dict[torch.device, _O2TensorTables] = {}


def _get_o2_tables(device: torch.device) -> _O2TensorTables:
    """Build and cache static O(2) coarse & fine transform tables on ``device``."""
    tbl = _O2_TABLES_CACHE.get(device)
    if tbl is not None:
        return tbl

    coarse_angles = np.arange(0, 360, 5, dtype=np.float32)  # 72 angles (divides 90 -> exact C4)
    coarse_mats_np = _build_o2_matrices(coarse_angles, (1.0, -1.0))  # [144, 2, 2]
    coarse_scales_np = np.array([0.93, 1.00, 1.07], dtype=np.float32)
    coarse_scaled_np = (
        coarse_scales_np[:, None, None, None] * coarse_mats_np[None, :, :, :]
    ).reshape(-1, 2, 2)  # [432, 2, 2]

    fine_dtheta = np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0], dtype=np.float32)
    fine_dscale = np.array([0.97, 1.00, 1.03], dtype=np.float32)
    fine_lookup_list: list[np.ndarray] = []
    n_ang = len(coarse_angles)
    for idx_m in range(2 * n_ang):
        refl = 1.0 if idx_m < n_ang else -1.0
        ang0 = float(coarse_angles[idx_m % n_ang])
        f_mats = _build_o2_matrices((ang0 + fine_dtheta) % 360.0, (refl,))  # [7, 2, 2]
        # Order: (dsc in 0..2, dtheta in 0..6) -> [21, 2, 2], matching scalar loop order
        f_scaled = (fine_dscale[:, None, None, None] * f_mats[None, :, :, :]).reshape(21, 2, 2)
        fine_lookup_list.append(f_scaled)
    fine_lookup_np = np.stack(fine_lookup_list, axis=0)  # [144, 21, 2, 2]

    shifts = (-0.012, 0.0, 0.012)
    shift_np = np.array([(dx, dy) for dx in shifts for dy in shifts], dtype=np.float32)  # [9, 2]

    tbl = _O2TensorTables(
        coarse_mats=torch.from_numpy(coarse_mats_np).to(device=device),
        coarse_scales=torch.from_numpy(coarse_scales_np).to(device=device),
        coarse_scaled_mats=torch.from_numpy(coarse_scaled_np).to(device=device),
        fine_scaled_lookup=torch.from_numpy(fine_lookup_np).to(device=device),
        shift_grid=torch.from_numpy(shift_np).to(device=device),
    )
    _O2_TABLES_CACHE[device] = tbl
    return tbl


@dataclass
class _LayoutRegTask:
    mol_slot: int
    skel_0: np.ndarray  # [M, 2]
    chiral_0: np.ndarray  # [K, 2]
    center_uv: np.ndarray  # [2]
    base_scale: float
    primary_idx: int
    has_salience_bonus: bool


def _grid_sample_2d_fast(img: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Bilinear border ``grid_sample`` ``[R, 1, H, W] x [R, P, M, 2] -> [R, P, M]``.

    PyTorch ``grid_sample_2d_cpu`` parallelizes over the outer batch ``R`` (grain size 1). When
    ``R < 16`` and ``P`` is divisible by 9 (both coarse ``432 = 9*48`` and fine ``756 = 9*84``),
    zero-copy ``expand`` splits ``P`` across ``9*R`` virtual batch rows to saturate CPU threads.
    """
    r_cnt, p_cnt, m_cnt, _ = grid.shape
    if img.device.type == "cpu" and r_cnt < 16 and p_cnt % 9 == 0 and torch.get_num_threads() > 2:
        _, _, h, w = img.shape
        img_exp = img[:, None].expand(r_cnt, 9, 1, h, w).reshape(r_cnt * 9, 1, h, w)
        grid_exp = grid.reshape(r_cnt * 9, p_cnt // 9, m_cnt, 2)
        out = F.grid_sample(
            img_exp, grid_exp, mode="bilinear", padding_mode="border", align_corners=False
        )
        return out.reshape(r_cnt, p_cnt, m_cnt)
    return F.grid_sample(
        img, grid, mode="bilinear", padding_mode="border", align_corners=False
    )[:, 0]


def _batched_o2_register_chunk(
    tasks: list[_LayoutRegTask],
    primary_grids: torch.Tensor,
    salience_grids: torch.Tensor | None,
    tbl: _O2TensorTables,
) -> tuple[list[float], np.ndarray]:
    """Run coarse (432) + fine (756) O(2) tensor evaluation on a batched task slice."""
    dev = primary_grids.device
    r_cnt = len(tasks)
    m_max = max(t.skel_0.shape[0] for t in tasks)
    k_max = max(t.chiral_0.shape[0] for t in tasks)
    same_m = all(t.skel_0.shape[0] == m_max for t in tasks)
    same_k = all(t.chiral_0.shape[0] == k_max for t in tasks)

    if same_m:
        skel_np = np.stack([t.skel_0 for t in tasks], axis=0)
        skel_mask_t: torch.Tensor | None = None
    else:
        skel_np = np.zeros((r_cnt, m_max, 2), dtype=np.float32)
        skel_mask_np = np.zeros((r_cnt, m_max), dtype=np.float32)
        for idx_r, task in enumerate(tasks):
            m_len = task.skel_0.shape[0]
            skel_np[idx_r, :m_len] = task.skel_0
            skel_mask_np[idx_r, :m_len] = 1.0
        skel_mask_t = torch.from_numpy(skel_mask_np).to(device=dev)

    if same_k:
        chiral_np = np.stack([t.chiral_0 for t in tasks], axis=0)
        chiral_mask_t: torch.Tensor | None = None
    else:
        chiral_np = np.zeros((r_cnt, k_max, 2), dtype=np.float32)
        chiral_mask_np = np.zeros((r_cnt, k_max), dtype=np.float32)
        for idx_r, task in enumerate(tasks):
            k_len = task.chiral_0.shape[0]
            chiral_np[idx_r, :k_len] = task.chiral_0
            chiral_mask_np[idx_r, :k_len] = 1.0
        chiral_mask_t = torch.from_numpy(chiral_mask_np).to(device=dev)

    inv_m_t = torch.tensor(
        [[1.0 / float(max(t.skel_0.shape[0], 1))] for t in tasks], dtype=torch.float32, device=dev
    )
    inv_k_t = torch.tensor(
        [[1.0 / float(max(t.chiral_0.shape[0], 1))] for t in tasks], dtype=torch.float32, device=dev
    )
    centers_t = torch.from_numpy(np.stack([t.center_uv for t in tasks], axis=0)).to(device=dev)
    scales_t = torch.tensor([t.base_scale for t in tasks], dtype=torch.float32, device=dev)
    prim_idx_t = torch.tensor([t.primary_idx for t in tasks], dtype=torch.long, device=dev)
    sal_bonus_l = [0.30 if t.has_salience_bonus else 0.0 for t in tasks]
    any_sal_bonus = bool(salience_grids is not None and max(sal_bonus_l) > 0.0)
    sal_bonus_t = torch.tensor([[v] for v in sal_bonus_l], dtype=torch.float32, device=dev)

    skel_t = torch.from_numpy(skel_np).to(device=dev)
    chiral_t = torch.from_numpy(chiral_np).to(device=dev)

    prim_r = primary_grids.index_select(0, prim_idx_t)  # [R, 1, H_p, W_p]
    sal_r = salience_grids.index_select(0, prim_idx_t) if any_sal_bonus else None

    g_centers = 2.0 * centers_t - 1.0  # [R, 2]
    g_scales = 2.0 * scales_t  # [R]
    g_shifts = 2.0 * tbl.shift_grid  # [9, 2]

    # 1. Batched Coarse O(2) x Scale Sweep: [R, 432, M_max, 2]
    c_mats_g = g_scales[:, None, None, None] * tbl.coarse_scaled_mats[None]  # [R, 432, 2, 2]
    g_skel_c = g_centers[:, None, None, :] + torch.matmul(
        skel_t[:, None, :, :], c_mats_g.transpose(-1, -2)
    )
    samp_p = _grid_sample_2d_fast(prim_r, g_skel_c)
    oob_c_pt = (g_skel_c.abs_() - 1.0).clamp_min_(0.0).sum(dim=-1)
    oob_c = (
        oob_c_pt.sum(dim=-1)
        if skel_mask_t is None
        else (oob_c_pt * skel_mask_t[:, None, :]).sum(dim=-1)
    )
    mean_p = (
        samp_p.mean(dim=-1)
        if skel_mask_t is None
        else (samp_p * skel_mask_t[:, None, :]).sum(dim=-1) * inv_m_t
    )
    c_scores = mean_p - oob_c

    if any_sal_bonus and sal_r is not None:
        g_ch_c = g_centers[:, None, None, :] + torch.matmul(
            chiral_t[:, None, :, :], c_mats_g.transpose(-1, -2)
        )
        samp_s = _grid_sample_2d_fast(sal_r, g_ch_c)
        mean_s = (
            samp_s.mean(dim=-1)
            if chiral_mask_t is None
            else (samp_s * chiral_mask_t[:, None, :]).sum(dim=-1) * inv_k_t
        )
        c_scores = c_scores + sal_bonus_t * mean_s

    _, top4_flat = torch.topk(c_scores, k=4, dim=-1)
    top4_sc_idx = top4_flat // 144
    top4_m_idx = top4_flat % 144
    g_sc0 = g_scales[:, None] * tbl.coarse_scales[top4_sc_idx]  # [R, 4]

    # 2. Batched Fine C4-Symmetric Local Refinement: [R, 756, M_max, 2]
    f_mats_g84 = (
        g_sc0[:, :, None, None, None] * tbl.fine_scaled_lookup[top4_m_idx]
    ).reshape(r_cnt, 84, 2, 2)
    f_rot_g = torch.matmul(skel_t[:, None, :, :], f_mats_g84.transpose(-1, -2))  # [R, 84, M, 2]
    g_base_shifted = g_centers[:, None, None, None, :] + g_shifts[None, None, :, None, :]
    g_skel_f = (g_base_shifted + f_rot_g[:, :, None, :, :]).reshape(r_cnt, 756, m_max, 2)

    f_samp_p = _grid_sample_2d_fast(prim_r, g_skel_f)
    f_oob_pt = (g_skel_f.abs_() - 1.0).clamp_min_(0.0).sum(dim=-1)
    f_oob = (
        f_oob_pt.sum(dim=-1)
        if skel_mask_t is None
        else (f_oob_pt * skel_mask_t[:, None, :]).sum(dim=-1)
    )
    f_mean_p = (
        f_samp_p.mean(dim=-1)
        if skel_mask_t is None
        else (f_samp_p * skel_mask_t[:, None, :]).sum(dim=-1) * inv_m_t
    )
    f_scores = f_mean_p - f_oob

    f_rot_ch_g = torch.matmul(
        chiral_t[:, None, :, :], f_mats_g84.transpose(-1, -2)
    )  # [R, 84, K, 2]
    g_ch_f = (g_base_shifted + f_rot_ch_g[:, :, None, :, :]).reshape(r_cnt, 756, k_max, 2)
    if any_sal_bonus and sal_r is not None:
        f_samp_s = _grid_sample_2d_fast(sal_r, g_ch_f)
        f_mean_s = (
            f_samp_s.mean(dim=-1)
            if chiral_mask_t is None
            else (f_samp_s * chiral_mask_t[:, None, :]).sum(dim=-1) * inv_k_t
        )
        f_scores = f_scores + sal_bonus_t * f_mean_s

    best_vals, best_pose_idx = f_scores.max(dim=-1)
    row_arange = torch.arange(r_cnt, device=dev)
    best_g = g_ch_f[row_arange, best_pose_idx]  # [R, K_max, 2]
    best_uv = (0.5 * (best_g + 1.0)).clamp_(0.0, 1.0).cpu().numpy()
    return best_vals.cpu().tolist(), best_uv


def _batched_o2_register_tasks(
    tasks: list[_LayoutRegTask],
    primary_grids: torch.Tensor,  # [N_unique, 1, H_p, W_p]
    salience_grids: torch.Tensor | None,  # [N_unique, 1, H_s, W_s] or None
    *,
    n_slots: int,
) -> list[np.ndarray | None]:
    """Evaluate all ``O(2)`` coarse (432) & fine (756) poses across ``tasks`` in batched tensors."""
    if not tasks:
        return [None] * n_slots

    dev = primary_grids.device
    tbl = _get_o2_tables(dev)

    # Sort by skeleton length and process in 32-task slices so all CPU threads / GPU SMs stay full
    # without excessive padding across disparate molecule sizes.
    if len(tasks) > 32:
        ordered_indices = sorted(range(len(tasks)), key=lambda i: tasks[i].skel_0.shape[0])
        chunk_size = 32
    else:
        ordered_indices = list(range(len(tasks)))
        chunk_size = max(len(tasks), 1)

    best_val_by_task = [0.0] * len(tasks)
    best_uv_by_task: list[np.ndarray | None] = [None] * len(tasks)

    for start in range(0, len(ordered_indices), chunk_size):
        sub_idx = ordered_indices[start : start + chunk_size]
        sub_tasks = [tasks[i] for i in sub_idx]
        sub_vals, sub_uvs = _batched_o2_register_chunk(
            sub_tasks, primary_grids, salience_grids, tbl
        )
        for local_i, orig_i in enumerate(sub_idx):
            best_val_by_task[orig_i] = float(sub_vals[local_i])
            k_len = tasks[orig_i].chiral_0.shape[0]
            best_uv_by_task[orig_i] = sub_uvs[local_i, :k_len].astype(np.float32, copy=True)

    slot_best_score = [-1e9] * n_slots
    slot_best_uv: list[np.ndarray | None] = [None] * n_slots
    for idx_r, task in enumerate(tasks):
        val = best_val_by_task[idx_r]
        s_idx = task.mol_slot
        if val > slot_best_score[s_idx] + 1e-7:
            slot_best_score[s_idx] = val
            slot_best_uv[s_idx] = best_uv_by_task[idx_r]
    return slot_best_uv


def _register_mol_2d_scalar(
    mol: Chem.Mol,
    chiral_indices: Sequence[int],
    *,
    image: torch.Tensor | np.ndarray | None = None,
    stereo_probs: np.ndarray | None = None,
) -> np.ndarray | None:
    """Reference sequential NumPy loop O(2) registration (kept for differential parity testing)."""
    k_centers = len(chiral_indices)
    if k_centers == 0:
        return np.zeros((0, 2), dtype=np.float32)

    salience: np.ndarray | None = None
    if stereo_probs is not None and stereo_probs.shape[0] >= 2:
        salience = np.maximum(stereo_probs[0], stereo_probs[1]).astype(np.float32)
        if stereo_probs.shape[0] >= 3:
            salience = np.maximum(salience, 0.65 * stereo_probs[2].astype(np.float32))

    ink_smooth: np.ndarray | None = None
    ink_moments: tuple[np.ndarray, float] | None = None
    if image is not None:
        raw = torch.as_tensor(image, dtype=torch.float32).detach().cpu()
        raw2d = raw[0].numpy() if raw.ndim == 3 else raw.numpy()
        ink_moments = _moments_2d(raw2d, floor=0.08)
        if ink_moments is not None:
            ink_smooth = _smooth_ink_grid(raw2d, target_res=96)

    if ink_moments is None:
        if salience is None:
            return None
        sal_moments = _moments_2d(salience, floor=0.15)
        if sal_moments is None:
            return None
        if k_centers == 1:
            return sal_moments[0][None, :]

    layouts = _candidate_2d_skeletons(mol, use_cache=False)
    if not layouts:
        return None

    coarse_angles = np.arange(0, 360, 5, dtype=np.float32)
    coarse_mats = _build_o2_matrices(coarse_angles, (1.0, -1.0))  # [144, 2, 2]
    coarse_scales = (0.93, 1.00, 1.07)

    best_score = -1e9
    best_chiral_uv: np.ndarray | None = None

    for atom_xy, skel_xy in layouts:
        if ink_smooth is not None and ink_moments is not None:
            center_uv, target_rms = ink_moments
            mu = skel_xy.mean(axis=0, keepdims=True)
            skel_0 = skel_xy - mu
            atom_0 = atom_xy - mu
            src_rms = _radial_rms(skel_0)
        else:
            assert salience is not None
            sal_mom = _moments_2d(salience, floor=0.15)
            if sal_mom is None:
                continue
            center_uv, target_rms = sal_mom
            chiral_pts = atom_xy[np.asarray(chiral_indices, dtype=np.int64)]
            mu = chiral_pts.mean(axis=0, keepdims=True)
            skel_0 = chiral_pts - mu
            atom_0 = atom_xy - mu
            src_rms = _radial_rms(skel_0)
            if src_rms < 1e-5:
                return np.repeat(center_uv[None, :], k_centers, axis=0)

        base_scale = target_rms / max(src_rms, 1e-5)
        chiral_0 = atom_0[np.asarray(chiral_indices, dtype=np.int64)]  # [K, 2]

        rot_skel = np.einsum("pts,ms->pmt", coarse_mats, skel_0)  # [144, M, 2]
        rot_chiral = np.einsum("pts,ks->pkt", coarse_mats, chiral_0)  # [144, K, 2]

        top_hyps: list[tuple[float, int, float]] = []
        for sc_mult in coarse_scales:
            sc = base_scale * sc_mult
            uv_skel = center_uv[None, None, :] + sc * rot_skel
            oob = (np.maximum(-uv_skel, 0.0) + np.maximum(uv_skel - 1.0, 0.0)).sum(axis=(-2, -1))
            if ink_smooth is not None:
                score_vec = _bilinear_sample_2d(ink_smooth, uv_skel).mean(axis=-1) - 2.0 * oob
            else:
                assert salience is not None
                score_vec = _bilinear_sample_2d(salience, uv_skel).mean(axis=-1) - 2.0 * oob
            if salience is not None and ink_smooth is not None:
                uv_ch = center_uv[None, None, :] + sc * rot_chiral
                score_vec = score_vec + 0.30 * _bilinear_sample_2d(salience, uv_ch).mean(axis=-1)
            for idx_m in np.argsort(score_vec)[-4:]:
                top_hyps.append((float(score_vec[idx_m]), int(idx_m), float(sc)))

        top_hyps.sort(key=lambda x: x[0], reverse=True)
        fine_dtheta = np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0], dtype=np.float32)
        fine_dscale = (0.97, 1.00, 1.03)
        shifts = (-0.012, 0.0, 0.012)
        shift_grid = np.array([(dx, dy) for dx in shifts for dy in shifts], dtype=np.float32)

        for _, idx_m, sc0 in top_hyps[:4]:
            refl = 1.0 if idx_m < len(coarse_angles) else -1.0
            ang0 = float(coarse_angles[idx_m % len(coarse_angles)])
            f_mats = _build_o2_matrices((ang0 + fine_dtheta) % 360.0, (refl,))  # [7, 2, 2]
            f_skel = np.einsum("pts,ms->pmt", f_mats, skel_0)  # [7, M, 2]
            f_chiral = np.einsum("pts,ks->pkt", f_mats, chiral_0)  # [7, K, 2]
            for dsc in fine_dscale:
                sc = sc0 * dsc
                uv_s = (center_uv[None, None, None, :] + shift_grid[None, :, None, :]) + (
                    sc * f_skel[:, None, :, :]
                )
                oob = (np.maximum(-uv_s, 0.0) + np.maximum(uv_s - 1.0, 0.0)).sum(axis=(-2, -1))
                if ink_smooth is not None:
                    f_scores = _bilinear_sample_2d(ink_smooth, uv_s).mean(axis=-1) - 2.0 * oob
                else:
                    assert salience is not None
                    f_scores = _bilinear_sample_2d(salience, uv_s).mean(axis=-1) - 2.0 * oob
                uv_c = (center_uv[None, None, None, :] + shift_grid[None, :, None, :]) + (
                    sc * f_chiral[:, None, :, :]
                )
                if salience is not None and ink_smooth is not None:
                    f_scores = f_scores + 0.30 * _bilinear_sample_2d(salience, uv_c).mean(axis=-1)
                flat_best = int(np.argmax(f_scores))
                val = float(f_scores.reshape(-1)[flat_best])
                if val > best_score + 1e-7:
                    best_score = val
                    ai, si = divmod(flat_best, len(shift_grid))
                    best_chiral_uv = np.clip(uv_c[ai, si], 0.0, 1.0).astype(np.float32)

    return best_chiral_uv


def register_mol_2d_to_image(
    mol: Chem.Mol,
    chiral_indices: Sequence[int],
    *,
    image: torch.Tensor | np.ndarray | None = None,
    stereo_probs: np.ndarray | torch.Tensor | None = None,
    vectorized: bool = True,
) -> np.ndarray | None:
    """Register ``mol``'s 2D skeleton onto ``image`` + ``stereo_probs`` over ``O(2)``.

    Returns projected normalized canvas coordinates ``[K, 2]`` in ``[0, 1]^2`` for
    ``chiral_indices``. Coarse and fine grids divide 90 degrees evenly so ``rot90`` image +
    heatmap rotations induce an exact bijection of hypotheses (preserving C4 equivariance).
    """
    if not vectorized:
        probs_np = (
            stereo_probs.detach().float().cpu().numpy()
            if isinstance(stereo_probs, torch.Tensor)
            else stereo_probs
        )
        return _register_mol_2d_scalar(
            mol, chiral_indices, image=image, stereo_probs=probs_np
        )

    k_centers = len(chiral_indices)
    if k_centers == 0:
        return np.zeros((0, 2), dtype=np.float32)

    dev = image.device if isinstance(image, torch.Tensor) else (
        stereo_probs.device if isinstance(stereo_probs, torch.Tensor) else torch.device("cpu")
    )

    sal_t: torch.Tensor | None = None
    if stereo_probs is not None:
        sp = torch.as_tensor(stereo_probs, dtype=torch.float32, device=dev).detach()
        if sp.shape[0] >= 2:
            sal_2d = torch.maximum(sp[0], sp[1])
            if sp.shape[0] >= 3:
                sal_2d = torch.maximum(sal_2d, 0.65 * sp[2])
            sal_t = sal_2d[None, None]  # [1, 1, H_s, W_s]

    ink_smooth_t: torch.Tensor | None = None
    ink_moments: tuple[np.ndarray, float] | None = None
    if image is not None:
        img_t = torch.as_tensor(image, dtype=torch.float32, device=dev).detach()
        if img_t.ndim == 2:
            img_t = img_t[None]
        centers, rms, valid = _moments_2d_batch(img_t, floor=0.08)
        if bool(valid[0]):
            ink_moments = (centers[0].numpy(), float(rms[0]))
            ink_smooth_t = _smooth_ink_grid_batch(img_t, target_res=96)  # [1, 1, 96, 96]

    sal_moments: tuple[np.ndarray, float] | None = None
    if ink_moments is None:
        if sal_t is None:
            return None
        s_centers, s_rms, s_valid = _moments_2d_batch(sal_t[:, 0], floor=0.15)
        if not bool(s_valid[0]):
            return None
        sal_moments = (s_centers[0].numpy(), float(s_rms[0]))
        if k_centers == 1:
            return sal_moments[0][None, :]

    layouts = _candidate_2d_skeletons(mol, use_cache=True)
    if not layouts:
        return None

    chiral_arr = np.asarray(chiral_indices, dtype=np.int64)
    tasks: list[_LayoutRegTask] = []
    for atom_xy, skel_xy in layouts:
        if ink_smooth_t is not None and ink_moments is not None:
            center_uv, target_rms = ink_moments
            mu = skel_xy.mean(axis=0, keepdims=True)
            skel_0 = skel_xy - mu
            atom_0 = atom_xy - mu
            src_rms = _radial_rms(skel_0)
            has_sal_bonus = sal_t is not None
        else:
            assert sal_moments is not None
            center_uv, target_rms = sal_moments
            chiral_pts = atom_xy[chiral_arr]
            mu = chiral_pts.mean(axis=0, keepdims=True)
            skel_0 = chiral_pts - mu
            atom_0 = atom_xy - mu
            src_rms = _radial_rms(skel_0)
            if src_rms < 1e-5:
                return np.repeat(center_uv[None, :], k_centers, axis=0)
            has_sal_bonus = False

        tasks.append(
            _LayoutRegTask(
                mol_slot=0,
                skel_0=skel_0,
                chiral_0=atom_0[chiral_arr],
                center_uv=center_uv,
                base_scale=target_rms / max(src_rms, 1e-5),
                primary_idx=0,
                has_salience_bonus=has_sal_bonus,
            )
        )

    prim_grid = ink_smooth_t if ink_smooth_t is not None else sal_t
    assert prim_grid is not None
    return _batched_o2_register_tasks(tasks, prim_grid, sal_t, n_slots=1)[0]


def _extract_peaks_from_pooled(
    r_prob: np.ndarray,
    s_prob: np.ndarray,
    r_pooled: np.ndarray,
    s_pooled: np.ndarray,
    *,
    min_peak: float = 0.25,
    bg_floor: float = 0.12,
) -> list[tuple[np.ndarray, float, int]]:
    h, w = r_prob.shape
    peaks: list[tuple[np.ndarray, float, int]] = []
    for chan_prob, pooled, other_prob, sign in (
        (r_prob, r_pooled, s_prob, 1),
        (s_prob, s_pooled, r_prob, -1),
    ):
        ys, xs = np.where((chan_prob >= min_peak) & (chan_prob >= pooled - 1e-7))
        for r, c in zip(ys.tolist(), xs.tolist(), strict=True):
            if other_prob[r, c] > chan_prob[r, c] + 0.10 and chan_prob[r, c] < 0.45:
                continue
            r0, r1 = max(0, r - 1), min(h, r + 2)
            c0, c1 = max(0, c - 1), min(w, c + 2)
            patch = np.maximum(chan_prob[r0:r1, c0:c1] - bg_floor, 0.0)
            w_sum = float(patch.sum())
            if w_sum > 1e-6:
                rr, cc = np.meshgrid(
                    np.arange(r0, r1, dtype=np.float32),
                    np.arange(c0, c1, dtype=np.float32),
                    indexing="ij",
                )
                sub_x = float((patch * (cc + 0.5)).sum() / w_sum) / float(w)
                sub_y = float((patch * (rr + 0.5)).sum() / w_sum) / float(h)
            else:
                sub_x = (c + 0.5) / float(w)
                sub_y = (r + 0.5) / float(h)
            margin = float(chan_prob[r, c] - 0.5 * other_prob[r, c])
            peaks.append((np.array([sub_x, sub_y], dtype=np.float32), max(margin, 0.05), sign))
    return peaks


def extract_chiral_peaks(
    r_prob: np.ndarray,
    s_prob: np.ndarray,
    *,
    min_peak: float = 0.25,
    bg_floor: float = 0.12,
) -> list[tuple[np.ndarray, float, int]]:
    """Extract sub-cell ``(uv, strength, sign in {+1: R, -1: S})`` peaks from ``(R, S)`` maps."""
    rs = torch.from_numpy(np.stack([r_prob, s_prob], axis=0))[None]  # [1, 2, H, W]
    pooled = F.max_pool2d(rs, kernel_size=3, stride=1, padding=1)[0].numpy()
    return _extract_peaks_from_pooled(
        r_prob, s_prob, pooled[0], pooled[1], min_peak=min_peak, bg_floor=bg_floor
    )


def _match_uv_to_peaks_log_odds(
    chiral_indices: Sequence[int],
    chiral_uv: np.ndarray,
    logits_np: np.ndarray,
    probs_np: np.ndarray,
    peaks: list[tuple[np.ndarray, float, int]],
    *,
    min_peak: float = 0.25,
    max_match_dist: float = 0.24,
) -> dict[int, float]:
    k = len(chiral_indices)
    r_prob, s_prob = probs_np[0], probs_np[1]
    r_loc_p = _bilinear_sample_2d(r_prob, chiral_uv)
    s_loc_p = _bilinear_sample_2d(s_prob, chiral_uv)
    r_loc_l = _bilinear_sample_2d(logits_np[0], chiral_uv)
    s_loc_l = _bilinear_sample_2d(logits_np[1], chiral_uv)

    matched_delta: dict[int, float] = {}
    if peaks:
        peak_uv = np.stack([p[0] for p in peaks], axis=0)  # [M, 2]
        diff = chiral_uv[:, None, :] - peak_uv[None, :, :]  # [K, M, 2]
        dist = np.sqrt((diff**2).sum(axis=-1))  # [K, M]
        m = len(peaks)
        gate_cost = float(max_match_dist**2)
        cost = np.full((k, m + k), gate_cost, dtype=np.float64)
        cost[:, :m] = np.minimum(dist**2, gate_cost + 1.0)
        for center_pos, col_idx in hungarian_assign(cost):
            if col_idx < m and dist[center_pos, col_idx] <= max_match_dist:
                _, strength, sign = peaks[col_idx]
                matched_delta[center_pos] = float(sign) * float(strength)

    out: dict[int, float] = {}
    for pos, atom_idx in enumerate(chiral_indices):
        loc_max = float(max(r_loc_p[pos], s_loc_p[pos]))
        loc_delta = float((r_loc_p[pos] - s_loc_p[pos]) + 0.20 * (r_loc_l[pos] - s_loc_l[pos]))
        if pos in matched_delta:
            val = matched_delta[pos] + (0.30 * loc_delta if loc_max >= min_peak * 0.6 else 0.0)
            out[int(atom_idx)] = val
        elif loc_max >= min_peak * 0.75:
            out[int(atom_idx)] = loc_delta
    return out


def compute_bipartite_atom_log_odds(
    mol: Chem.Mol,
    chiral_indices: Sequence[int],
    head_logits_i: torch.Tensor,
    *,
    image_i: torch.Tensor | None = None,
    min_peak: float = 0.25,
    bg_floor: float = 0.12,
    max_match_dist: float = 0.24,
    vectorized: bool = True,
) -> dict[int, float]:
    """Compute per-atom ``(R) - (S)`` log-odds via 2D registration + Hungarian matching."""
    k = len(chiral_indices)
    if k == 0:
        return {}
    logits_f = head_logits_i.detach().float()
    probs_t = torch.sigmoid(logits_f)
    probs_np = probs_t.cpu().numpy()
    r_prob, s_prob = probs_np[0], probs_np[1]
    if float(max(r_prob.max(), s_prob.max())) < min_peak:
        return {}

    chiral_uv = register_mol_2d_to_image(
        mol,
        chiral_indices,
        image=image_i,
        stereo_probs=probs_t if vectorized else probs_np,
        vectorized=vectorized,
    )
    if chiral_uv is None:
        return {}

    logits_np = logits_f.cpu().numpy()
    peaks = extract_chiral_peaks(r_prob, s_prob, min_peak=min_peak, bg_floor=bg_floor)
    return _match_uv_to_peaks_log_odds(
        chiral_indices,
        chiral_uv,
        logits_np,
        probs_np,
        peaks,
        min_peak=min_peak,
        max_match_dist=max_match_dist,
    )


def _align_net_count(
    smiles_list: Sequence[str],
    head_logits: torch.Tensor | None,
    *,
    min_peak: float = 0.25,
    bg_floor: float = 0.12,
    min_margin: float = 0.05,
) -> list[str]:
    """Original v3 net scalar ``n_R - n_S`` enantiomer flip."""
    out = list(smiles_list)
    if head_logits is None or len(out) == 0:
        return out
    probs = torch.sigmoid(head_logits.detach().float()).cpu()
    if probs.ndim != 4 or probs.shape[0] != len(out) or probs.shape[1] < 2:
        raise ValueError(
            f"Expected head_logits [B={len(out)}, >=2, H, W], got {tuple(probs.shape)}"
        )

    for i, smi in enumerate(out):
        if not smi or "@" not in smi:
            continue
        r_map = probs[i, 0]
        s_map = probs[i, 1]
        r_peak = float(r_map.max())
        s_peak = float(s_map.max())
        if max(r_peak, s_peak) < min_peak:
            continue
        r_mass = float((r_map - bg_floor).clamp_min(0.0).sum())
        s_mass = float((s_map - bg_floor).clamp_min(0.0).sum())
        vis_delta = (r_peak - s_peak) + 0.5 * (r_mass - s_mass)
        if abs(vis_delta) < min_margin:
            continue

        std = standardize(smi)
        if not std.valid or std.mol is None or std.smiles is None:
            continue
        n_r, n_s = cip_counts(std.mol)
        net_cip = n_r - n_s
        if net_cip == 0:
            continue
        if vis_delta * net_cip < 0.0:
            flipped = mirror_smiles(std.smiles)
            if flipped:
                out[i] = flipped
    return out


def align_smiles_with_stereo_head(
    smiles_list: Sequence[str],
    head_logits: torch.Tensor | None = None,
    *,
    images: torch.Tensor | None = None,
    align_mode: str = "net_count",
    token_cip_logits: torch.Tensor | None = None,
    token_ids: Sequence[Sequence[int]] | torch.Tensor | None = None,
    tokenizer: SmilesTokenizer | None = None,
    token_fusion_weight: float = 0.65,
    min_peak: float = 0.25,
    bg_floor: float = 0.12,
    min_margin: float = 0.05,
    promote_unspecified_cip_prob: float | None = None,
    vectorized: bool = True,
) -> list[str]:
    """Align stereochemistry via ``net_count``, ``bipartite``, or ``token_cip_fusion``."""
    if align_mode not in ALIGN_MODES:
        raise ValueError(f"align_mode must be one of {ALIGN_MODES}, got {align_mode!r}")
    if align_mode == "net_count":
        return _align_net_count(
            smiles_list,
            head_logits,
            min_peak=min_peak,
            bg_floor=bg_floor,
            min_margin=min_margin,
        )

    out = list(smiles_list)
    if len(out) == 0:
        return out
    if head_logits is not None:
        if head_logits.ndim != 4 or head_logits.shape[0] != len(out) or head_logits.shape[1] < 2:
            raise ValueError(
                f"Expected head_logits [B={len(out)}, >=2, H, W], got {tuple(head_logits.shape)}"
            )
    if images is not None and images.shape[0] != len(out):
        raise ValueError(f"Expected images batch {len(out)}, got {images.shape[0]}")
    if token_cip_logits is not None and token_cip_logits.shape[0] != len(out):
        raise ValueError(
            f"Expected token_cip_logits batch {len(out)}, got {token_cip_logits.shape[0]}"
        )
    if head_logits is None and token_cip_logits is None:
        return out

    tok_probs_all = (
        F.softmax(token_cip_logits.detach().float(), dim=-1).cpu().numpy()
        if token_cip_logits is not None
        else None
    )
    allow_unspec = promote_unspecified_cip_prob is not None

    # First pass: parse candidate chiral molecules and gather TokenAtomCIPHead deltas
    parsed_items: list[
        tuple[int, Chem.Mol, list[int], dict[int, str], dict[int, float], list[int]]
    ] = []
    for i, smi in enumerate(out):
        if not smi or ("@" not in smi and not allow_unspec):
            continue
        mol_tok, toks = parse_smiles_with_token_positions(smi)
        if mol_tok is None:
            continue
        chiral_idxs, init_cips = chiral_tetrahedral_atoms_with_cips(
            mol_tok, include_unspecified=allow_unspec
        )
        if not chiral_idxs:
            continue

        tok_atom_delta: dict[int, float] = {}
        if align_mode == "token_cip_fusion" and tok_probs_all is not None:
            row_probs = tok_probs_all[i]
            n_valid_steps = row_probs.shape[0]
            if token_ids is not None and tokenizer is not None:
                raw_row = (
                    token_ids[i].tolist()
                    if isinstance(token_ids, torch.Tensor)
                    else list(token_ids[i])
                )
                clean_ids: list[int] = []
                for tid in raw_row:
                    tid = int(tid)
                    if tid == tokenizer.eos_id:
                        break
                    if tid in (tokenizer.pad_id, tokenizer.bos_id):
                        continue
                    clean_ids.append(tid)
                if len(clean_ids) == len(toks):
                    n_valid_steps = min(n_valid_steps, len(clean_ids))
            for idx in chiral_idxs:
                atom = mol_tok.GetAtomWithIdx(idx)
                if not atom.HasProp("_tok_pos"):
                    continue
                tpos = int(atom.GetIntProp("_tok_pos"))
                if 0 <= tpos < n_valid_steps:
                    p_r = float(row_probs[tpos, 1])
                    p_s = float(row_probs[tpos, 2])
                    p_chiral = p_r + p_s
                    if atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
                        if (
                            promote_unspecified_cip_prob is None
                            or p_chiral < promote_unspecified_cip_prob
                        ):
                            continue
                    if p_chiral >= 0.15 and abs(p_r - p_s) >= min_margin:
                        log_odds = math.log(max(p_r, 1e-4) / max(p_s, 1e-4))
                        tok_atom_delta[idx] = (p_r - p_s) + 0.25 * max(min(log_odds, 4.0), -4.0)

        defined_or_promoted = (
            [
                idx
                for idx in chiral_idxs
                if mol_tok.GetAtomWithIdx(idx).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
                or idx in tok_atom_delta
            ]
            if head_logits is not None
            else []
        )
        parsed_items.append(
            (i, mol_tok, chiral_idxs, init_cips, tok_atom_delta, defined_or_promoted)
        )

    if not parsed_items:
        return out

    # Second pass: compute 2D bipartite log-odds (batched tensor O(2) when vectorized=True)
    bip_deltas_by_slot: list[dict[int, float]] = [{} for _ in parsed_items]
    if head_logits is not None:
        if not vectorized:
            for slot, (i, mol_tok, _ch_idxs, _icips, _tok_d, def_prom) in enumerate(parsed_items):
                if def_prom:
                    bip_deltas_by_slot[slot] = compute_bipartite_atom_log_odds(
                        mol_tok,
                        def_prom,
                        head_logits[i],
                        image_i=images[i] if images is not None else None,
                        min_peak=min_peak,
                        bg_floor=bg_floor,
                        vectorized=False,
                    )
        else:
            dev = head_logits.device
            bip_slots = [
                slot for slot, item in enumerate(parsed_items) if len(item[5]) > 0
            ]
            if bip_slots:
                batch_indices = [parsed_items[s][0] for s in bip_slots]
                idx_t = torch.tensor(batch_indices, dtype=torch.long, device=dev)
                sub_logits = head_logits.detach().index_select(0, idx_t).float()
                sub_probs = torch.sigmoid(sub_logits)
                rs_max = sub_probs[:, :2].amax(dim=(-3, -2, -1)).cpu().tolist()

                live_sub = [k_sub for k_sub, mx in enumerate(rs_max) if float(mx) >= min_peak]
                if live_sub:
                    live_slots = [bip_slots[k_sub] for k_sub in live_sub]
                    live_idx_t = torch.tensor(
                        [parsed_items[s][0] for s in live_slots], dtype=torch.long, device=dev
                    )
                    live_logits = head_logits.detach().index_select(0, live_idx_t).float()
                    live_probs = torch.sigmoid(live_logits)
                    live_pooled = (
                        F.max_pool2d(live_probs[:, :2], kernel_size=3, stride=1, padding=1)
                        .cpu()
                        .numpy()
                    )
                    live_logits_np = live_logits.cpu().numpy()
                    live_probs_np = live_probs.cpu().numpy()

                    sal_2d = torch.maximum(live_probs[:, 0], live_probs[:, 1])
                    if live_probs.shape[1] >= 3:
                        sal_2d = torch.maximum(sal_2d, 0.65 * live_probs[:, 2])
                    sal_grids = sal_2d[:, None]  # [N_live, 1, H_s, W_s]
                    sal_centers, sal_rms, sal_valid = _moments_2d_batch(sal_2d, floor=0.15)
                    sal_centers_np = sal_centers.numpy()
                    sal_rms_l = sal_rms.tolist()
                    sal_valid_l = sal_valid.tolist()

                    ink_grids: torch.Tensor | None = None
                    ink_centers_np: np.ndarray | None = None
                    ink_rms_l: list[float] = []
                    ink_valid_l: list[bool] = []
                    if images is not None:
                        live_imgs = (
                            images.detach()
                            .to(device=dev, dtype=torch.float32)
                            .index_select(0, live_idx_t)
                        )
                        i_centers, i_rms, i_valid = _moments_2d_batch(live_imgs, floor=0.08)
                        ink_centers_np = i_centers.numpy()
                        ink_rms_l = i_rms.tolist()
                        ink_valid_l = i_valid.tolist()
                        if any(ink_valid_l):
                            ink_grids = _smooth_ink_grid_batch(live_imgs, target_res=96)

                    n_live = len(live_slots)
                    if ink_grids is not None and all(ink_valid_l):
                        prim_grids = ink_grids
                    elif ink_grids is None:
                        prim_grids = sal_grids
                    else:
                        sal_up = F.interpolate(
                            sal_grids, size=(96, 96), mode="bilinear", align_corners=False
                        )
                        v_mask = torch.tensor(
                            ink_valid_l, dtype=torch.bool, device=dev
                        )[:, None, None, None]
                        prim_grids = torch.where(v_mask, ink_grids, sal_up)

                    tasks: list[_LayoutRegTask] = []
                    direct_uv: dict[int, np.ndarray] = {}
                    for l_pos, slot in enumerate(live_slots):
                        _, mol_tok, _ch_idxs, _icips, _tok_d, def_prom = parsed_items[slot]
                        k_c = len(def_prom)
                        has_ink = bool(ink_grids is not None and ink_valid_l[l_pos])
                        if not has_ink:
                            if not sal_valid_l[l_pos]:
                                continue
                            if k_c == 1:
                                direct_uv[l_pos] = sal_centers_np[l_pos][None, :]
                                continue

                        layouts = _candidate_2d_skeletons(mol_tok, use_cache=True)
                        if not layouts:
                            continue
                        ch_arr = np.asarray(def_prom, dtype=np.int64)
                        for atom_xy, skel_xy in layouts:
                            if has_ink and ink_centers_np is not None:
                                c_uv = ink_centers_np[l_pos]
                                t_rms = float(ink_rms_l[l_pos])
                                mu = skel_xy.mean(axis=0, keepdims=True)
                                skel_0 = skel_xy - mu
                                atom_0 = atom_xy - mu
                                src_rms = _radial_rms(skel_0)
                                has_sal_b = True
                            else:
                                c_uv = sal_centers_np[l_pos]
                                t_rms = float(sal_rms_l[l_pos])
                                ch_pts = atom_xy[ch_arr]
                                mu = ch_pts.mean(axis=0, keepdims=True)
                                skel_0 = ch_pts - mu
                                atom_0 = atom_xy - mu
                                src_rms = _radial_rms(skel_0)
                                if src_rms < 1e-5:
                                    direct_uv[l_pos] = np.repeat(c_uv[None, :], k_c, axis=0)
                                    break
                                has_sal_b = False

                            tasks.append(
                                _LayoutRegTask(
                                    mol_slot=l_pos,
                                    skel_0=skel_0,
                                    chiral_0=atom_0[ch_arr],
                                    center_uv=c_uv,
                                    base_scale=t_rms / max(src_rms, 1e-5),
                                    primary_idx=l_pos,
                                    has_salience_bonus=has_sal_b,
                                )
                            )

                    reg_uvs = _batched_o2_register_tasks(
                        tasks, prim_grids, sal_grids, n_slots=n_live
                    )
                    for l_pos, uv_override in direct_uv.items():
                        reg_uvs[l_pos] = uv_override

                    for l_pos, slot in enumerate(live_slots):
                        chiral_uv = reg_uvs[l_pos]
                        if chiral_uv is None:
                            continue
                        def_prom = parsed_items[slot][5]
                        p_np = live_probs_np[l_pos]
                        peaks = _extract_peaks_from_pooled(
                            p_np[0],
                            p_np[1],
                            live_pooled[l_pos, 0],
                            live_pooled[l_pos, 1],
                            min_peak=min_peak,
                            bg_floor=bg_floor,
                        )
                        bip_deltas_by_slot[slot] = _match_uv_to_peaks_log_odds(
                            def_prom,
                            chiral_uv,
                            live_logits_np[l_pos],
                            p_np,
                            peaks,
                            min_peak=min_peak,
                        )

    # Third pass: fuse evidence per stereocenter and stamp target RDKit CIP tags
    w_tok = float(token_fusion_weight) if align_mode == "token_cip_fusion" else 0.0
    for slot, (i, mol_tok, chiral_idxs, init_cips, tok_atom_delta, _def_prom) in enumerate(
        parsed_items
    ):
        bip_atom_delta = bip_deltas_by_slot[slot]
        desired_cip: dict[int, str] = {}
        for idx in chiral_idxs:
            has_t = idx in tok_atom_delta
            has_b = idx in bip_atom_delta
            if align_mode == "bipartite":
                if not has_b:
                    continue
                delta = bip_atom_delta[idx]
            else:
                if has_t and has_b:
                    delta = w_tok * tok_atom_delta[idx] + (1.0 - w_tok) * bip_atom_delta[idx]
                elif has_t:
                    delta = tok_atom_delta[idx]
                elif has_b:
                    delta = bip_atom_delta[idx]
                else:
                    continue
            if abs(delta) >= min_margin:
                desired_cip[idx] = "R" if delta > 0.0 else "S"

        if not desired_cip:
            continue
        aligned_mol, was_modified = _set_target_atom_cip_labels_with_flag(
            mol_tok, desired_cip, initial_cips=init_cips
        )
        if not was_modified and not vectorized:
            std_out = standardize(labelled_smiles(aligned_mol))
            if std_out.valid and std_out.smiles:
                out[i] = std_out.smiles
        elif was_modified:
            std_out = standardize(labelled_smiles(aligned_mol))
            if std_out.valid and std_out.smiles:
                out[i] = std_out.smiles
        else:
            # When CIP labels already agree and no chiral tag changed, avoid redundant re-parsing
            # if input SMILES is already canonical; otherwise canonicalize identically.
            cand_lbl = labelled_smiles(aligned_mol)
            if cand_lbl != out[i]:
                std_out = standardize(cand_lbl)
                if std_out.valid and std_out.smiles:
                    out[i] = std_out.smiles
    return out


__all__ = [
    "ALIGN_MODES",
    "align_smiles_with_stereo_head",
    "atom_cip_map",
    "chiral_tetrahedral_atoms",
    "cip_counts",
    "clear_stereo_align_caches",
    "compute_bipartite_atom_log_odds",
    "extract_chiral_peaks",
    "hungarian_assign",
    "is_atom_token",
    "parse_smiles_with_token_positions",
    "register_mol_2d_to_image",
    "set_target_atom_cip_labels",
    "token_cip_labels",
]
