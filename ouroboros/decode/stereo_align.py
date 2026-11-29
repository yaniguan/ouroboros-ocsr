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
      (rotations + reflections + isotropic scale/translation), matches the ``K`` projected
      tetrahedral stereocenters to sub-cell ``(R)/(S)`` heatmap peaks via Hungarian bipartite
      assignment + local bilinear readout, and sets RDKit ``CHI_TETRAHEDRAL_CW`` / ``CCW`` tags so
      every individual stereocenter achieves its target ``(R)/(S)`` CIP configuration.
  * ``"token_cip_fusion"`` (v4 Part B — TokenAtomCIPHead + 2D bipartite fusion):
      Maps ``TokenAtomCIPHead`` per-token ``(none, R, S)`` log-odds directly to the corresponding
      RDKit atom via exact SMILES token-order tracking, fused with ``"bipartite"`` 2D spatial
      log-odds when ``head_logits`` are available.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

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


def chiral_tetrahedral_atoms(mol: Chem.Mol, *, include_unspecified: bool = False) -> list[int]:
    """Return atom indices of tetrahedral stereocenters that admit CIP ``(R)``/``(S)`` labels.

    Achiral ring cis/trans centers (which carry ``@``/``@@`` without ``(R)``/``(S)`` CIP codes)
    are intentionally excluded so their relative ring geometry is preserved untouched.
    """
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
        return []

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
    return out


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


def set_target_atom_cip_labels(mol: Chem.Mol, desired_cip: dict[int, str]) -> Chem.Mol:
    """Return a copy of ``mol`` with ``CHI_TETRAHEDRAL_CW``/``CCW`` set to match ``desired_cip``."""
    if not desired_cip:
        return Chem.Mol(mol)
    m = Chem.Mol(mol)
    active: dict[int, str] = {}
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
        active[idx] = c
    if not active:
        return Chem.Mol(mol)

    for _pass in range(2):
        cur_cips = atom_cip_map(m)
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
        if not changed:
            break

    cur_cips = atom_cip_map(m)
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
        return Chem.Mol(mol)
    return m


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


def _smooth_ink_grid(image: torch.Tensor | np.ndarray, target_res: int = 96) -> np.ndarray:
    """Downsample & C4-symmetrically blur ``image`` to ``[S, S]`` float32 ink in ``[0, 1]``."""
    t = torch.as_tensor(image, dtype=torch.float32).detach().cpu()
    if t.ndim == 3:
        t = t[0]
    if t.ndim != 2:
        raise ValueError(f"Expected 2D or [1, H, W] image, got {tuple(t.shape)}")
    x = t[None, None]
    h, w = t.shape
    if h == w and h > target_res and h % target_res == 0:
        stride = h // target_res
        x = F.avg_pool2d(x, kernel_size=stride, stride=stride)
    elif (h, w) != (target_res, target_res):
        x = F.interpolate(x, size=(target_res, target_res), mode="bilinear", align_corners=False)
    k1 = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
    k2 = (k1[:, None] * k1[None, :] / 16.0)[None, None]
    # Three C4-symmetric binomial passes build a smooth attraction basin around drawn bond strokes
    for _ in range(3):
        x = F.conv2d(x, k2, padding=1)
    arr = x[0, 0].numpy()
    mx = float(arr.max())
    return arr / mx if mx > 1e-6 else arr


def _candidate_2d_skeletons(mol: Chem.Mol) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 1-2 candidate ``(atom_xy [N, 2], skeleton_xy [M, 2])`` 2D layouts for ``mol``."""
    base = Chem.RemoveHs(Chem.Mol(mol))
    n_atoms = base.GetNumAtoms()
    if n_atoms == 0:
        return []
    layouts: list[tuple[np.ndarray, np.ndarray]] = []
    try_coordgen = (False, True) if 4 <= n_atoms <= 64 else (False,)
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
        # Convert RDKit (+x right, +y up) to canvas orientation (+x right, +y down) as s=+1 base
        atom_xy = np.array(
            [
                [float(conf.GetAtomPosition(i).x), -float(conf.GetAtomPosition(i).y)]
                for i in range(n_atoms)
            ],
            dtype=np.float32,
        )
        pts = [atom_xy]
        if base.GetNumBonds() > 0:
            b_idx = np.array(
                [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in base.GetBonds()], dtype=np.int64
            )
            p0 = atom_xy[b_idx[:, 0]]
            p1 = atom_xy[b_idx[:, 1]]
            pts.extend([0.75 * p0 + 0.25 * p1, 0.50 * p0 + 0.50 * p1, 0.25 * p0 + 0.75 * p1])
        skel_xy = np.concatenate(pts, axis=0)
        layouts.append((atom_xy, skel_xy))
    return layouts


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


def register_mol_2d_to_image(
    mol: Chem.Mol,
    chiral_indices: Sequence[int],
    *,
    image: torch.Tensor | np.ndarray | None = None,
    stereo_probs: np.ndarray | None = None,
) -> np.ndarray | None:
    """Register ``mol``'s 2D skeleton onto ``image`` + ``stereo_probs`` over ``O(2)``.

    Returns projected normalized canvas coordinates ``[K, 2]`` in ``[0, 1]^2`` for
    ``chiral_indices``. Coarse and fine grids divide 90 degrees evenly so ``rot90`` image +
    heatmap rotations induce an exact bijection of hypotheses (preserving C4 equivariance).
    """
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

    layouts = _candidate_2d_skeletons(mol)
    if not layouts:
        return None

    coarse_angles = np.arange(
        0, 360, 5, dtype=np.float32
    )  # 72 angles (step=5 divides 90 -> exact C4!)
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
            src_rms = float(math.sqrt(float((skel_0**2).mean()) + 1e-8))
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
            src_rms = float(math.sqrt(float((skel_0**2).mean()) + 1e-8))
            if src_rms < 1e-5:
                return np.repeat(center_uv[None, :], k_centers, axis=0)

        base_scale = target_rms / max(src_rms, 1e-5)
        chiral_0 = atom_0[np.asarray(chiral_indices, dtype=np.int64)]  # [K, 2]

        # Coarse O(2) x scale sweep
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
        # Fine C4-symmetric local refinement around top coarse hypotheses
        fine_dtheta = np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0], dtype=np.float32)
        fine_dscale = (0.97, 1.00, 1.03)
        shifts = (-0.012, 0.0, 0.012)
        shift_grid = np.array(
            [(dx, dy) for dx in shifts for dy in shifts], dtype=np.float32
        )  # [9, 2]

        for _, idx_m, sc0 in top_hyps[:4]:
            refl = 1.0 if idx_m < len(coarse_angles) else -1.0
            ang0 = float(coarse_angles[idx_m % len(coarse_angles)])
            f_mats = _build_o2_matrices((ang0 + fine_dtheta) % 360.0, (refl,))  # [7, 2, 2]
            f_skel = np.einsum("pts,ms->pmt", f_mats, skel_0)  # [7, M, 2]
            f_chiral = np.einsum("pts,ks->pkt", f_mats, chiral_0)  # [7, K, 2]
            for dsc in fine_dscale:
                sc = sc0 * dsc
                # [7, 9, M, 2]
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


def extract_chiral_peaks(
    r_prob: np.ndarray,
    s_prob: np.ndarray,
    *,
    min_peak: float = 0.25,
    bg_floor: float = 0.12,
) -> list[tuple[np.ndarray, float, int]]:
    """Extract sub-cell ``(uv, strength, sign in {+1: R, -1: S})`` peaks from ``(R, S)`` maps."""
    h, w = r_prob.shape
    peaks: list[tuple[np.ndarray, float, int]] = []
    for chan_prob, other_prob, sign in ((r_prob, s_prob, 1), (s_prob, r_prob, -1)):
        t = torch.from_numpy(chan_prob)[None, None]
        pooled = F.max_pool2d(t, kernel_size=3, stride=1, padding=1)[0, 0].numpy()
        ys, xs = np.where((chan_prob >= min_peak) & (chan_prob >= pooled - 1e-7))
        for r, c in zip(ys.tolist(), xs.tolist(), strict=True):
            # Suppress weaker opposite-channel duplicate at identical cell unless both are strong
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


def compute_bipartite_atom_log_odds(
    mol: Chem.Mol,
    chiral_indices: Sequence[int],
    head_logits_i: torch.Tensor,
    *,
    image_i: torch.Tensor | None = None,
    min_peak: float = 0.25,
    bg_floor: float = 0.12,
    max_match_dist: float = 0.24,
) -> dict[int, float]:
    """Compute per-atom ``(R) - (S)`` log-odds via 2D registration + Hungarian matching."""
    k = len(chiral_indices)
    if k == 0:
        return {}
    logits_np = head_logits_i.detach().float().cpu().numpy()
    probs_np = torch.sigmoid(head_logits_i.detach().float()).cpu().numpy()
    r_prob, s_prob = probs_np[0], probs_np[1]
    if float(max(r_prob.max(), s_prob.max())) < min_peak:
        return {}

    chiral_uv = register_mol_2d_to_image(mol, chiral_indices, image=image_i, stereo_probs=probs_np)
    if chiral_uv is None:
        return {}

    r_loc_p = _bilinear_sample_2d(r_prob, chiral_uv)
    s_loc_p = _bilinear_sample_2d(s_prob, chiral_uv)
    r_loc_l = _bilinear_sample_2d(logits_np[0], chiral_uv)
    s_loc_l = _bilinear_sample_2d(logits_np[1], chiral_uv)

    peaks = extract_chiral_peaks(r_prob, s_prob, min_peak=min_peak, bg_floor=bg_floor)
    matched_delta: dict[int, float] = {}
    if peaks:
        peak_uv = np.stack([p[0] for p in peaks], axis=0)  # [M, 2]
        diff = chiral_uv[:, None, :] - peak_uv[None, :, :]  # [K, M, 2]
        dist = np.sqrt((diff**2).sum(axis=-1))  # [K, M]
        # Pad with K dummy unmatched columns at cost max_match_dist**2 so outliers stay unmatched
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
            # Hungarian peak assignment dominates on tight vicinal (2R, 3S) pairs while local
            # bilinear gradient reinforces consistent centers.
            val = matched_delta[pos] + (0.30 * loc_delta if loc_max >= min_peak * 0.6 else 0.0)
            out[int(atom_idx)] = val
        elif loc_max >= min_peak * 0.75:
            out[int(atom_idx)] = loc_delta
    return out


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

    for i, smi in enumerate(out):
        if not smi:
            continue
        allow_unspec = promote_unspecified_cip_prob is not None
        if "@" not in smi and not allow_unspec:
            continue

        # Parse keeping _tok_pos so TokenAtomCIPHead logits map 1-to-1 onto RDKit atoms
        mol_tok, toks = parse_smiles_with_token_positions(smi)
        if mol_tok is None:
            continue
        chiral_idxs = chiral_tetrahedral_atoms(mol_tok, include_unspecified=allow_unspec)
        if not chiral_idxs:
            continue

        # 1. Per-atom log-odds from TokenAtomCIPHead (when align_mode == "token_cip_fusion")
        tok_atom_delta: dict[int, float] = {}
        if align_mode == "token_cip_fusion" and tok_probs_all is not None:
            row_probs = tok_probs_all[i]  # [L_max, 3] -> (none, R, S)
            # Verify token alignment if raw token_ids + tokenizer were supplied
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
                        # Bounded probability margin + log-odds ratio
                        log_odds = math.log(max(p_r, 1e-4) / max(p_s, 1e-4))
                        tok_atom_delta[idx] = (p_r - p_s) + 0.25 * max(min(log_odds, 4.0), -4.0)

        # 2. Per-atom log-odds from 2D SpatialStereoHead bipartite registration
        bip_atom_delta: dict[int, float] = {}
        if head_logits is not None:
            defined_or_promoted = [
                idx
                for idx in chiral_idxs
                if mol_tok.GetAtomWithIdx(idx).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
                or idx in tok_atom_delta
            ]
            if defined_or_promoted:
                bip_atom_delta = compute_bipartite_atom_log_odds(
                    mol_tok,
                    defined_or_promoted,
                    head_logits[i],
                    image_i=images[i] if images is not None else None,
                    min_peak=min_peak,
                    bg_floor=bg_floor,
                )

        # 3. Fuse evidence per stereocenter and set RDKit chiral tags
        w_tok = float(token_fusion_weight) if align_mode == "token_cip_fusion" else 0.0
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
        aligned_mol = set_target_atom_cip_labels(mol_tok, desired_cip)
        std_out = standardize(labelled_smiles(aligned_mol))
        if std_out.valid and std_out.smiles:
            out[i] = std_out.smiles
    return out


__all__ = [
    "ALIGN_MODES",
    "align_smiles_with_stereo_head",
    "atom_cip_map",
    "chiral_tetrahedral_atoms",
    "cip_counts",
    "compute_bipartite_atom_log_odds",
    "extract_chiral_peaks",
    "hungarian_assign",
    "is_atom_token",
    "parse_smiles_with_token_positions",
    "register_mol_2d_to_image",
    "set_target_atom_cip_labels",
    "token_cip_labels",
]
