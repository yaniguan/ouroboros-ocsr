"""Stereo from predicted wedge/hash bonds + 2D atom positions, assigned by RDKit (#157).

CIP labels depend on the whole graph, but the drawing encodes stereo locally as wedge and hash
bonds. This module follows the MolScribe recipe: predict a direction class per bond, place the
atoms in 2D (here with the bipartite O(2) registration of ``stereo_align``), set the bond
directions on an RDKit molecule and let ``AssignChiralTypesFromBondDirs`` derive the chiral tags.

Bond classes (``BOND_DIR_CLASSES``) are relative to an ordered atom pair ``(u, v)``:

  plain        no stereo bond
  wedge_begin  solid wedge whose narrow end is at ``u``
  hash_begin   hashed wedge whose narrow end is at ``u``
  wedge_end    solid wedge whose narrow end is at ``v``
  hash_end     hashed wedge whose narrow end is at ``v``
  wavy         wavy / "either" bond (unspecified centre)

A bond from heavy atom ``u`` to a hydrogen (explicit in the drawing, implicit in SMILES) is keyed
as the self pair ``(u, u)``. Labels come for free from the MolBlock wedges of synthetic
renderings (``drawn_bond_labels``) and map onto SMILES tokens with ``bond_direction_targets``.

``BOND_DIR_ALIGN_MODE = "bond_dir"`` is the decode-time mode that sits next to
``token_cip_fusion``: see ``align_smiles_with_bond_dirs`` and
``ouroboros.encoder.bond_dir_head.generate_with_bond_dirs``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D

from ouroboros.decode.stereo_align import parse_smiles_with_token_positions
from ouroboros.labels import labelled_smiles

BOND_DIR_ALIGN_MODE = "bond_dir"
BOND_DIR_CLASSES = ("plain", "wedge_begin", "hash_begin", "wedge_end", "hash_end", "wavy")
CLASS_INDEX = {c: i for i, c in enumerate(BOND_DIR_CLASSES)}
_KIND = {Chem.BondDir.BEGINWEDGE: "wedge", Chem.BondDir.BEGINDASH: "hash"}
_DIR = {"wedge": Chem.BondDir.BEGINWEDGE, "hash": Chem.BondDir.BEGINDASH}
_MOLFILE_KIND = {"1": "wedge", "6": "hash", "4": "wavy"}  # V2000 bond stereo field


def _bond_kind(bond: Chem.Bond) -> str | None:
    """``wedge`` / ``hash`` / ``wavy`` from the bond direction or the parsed MolBlock field."""
    d = bond.GetBondDir()
    if d in _KIND:
        return _KIND[d]
    if d == Chem.BondDir.UNKNOWN:
        return "wavy"
    if bond.HasProp("_MolFileBondStereo"):
        return _MOLFILE_KIND.get(bond.GetProp("_MolFileBondStereo"))
    return None


def _heavy_index(mol: Chem.Mol) -> dict[int, int]:
    """Drawn atom index -> index after ``RemoveHs`` (hydrogens dropped, order kept)."""
    out, k = {}, 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 1:
            out[atom.GetIdx()] = k
            k += 1
    return out


def drawn_bond_labels(drawn: Chem.Mol) -> dict[tuple[int, int], str]:
    """Non-plain bond classes of a drawn molecule, keyed on heavy-atom indices.

    Indices refer to ``Chem.RemoveHs(drawn)`` (hydrogens removed, heavy-atom order kept). Pairs
    are ``(min, max)`` for heavy-heavy bonds and ``(u, u)`` for a bond from ``u`` to hydrogen.
    """
    heavy = _heavy_index(drawn)
    out: dict[tuple[int, int], str] = {}
    for bond in drawn.GetBonds():
        kind = _bond_kind(bond)
        if kind is None:
            continue
        b, e = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if b not in heavy and e not in heavy:
            continue
        if e not in heavy or b not in heavy:  # bond to a hydrogen -> self pair on the heavy atom
            u = heavy[b] if b in heavy else heavy[e]
            side = "begin" if b in heavy else "end"
            out[(u, u)] = kind if kind == "wavy" else f"{kind}_{side}"
            continue
        u, v = heavy[b], heavy[e]
        key = (min(u, v), max(u, v))
        out[key] = kind if kind == "wavy" else f"{kind}_{'begin' if u == key[0] else 'end'}"
    return out


def _h_position(xy: np.ndarray, parent: int, nbrs: Sequence[int], bond_len: float) -> np.ndarray:
    """Where a drawer puts a hydrogen: opposite the mean direction of the heavy neighbours."""
    p = xy[parent]
    vecs = [xy[n] - p for n in nbrs]
    units = [v / n for v in vecs if (n := float(np.linalg.norm(v))) > 1e-6]
    s = -np.sum(units, axis=0) if units else np.array([1.0, 0.0])
    if float(np.linalg.norm(s)) < 1e-3:  # symmetric neighbours: go perpendicular to the first
        u = units[0] if units else np.array([1.0, 0.0])
        s = np.array([-u[1], u[0]])
    return p + bond_len * s / float(np.linalg.norm(s))


def apply_bond_labels(
    mol: Chem.Mol,
    coords_xy: np.ndarray,
    labels: Mapping[tuple[int, int], str],
    *,
    keep_existing: bool = False,
    ez_from_coords: bool = False,
) -> Chem.Mol:
    """Return ``mol`` with chirality derived from bond directions at the given 2D positions.

    ``coords_xy[i]`` is the position of heavy atom ``i`` with y pointing *up* (MolBlock
    convention; negate image rows). ``labels`` uses the pair convention of
    ``drawn_bond_labels``; ``plain`` entries are ignored and ``wavy`` marks the centre as
    unspecified. With ``keep_existing=False`` every chiral tag is cleared first, so the result
    depends on the wedges only; otherwise only atoms with a wedge are overwritten.
    ``ez_from_coords`` also perceives E/Z of double bonds from the coordinates.
    """
    base = Chem.RemoveHs(Chem.Mol(mol))
    n = base.GetNumAtoms()
    xy = np.asarray(coords_xy, dtype=np.float64)
    if xy.shape != (n, 2):
        raise ValueError(f"coords_xy must have shape ({n}, 2), got {xy.shape}")
    rw = Chem.RWMol(base)
    for bond in rw.GetBonds():
        bond.SetBondDir(Chem.BondDir.NONE)
    if not keep_existing:
        for atom in rw.GetAtoms():
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    lens = [float(np.linalg.norm(xy[b.GetBeginAtomIdx()] - xy[b.GetEndAtomIdx()]))
            for b in base.GetBonds()]
    bond_len = float(np.median(lens)) if lens else 1.0
    positions = [xy[i] for i in range(n)]
    wavy: list[int] = []
    directed: list[tuple[int, int, Chem.BondDir]] = []
    for (u, v), cls in labels.items():
        if cls == "plain":
            continue
        if cls not in CLASS_INDEX:
            raise ValueError(f"unknown bond class {cls!r}")
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"pair {(u, v)} out of range for {n} atoms")
        if cls == "wavy":
            wavy.append(u)
            continue
        kind, side = cls.split("_")
        if u == v:
            if side != "begin":
                continue  # a wedge whose narrow end is the hydrogen carries no information
            atom = rw.GetAtomWithIdx(u)
            if atom.GetTotalNumHs() < 1:
                continue
            nbrs = [a.GetIdx() for a in atom.GetNeighbors()]
            atom.SetNumExplicitHs(max(atom.GetNumExplicitHs() - 1, 0))
            atom.SetNoImplicit(False)
            h = rw.AddAtom(Chem.Atom(1))
            rw.AddBond(u, h, Chem.BondType.SINGLE)
            positions.append(_h_position(xy, u, nbrs, bond_len))
            directed.append((u, h, _DIR[kind]))
            continue
        if rw.GetBondBetweenAtoms(u, v) is None:
            continue  # the decoded graph has no such bond
        start, other = (u, v) if side == "begin" else (v, u)
        directed.append((start, other, _DIR[kind]))
    for start, other, d in directed:
        bond = rw.GetBondBetweenAtoms(start, other)
        if bond.GetBeginAtomIdx() != start:  # RDKit wedges point from the bond's begin atom
            btype, arom = bond.GetBondType(), bond.GetIsAromatic()
            rw.RemoveBond(start, other)
            rw.AddBond(start, other, btype)
            bond = rw.GetBondBetweenAtoms(start, other)
            bond.SetIsAromatic(arom)
        bond.SetBondDir(d)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    conf = Chem.Conformer(out.GetNumAtoms())
    for i, p in enumerate(positions):
        conf.SetAtomPosition(i, Point3D(float(p[0]), float(p[1]), 0.0))
    conf.Set3D(False)
    out.RemoveAllConformers()
    cid = out.AddConformer(conf, assignId=True)
    if directed:
        Chem.AssignChiralTypesFromBondDirs(out, cid, True)
    for u in wavy:
        out.GetAtomWithIdx(u).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    if ez_from_coords:
        Chem.DetectBondStereoChemistry(out, out.GetConformer(cid))
    Chem.AssignStereochemistry(out, cleanIt=True, force=True)
    return Chem.RemoveHs(out)


def smiles_bond_pairs(smiles: str) -> tuple[Chem.Mol | None, list[tuple[int, int, int, int]]]:
    """Candidate stereo bonds of a SMILES as ``(atom_u, atom_v, tok_u, tok_v)``.

    Every heavy-heavy bond is listed with ``tok_u < tok_v``; atoms that carry at least one
    hydrogen and could be tetrahedral centres (3+ heavy neighbours, or an existing chiral tag)
    also get the self pair ``(u, u, tok_u, tok_u)`` for a wedge to their hydrogen.
    """
    mol, _ = parse_smiles_with_token_positions(smiles)
    if mol is None:
        return None, []
    tok = [a.GetIntProp("_tok_pos") for a in mol.GetAtoms()]
    pairs = []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if tok[u] > tok[v]:
            u, v = v, u
        pairs.append((u, v, tok[u], tok[v]))
    for a in mol.GetAtoms():
        if a.GetTotalNumHs() >= 1 and (
            a.GetDegree() >= 3 or a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        ):
            pairs.append((a.GetIdx(), a.GetIdx(), tok[a.GetIdx()], tok[a.GetIdx()]))
    return mol, pairs


def bond_direction_targets(
    drawn: Chem.Mol, label_smiles: str
) -> list[tuple[int, int, int]] | None:
    """``(tok_u, tok_v, class_index)`` for every candidate pair of ``label_smiles``.

    ``drawn`` is the rendered molecule (``ouroboros.data.render.depict``) whose MolBlock wedges
    define the classes; ``label_smiles`` is its label. Atoms are matched with stereo-aware
    substructure search; ``None`` when the two do not match.
    """
    mol, pairs = smiles_bond_pairs(label_smiles)
    if mol is None:
        return None
    heavy = Chem.RemoveHs(drawn)
    match = heavy.GetSubstructMatch(mol, useChirality=True) or heavy.GetSubstructMatch(mol)
    if len(match) != mol.GetNumAtoms():
        return None
    labels = drawn_bond_labels(drawn)
    out = []
    for u, v, tu, tv in pairs:
        du, dv = match[u], match[v]
        if u == v:
            cls = labels.get((du, du), "plain")
        else:
            key = (min(du, dv), max(du, dv))
            cls = labels.get(key, "plain")
            if cls not in ("plain", "wavy") and du != key[0]:  # pair order flipped vs drawing
                kind, side = cls.split("_")
                cls = f"{kind}_{'end' if side == 'begin' else 'begin'}"
        out.append((tu, tv, CLASS_INDEX[cls]))
    return out


def align_smiles_with_bond_dirs(
    smiles: str,
    pair_classes: Sequence[tuple[int, int, int]],
    coords_xy: np.ndarray | None,
    *,
    keep_existing: bool = True,
) -> str:
    """Decode-time ``bond_dir`` mode for one prediction; returns the input on any failure.

    ``pair_classes`` are ``(atom_u, atom_v, class_index)`` over ``smiles_bond_pairs`` atoms and
    ``coords_xy`` the heavy-atom positions (y up), e.g. from ``registered_coordinates``.
    """
    mol, _ = parse_smiles_with_token_positions(smiles)
    if mol is None or coords_xy is None:
        return smiles
    labels = {(u, v): BOND_DIR_CLASSES[c] for u, v, c in pair_classes if c}
    if not labels:
        return smiles
    try:
        out = apply_bond_labels(mol, coords_xy, labels, keep_existing=keep_existing)
        return labelled_smiles(out)
    except Exception:  # noqa: BLE001 - RDKit raises assorted errors on odd graphs
        return smiles


def registered_coordinates(mol: Chem.Mol, image) -> np.ndarray | None:
    """Heavy-atom positions of ``mol`` registered onto ``image`` (y up), or ``None``."""
    from ouroboros.decode.stereo_align import register_mol_2d_to_image

    base = Chem.RemoveHs(Chem.Mol(mol))
    uv = register_mol_2d_to_image(base, list(range(base.GetNumAtoms())), image=image)
    if uv is None:
        return None
    uv = np.asarray(uv, dtype=np.float64)
    return np.stack([uv[:, 0], -uv[:, 1]], axis=1)


def is_reflection(src_xy: np.ndarray, dst_xy: np.ndarray) -> bool:
    """True when the best orthogonal Procrustes map from ``src`` to ``dst`` is a reflection."""
    a = np.asarray(src_xy, dtype=np.float64)
    b = np.asarray(dst_xy, dtype=np.float64)
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    return bool(np.linalg.det(u @ vt) < 0)


__all__ = [
    "BOND_DIR_ALIGN_MODE",
    "BOND_DIR_CLASSES",
    "CLASS_INDEX",
    "align_smiles_with_bond_dirs",
    "apply_bond_labels",
    "bond_direction_targets",
    "drawn_bond_labels",
    "is_reflection",
    "registered_coordinates",
    "smiles_bond_pairs",
]
