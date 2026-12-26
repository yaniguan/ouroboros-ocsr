"""Extended SMILES with attachment points for R-group / Markush figures (#158, Phase 1).

Format (a small subset of the MolParser E-SMILES idea, arXiv:2411.11098)::

    <core SMILES with bare * atoms><sep><a>K:LABEL</a>...<r>K:LABEL</r>...<c>K</c>...

* The core is ordinary SMILES. Every pseudo-atom is written as a bare ``*``, so the core
  vocabulary does not grow with the label set.
* ``<a>K:LABEL</a>``: the ``*`` with atom index ``K`` (atom order of the core SMILES) is the
  group ``LABEL`` (R1, X, Ar, OMe, ...). Its single neighbour is the attachment atom.
* ``<r>K:LABEL</r>``: variable ring attachment. ``LABEL`` is bonded to *some* atom of the
  smallest ring that contains core atom ``K`` (a bond drawn into the ring centre).
* ``<c>K</c>``: an unlabelled ``*`` at index ``K`` is a connection point to a structure outside
  the figure.

``markush_match`` answers how to score a Markush prediction that cannot be expanded against a
plain gold SMILES: labels that are known abbreviations are expanded first; remaining labels and
ring attachments become wildcards, and the gold must be an instance of the Markush structure
(core atoms keep their degree, wildcards match any substituent). This is a separate, looser
column; it never counts as strict exact.

``attachment_example`` builds supervised synthetic examples with attachment points from
``ouroboros.data.rgroups.substitute``; ``attachment_split`` assigns a molecule to a fixed
``train``/``val``/``heldout`` split by the hash of its stereo-free core, so the held-out
attachment split never shares a core with training. ``render_extended`` draws an extended
SMILES, including ``<r>`` attachments as a bond from the ring centre to the label.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field

from rdkit import Chem

from ouroboros.decode.tokenizer import tokenize
from ouroboros.labels import ISOTOPE_LABELS, LABEL_ISOTOPES, LABELS, parse_labelled

SEP = "<sep>"
EXT_TAGS = ("<a>", "</a>", "<r>", "</r>", "<c>", "</c>")
_ITEM = re.compile(r"<(a|r)>(\d+):([^<]+)</\1>|<c>(\d+)</c>")


@dataclass
class ExtendedSmiles:
    core: str
    atom_labels: dict[int, str] = field(default_factory=dict)
    ring_attachments: list[tuple[int, str]] = field(default_factory=list)
    connections: list[int] = field(default_factory=list)

    def format(self) -> str:
        items = [f"<a>{k}:{v}</a>" for k, v in sorted(self.atom_labels.items())]
        items += [f"<r>{k}:{v}</r>" for k, v in self.ring_attachments]
        items += [f"<c>{k}</c>" for k in sorted(self.connections)]
        return self.core + (SEP + "".join(items) if items else "")

    @property
    def is_plain(self) -> bool:
        return not (self.atom_labels or self.ring_attachments or self.connections)


def parse_extended(text: str) -> ExtendedSmiles:
    """Parse and validate an extended SMILES string (raises ``ValueError``)."""
    core, sep, ext = text.partition(SEP)
    mol = Chem.MolFromSmiles(core)
    if mol is None:
        raise ValueError(f"invalid core SMILES: {core!r}")
    out = ExtendedSmiles(core)
    pos = 0
    for m in _ITEM.finditer(ext):
        if m.start() != pos:
            raise ValueError(f"unparsable extension near {ext[pos:]!r}")
        pos = m.end()
        if m[4] is not None:
            out.connections.append(int(m[4]))
        elif m[1] == "a":
            out.atom_labels[int(m[2])] = m[3]
        else:
            out.ring_attachments.append((int(m[2]), m[3]))
    if pos != len(ext):
        raise ValueError(f"unparsable extension near {ext[pos:]!r}")
    n = mol.GetNumAtoms()
    dummies = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0}
    for k, label in out.atom_labels.items():
        if k not in dummies:
            raise ValueError(f"<a>{k}</a> does not point at a * atom")
        if label not in LABEL_ISOTOPES:
            raise ValueError(f"unknown label {label!r}")
    for k in out.connections:
        if k not in dummies or k in out.atom_labels:
            raise ValueError(f"<c>{k}</c> must point at an unlabelled * atom")
    ring_info = mol.GetRingInfo()
    for k, label in out.ring_attachments:
        if not 0 <= k < n or not ring_info.NumAtomRings(k):
            raise ValueError(f"<r>{k}</r> does not point at a ring atom")
        if label not in LABEL_ISOTOPES:
            raise ValueError(f"unknown label {label!r}")
    return out


def from_labelled(smiles_or_mol, ring_attachments=()) -> ExtendedSmiles:
    """Convert a labelled SMILES / molecule (isotope-labelled dummies) to extended form.

    ``ring_attachments`` are ``(atom_index_in_input, label)`` pairs; indices are remapped to the
    atom order of the canonical core SMILES.
    """
    mol = parse_labelled(smiles_or_mol) if isinstance(smiles_or_mol, str) else smiles_or_mol
    if mol is None:
        raise ValueError("invalid labelled SMILES")
    plain = Chem.Mol(mol)
    labels_by_input = {}
    for atom in plain.GetAtoms():
        if atom.GetAtomicNum() == 0:
            labels_by_input[atom.GetIdx()] = ISOTOPE_LABELS.get(atom.GetIsotope())
            atom.SetIsotope(0)
            if atom.HasProp("atomLabel"):
                atom.ClearProp("atomLabel")
    core = Chem.MolToSmiles(plain)
    order = list(map(int, plain.GetProp("_smilesAtomOutputOrder").strip("[]").split(",")[:-1]))
    new_index = {old: new for new, old in enumerate(order)}
    out = ExtendedSmiles(core)
    for old, label in labels_by_input.items():
        if label:
            out.atom_labels[new_index[old]] = label
        else:
            out.connections.append(new_index[old])
    out.ring_attachments = [(new_index[k], lab) for k, lab in ring_attachments]
    return out


def to_labelled_mol(es: ExtendedSmiles) -> Chem.Mol:
    """Core molecule with ``<a>`` labels restored as isotope-labelled dummies."""
    mol = Chem.MolFromSmiles(es.core)
    for k, label in es.atom_labels.items():
        mol.GetAtomWithIdx(k).SetIsotope(LABEL_ISOTOPES[label])
    return mol


def _wildcard_query(mol: Chem.Mol) -> Chem.Mol:
    mol = Chem.Mol(mol)
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetIsotope(0)  # a label isotope would otherwise restrict the wildcard
    params = Chem.AdjustQueryParameters.NoAdjustments()
    params.makeDummiesQueries = True
    return Chem.AdjustQueryProperties(mol, params)


def markush_match(pred: str | ExtendedSmiles, gold: str) -> bool:
    """True when the plain ``gold`` SMILES is an instance of the Markush prediction."""
    from ouroboros.data.rgroups import ABBREVIATIONS
    from ouroboros.labels import labelled_smiles

    es = parse_extended(pred) if isinstance(pred, str) else pred
    g = Chem.MolFromSmiles(gold)
    if g is None:
        return False
    Chem.RemoveStereochemistry(g)
    mol = to_labelled_mol(es)
    if any(v in ABBREVIATIONS for v in es.atom_labels.values()):
        try:  # known abbreviations become atoms; generic labels stay wildcards
            mol = _expand_known_only(labelled_smiles(mol))
        except Exception:  # noqa: BLE001 - RDKit sanitization errors
            return False
    Chem.RemoveStereochemistry(mol)
    if all(a.GetAtomicNum() for a in mol.GetAtoms()) and not es.ring_attachments:
        return Chem.MolToSmiles(mol) == Chem.MolToSmiles(g)
    ring_atoms: set[int] = set()
    if es.ring_attachments:
        core_mol = Chem.MolFromSmiles(es.core)
        if core_mol is None:
            return False
        Chem.GetSSSR(core_mol)  # initialise ring info explicitly (AtomRings on an
        # uninitialised RingInfo can read a garbage length and raise MemoryError)
        rings = core_mol.GetRingInfo().AtomRings()
        for k, _ in es.ring_attachments:
            containing = [r for r in rings if k in r]
            if not containing:
                return False
            ring_atoms |= set(min(containing, key=len))
    query = _wildcard_query(mol)
    n_ring = len(es.ring_attachments)
    for match in g.GetSubstructMatches(query, uniquify=False, useChirality=False,
                                       maxMatches=500):
        extra = 0
        ok = True
        for qi, gi in enumerate(match):
            qa = mol.GetAtomWithIdx(qi)
            if qa.GetAtomicNum() == 0:
                continue
            d = g.GetAtomWithIdx(gi).GetDegree() - qa.GetDegree()
            if d == 0:
                continue
            if qi in ring_atoms and d == 1:
                extra += 1
                continue
            ok = False
            break
        if ok and extra == n_ring:
            return True
    return False


def _expand_known_only(smiles: str) -> Chem.Mol:
    """Expand known abbreviation aliases and leave generic R labels as dummies."""
    from ouroboros.data.rgroups import ABBREVIATIONS, _target_template

    mol = parse_labelled(smiles)
    rw = Chem.RWMol(mol)
    for atom in list(mol.GetAtoms()):
        label = ISOTOPE_LABELS.get(atom.GetIsotope()) if atom.GetAtomicNum() == 0 else None
        if label not in ABBREVIATIONS:
            continue
        capped, _, _ = _target_template(label)
        idx = atom.GetIdx()
        rw.ReplaceAtom(idx, Chem.Atom(capped.GetAtomWithIdx(1)))
        mapping = {1: idx}
        for j in range(2, capped.GetNumAtoms()):
            mapping[j] = rw.AddAtom(Chem.Atom(capped.GetAtomWithIdx(j)))
        for b in capped.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if u and v:
                rw.AddBond(mapping[u], mapping[v], b.GetBondType())
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out


def extended_vocab_tokens() -> list[str]:
    """Tokens to ``SmilesTokenizer.extend`` for an extended-SMILES head."""
    return [SEP, *EXT_TAGS, ":", *[str(i) for i in range(10)], *LABELS]


def tokenize_extended(text: str) -> list[str]:
    """Core tokens (``ouroboros.decode.tokenizer.tokenize``) + suffix tokens.

    Atom indices are spelled digit by digit; labels are single tokens."""
    core, sep, ext = text.partition(SEP)
    toks = tokenize(core)
    if not sep:
        return toks
    toks.append(SEP)
    suffix: list[str] = []
    for m in _ITEM.finditer(ext):
        if m[4] is not None:
            suffix += ["<c>", *m[4], "</c>"]
        else:
            suffix += [f"<{m[1]}>", *m[2], ":", m[3], f"</{m[1]}>"]
    if "".join(suffix) != ext:
        raise ValueError(f"extended suffix not fully tokenized: {ext!r}")
    toks.extend(suffix)
    return toks


def attachment_split(smiles: str, val_frac: float = 0.05, heldout_frac: float = 0.10) -> str:
    """``train`` / ``val`` / ``heldout`` by SHA-256 of the stereo-free canonical core."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    Chem.RemoveStereochemistry(mol)
    h = int(hashlib.sha256(Chem.MolToSmiles(mol).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < heldout_frac:
        return "heldout"
    if h < heldout_frac + val_frac:
        return "val"
    return "train"


def attachment_example(
    smiles: str, rng: random.Random, *, label: str | None = None
) -> tuple[Chem.Mol, ExtendedSmiles] | None:
    """Collapse one pendant group to a labelled attachment point.

    Returns ``(drawable labelled molecule, extended target)``, or ``None`` when no pendant group
    can be collapsed. The drawable molecule renders with ``ouroboros.data.render.render``; the
    split of the example is ``attachment_split`` of the *output core*.
    """
    from ouroboros.data.rgroups import substitute

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    out = substitute(mol, rng, label)
    if not any(a.GetAtomicNum() == 0 for a in out.GetAtoms()):
        return None
    return out, from_labelled(out)


def render_extended(
    es: ExtendedSmiles,
    style,
    size: int = 384,
    seed: int = 0,
    *,
    apply_postprocess: bool = True,
):
    """Draw ``es`` (``<r>`` attachments as ring-centre bonds) and re-derive its target.

    Returns ``(Rendered, ExtendedSmiles)``; the target is rebuilt from the drawn MolBlock, so its
    core and indices follow what was drawn.
    """
    from ouroboros.data.render import render

    r = render(
        to_labelled_mol(es),
        style,
        size=size,
        seed=seed,
        apply_postprocess=apply_postprocess,
        ring_attachments=es.ring_attachments,
    )
    drawn = Chem.RemoveHs(Chem.MolFromMolBlock(r.molblock, removeHs=False))
    return r, from_labelled(drawn, es.ring_attachments)


__all__ = [
    "EXT_TAGS",
    "ExtendedSmiles",
    "SEP",
    "attachment_example",
    "attachment_split",
    "extended_vocab_tokens",
    "from_labelled",
    "markush_match",
    "parse_extended",
    "render_extended",
    "to_labelled_mol",
    "tokenize_extended",
]
