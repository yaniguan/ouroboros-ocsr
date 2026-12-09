"""Attribute recognition misses to R-groups, abbreviations, attachment points or stereo (#158).

Each miss (prediction not strictly equal to the gold after standardization) gets exactly one
primary category, checked in this order:

  invalid                   prediction does not parse / standardize
  rgroup_in_gold            the gold itself has pseudo-atoms (R, X, Ar, ``*`` attachment points,
                            abbreviation labels): an R-group / Markush-style figure
  abbreviation_in_pred      the prediction contains pseudo-atoms but the gold does not
                            (an abbreviation or R label was read but not expanded)
  stereo_only               constitution correct, stereo wrong
  abbreviation_group_error  the gold core outside its abbreviation-shaped substituents (OMe,
                            Ph, Boc, CO2Et, ... see ``AUDIT_ABBREVIATIONS``) is reproduced
                            exactly and every error sits on those substituents
  other_constitution        anything else

``RGROUP_CATEGORIES`` (the first-experiment "R-group or attachment" pool) are the two pseudo-atom
categories plus ``abbreviation_group_error``. The last one is a structural heuristic: the gold
SMILES does not record whether a substituent was drawn as text, so it is an upper bound.
Plain alkyl chains (Me, Et, Pr, Bu) are left out because figures usually draw them as lines.

``expansion_recovers`` is set when expanding the predicted aliases with
``ouroboros.data.rgroups.expand_aliases`` (no vocabulary change) makes the prediction strictly
exact; it measures the kill criterion "decode-time abbreviation expansion recovers the gain".
"""

from __future__ import annotations

import functools
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

from rdkit import Chem

from ouroboros.data.rgroups import ABBREVIATIONS
from ouroboros.eval.standardize import Std, flat_smiles, standardize
from ouroboros.labels import labelled_smiles

CATEGORIES = (
    "invalid",
    "rgroup_in_gold",
    "abbreviation_in_pred",
    "stereo_only",
    "abbreviation_group_error",
    "other_constitution",
)
RGROUP_CATEGORIES = frozenset({"rgroup_in_gold", "abbreviation_in_pred",
                               "abbreviation_group_error"})
AUDIT_ABBREVIATIONS = tuple(k for k in ABBREVIATIONS if k not in {"Me", "Et", "Pr", "Bu"})


@dataclass(frozen=True)
class MissAudit:
    category: str
    gold_has_pseudo_atoms: bool
    pred_has_pseudo_atoms: bool
    gold_abbreviation_sites: int
    expansion_recovers: bool
    multi_fragment_gold: bool


def has_pseudo_atoms(mol: Chem.Mol | None) -> bool:
    return mol is not None and any(a.GetAtomicNum() == 0 for a in mol.GetAtoms())


def _wildcard_query(mol: Chem.Mol) -> Chem.Mol:
    """Query copy of ``mol`` whose dummy atoms match any atom."""
    params = Chem.AdjustQueryParameters.NoAdjustments()
    params.makeDummiesQueries = True
    return Chem.AdjustQueryProperties(mol, params)


@functools.cache
def _template(name: str) -> tuple[Chem.Mol, tuple[int, ...]]:
    capped = Chem.MolFromSmiles("*" + ABBREVIATIONS[name])
    return _wildcard_query(capped), tuple(a.GetDegree() for a in capped.GetAtoms())


def abbreviation_sites(mol: Chem.Mol) -> list[tuple[str, int, frozenset[int]]]:
    """Non-overlapping pendant groups of ``mol`` equal to an abbreviation in
    ``AUDIT_ABBREVIATIONS``, as ``(name, anchor_atom, group_atoms)``; larger groups win.

    The anchor is the core atom bonded to the group root by a single non-ring bond, and the
    matched atoms must have no neighbours outside the group (a complete pendant)."""
    names = sorted(AUDIT_ABBREVIATIONS, key=lambda n: -_template(n)[0].GetNumAtoms())
    used: set[int] = set()
    out = []
    for name in names:
        tmpl, degrees = _template(name)
        for match in mol.GetSubstructMatches(tmpl, uniquify=False, useChirality=False):
            anchor, group = match[0], frozenset(match[1:])
            if anchor in used or used & group:
                continue
            bond = mol.GetBondBetweenAtoms(anchor, match[1])
            if bond is None or bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            if any(mol.GetAtomWithIdx(match[i]).GetDegree() != degrees[i]
                   for i in range(1, len(match))):
                continue
            used |= group
            out.append((name, anchor, group))
    return out


def _collapse(mol: Chem.Mol, sites) -> tuple[Chem.Mol, list[int]]:
    """Replace each site by one dummy atom; return the core and its dummy indices."""
    rw = Chem.RWMol(mol)
    dummies = []
    for _, anchor, _group in sites:
        d = rw.AddAtom(Chem.Atom(0))
        rw.AddBond(anchor, d, Chem.BondType.SINGLE)
        dummies.append(d)
    drop = sorted({i for _, _, g in sites for i in g}, reverse=True)
    for i in drop:
        rw.RemoveAtom(i)
    core = rw.GetMol()
    core.UpdatePropertyCache(strict=False)
    n_drop = len(drop)
    return _wildcard_query(core), [d - n_drop for d in dummies]


def error_confined_to_abbreviations(pred: Std, gold: Std) -> bool:
    """True when ``pred`` keeps the gold core and differs only on abbreviation-shaped sites."""
    g = Chem.Mol(gold.mol)
    p = Chem.Mol(pred.mol)
    Chem.RemoveStereochemistry(g)
    Chem.RemoveStereochemistry(p)
    sites = abbreviation_sites(g)
    if not sites:
        return False
    core, dummies = _collapse(g, sites)
    params = Chem.SubstructMatchParameters()
    params.useChirality = False
    params.maxMatches = 200
    dummy_set = set(dummies)
    for match in p.GetSubstructMatches(core, params):
        ok = True
        for ci, pi in enumerate(match):
            if ci in dummy_set:
                continue
            if p.GetAtomWithIdx(pi).GetDegree() != core.GetAtomWithIdx(ci).GetDegree():
                ok = False  # an extra branch on a core atom: the error is not on the sites
                break
        if ok:
            return True
    return False


def _expanded_exact(pred: str, gold: Std) -> bool:
    from ouroboros.data.rgroups import expand_aliases

    try:
        expanded = expand_aliases(pred)
    except ValueError:
        return False
    std = standardize(labelled_smiles(expanded))
    return std.valid and std.smiles == gold.smiles


def audit_miss(pred: str | None, gold: str | Std) -> MissAudit:
    """Categorize one miss; raises ``ValueError`` if the gold does not standardize."""
    g = gold if isinstance(gold, Std) else standardize(gold)
    if not g.valid:
        raise ValueError(f"gold does not standardize ({g.reason})")
    p = standardize(pred)
    g_pseudo = has_pseudo_atoms(g.mol)
    p_pseudo = has_pseudo_atoms(p.mol)
    multi = "." in (Chem.MolToSmiles(g.mol) or "")
    n_sites = len(abbreviation_sites(g.mol))
    expands = bool(pred) and p_pseudo and not g_pseudo and _expanded_exact(pred, g)
    if not p.valid:
        cat = "invalid"
    elif g_pseudo:
        cat = "rgroup_in_gold"
    elif p_pseudo:
        cat = "abbreviation_in_pred"
    elif flat_smiles(p) == flat_smiles(g):
        cat = "stereo_only"
    elif error_confined_to_abbreviations(p, g):
        cat = "abbreviation_group_error"
    else:
        cat = "other_constitution"
    return MissAudit(cat, g_pseudo, p_pseudo, n_sites, expands, multi)


def audit_rows(rows: Iterable[dict]) -> list[dict]:
    """Audit ``{id, gold, pred, subset}`` rows; hits get ``category = "exact"``.

    Rows whose gold does not standardize get ``category = "gold_invalid"`` and are excluded
    from every share in ``summarize``."""
    out = []
    for r in rows:
        g = standardize(r.get("gold"))
        base = {"id": r.get("id"), "subset": r.get("subset") or "ALL"}
        if not g.valid:
            out.append({**base, "category": "gold_invalid"})
            continue
        p = standardize(r.get("pred"))
        n_tot = _n_stereo(g)
        if p.valid and p.smiles == g.smiles:
            out.append({**base, "category": "exact", "has_stereo": n_tot > 0,
                        "gold_abbreviation_sites": len(abbreviation_sites(g.mol)),
                        "gold_has_pseudo_atoms": has_pseudo_atoms(g.mol)})
            continue
        a = audit_miss(r.get("pred"), g)
        out.append({**base, **asdict(a), "has_stereo": n_tot > 0})
    return out


def _n_stereo(g: Std) -> int:
    from ouroboros.eval.metrics import stereo_element_counts

    return stereo_element_counts(g, g)[0]


def summarize(audited: Sequence[dict], subsets: Sequence[str] | None = None) -> dict:
    """Per-subset counts, category shares of misses and the R-group pool share."""
    keys = list(subsets) if subsets else sorted({r["subset"] for r in audited})
    out = {}
    for key in ["ALL", *[k for k in keys if k != "ALL"]]:
        rows = [r for r in audited if r["category"] != "gold_invalid"
                and (key == "ALL" or r["subset"] == key)]
        misses = [r for r in rows if r["category"] != "exact"]
        cats = Counter(r["category"] for r in misses)
        pool = [r for r in misses if r["category"] in RGROUP_CATEGORIES]
        out[key] = {
            "n": len(rows),
            "n_exact": len(rows) - len(misses),
            "n_misses": len(misses),
            "categories": {c: cats.get(c, 0) for c in CATEGORIES},
            "category_share_of_misses": {
                c: (cats.get(c, 0) / len(misses) if misses else float("nan"))
                for c in CATEGORIES
            },
            "rgroup_pool": len(pool),
            "rgroup_share_of_misses": len(pool) / len(misses) if misses else float("nan"),
            "expansion_recovers": sum(bool(r.get("expansion_recovers")) for r in misses),
            "gold_has_pseudo_atoms": sum(bool(r.get("gold_has_pseudo_atoms")) for r in rows),
            "gold_with_abbreviation_sites": sum(
                1 for r in rows if r.get("gold_abbreviation_sites", 0) > 0
            ),
        }
    return out


def stereo_error_pool(audited: Sequence[dict], subset: str = "ALL") -> dict:
    """Stereo-only misses among ``has_stereo`` golds: the ceiling of any stereo-only fix."""
    rows = [r for r in audited if r["category"] != "gold_invalid" and r.get("has_stereo")
            and (subset == "ALL" or r["subset"] == subset)]
    fails = [r for r in rows if r["category"] != "exact"]
    stereo_only = sum(r["category"] == "stereo_only" for r in fails)
    return {
        "n_has_stereo": len(rows),
        "n_exact": len(rows) - len(fails),
        "n_failures": len(fails),
        "n_stereo_only": stereo_only,
        "stereo_only_share_of_failures": stereo_only / len(fails) if fails else float("nan"),
        "max_gain_points": 100.0 * stereo_only / len(rows) if rows else float("nan"),
    }


def phase0_decision(
    summary: dict,
    subsets: Sequence[str] = ("ACS", "USPTO"),
    proceed_at: float = 0.15,
    success_at: float = 0.25,
) -> dict:
    """Apply the issue's Phase 0 gate to ``summarize`` output.

    ``kill`` when the R-group share is under ``proceed_at`` in every listed subset, or when
    decode-time expansion already recovers most (> 50%) of the R-group pool."""
    shares = {s: summary[s]["rgroup_share_of_misses"] for s in subsets if s in summary}
    pool = sum(summary[s]["rgroup_pool"] for s in shares)
    recovered = sum(summary[s]["expansion_recovers"] for s in shares)
    expansion_majority = pool > 0 and recovered / pool > 0.5
    proceed = bool(shares) and any(v >= proceed_at for v in shares.values())
    return {
        "subsets": list(shares),
        "rgroup_share_of_misses": shares,
        "proceed_threshold": proceed_at,
        "success_threshold": success_at,
        "expansion_recovered": recovered,
        "rgroup_pool": pool,
        "audit_success_bar_met": bool(shares) and all(v >= success_at for v in shares.values()),
        "decision": "proceed" if proceed and not expansion_majority else "kill",
    }


__all__ = [
    "AUDIT_ABBREVIATIONS",
    "CATEGORIES",
    "MissAudit",
    "RGROUP_CATEGORIES",
    "abbreviation_sites",
    "audit_miss",
    "audit_rows",
    "error_confined_to_abbreviations",
    "has_pseudo_atoms",
    "phase0_decision",
    "stereo_error_pool",
    "summarize",
]
