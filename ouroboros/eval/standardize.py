"""Standardization used for ALL scoring (predictions and references alike).

Intended to match the protocol of arXiv:2608.09100 ("Real Data Closes Synthetic-to-Real Gap in
OCSR"). Rule comparison against published paper details (exact RDKit calls are not specified in
the paper summary):

====================================================================  ==========================
Rule                                                                   Status vs. paper
====================================================================  ==========================
Parse with RDKit; canonicalize with RDKit                              confirmed (snippet)
Salts/solvates reduced to the neutral largest fragment                 confirmed (snippet)
  implemented as ``rdMolStandardize.ChargeParent`` (RDKit: "the        exact RDKit call UNVERIFIED
  uncharged version of the largest fragment"; includes RDKit Cleanup,
  i.e. functional-group normalization)
Exact match = equality of canonical SMILES with full stereochemistry   confirmed (snippet)
Identity cross-check via stereo-preserving (standard) InChIKey         confirmed (snippet)
Validity = fraction of outputs RDKit can parse                         confirmed (snippet)
Empty / zero-atom output counts as invalid                             UNVERIFIED (our choice)
No tautomer canonicalization                                           UNVERIFIED (our choice)
====================================================================  ==========================

Per-sample parity with ``arXiv:2608.09100``'s unreleased scoring script remains unverified, so
``PARITY_VERIFIED`` stays ``False`` for ``arXiv:2608.09100`` tables and carries ``PARITY_FOOTNOTE``.
By contrast, per-sample parity against MolScribe's public ``SmilesEvaluator`` (``arXiv:2205.14311``,
``thomas0809/MolScribe``) has been verified directly in ``ouroboros.eval.molscribe_parity``
(``300/300 = 100.0%`` on ``frozen-test-v2``, ``290/298 = 97.3%`` on MolScribe ``subset100`` with
every rule difference documented in ``benchmarks/external-molscribe/parity_audit.json``).
"""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from ouroboros.labels import labelled_smiles, parse_labelled

RDLogger.DisableLog("rdApp.*")

PARITY_VERIFIED = False
PARITY_FOOTNOTE = "Scoring parity with arXiv:2608.09100 is unverified."


@dataclass(frozen=True)
class Std:
    """A standardized molecule, or the reason it could not be produced."""

    mol: Chem.Mol | None
    smiles: str | None  # canonical isomeric SMILES of the standardized molecule
    reason: str  # "ok" | "empty" | "unparsable" | "standardize_failed"

    @property
    def valid(self) -> bool:
        return self.mol is not None


def parse(smiles: str | None) -> Chem.Mol | None:
    """RDKit parse; empty strings and zero-atom molecules count as unparsable."""
    if smiles is None or not smiles.strip():
        return None
    mol = parse_labelled(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return mol


def standardize(smiles: str | None) -> Std:
    if smiles is None or not smiles.strip():
        return Std(None, None, "empty")
    mol = parse(smiles)
    if mol is None:
        return Std(None, None, "unparsable")
    try:
        parent = rdMolStandardize.ChargeParent(mol)
        Chem.SanitizeMol(parent)
    except Exception:  # noqa: BLE001 - RDKit raises assorted errors
        return Std(None, None, "standardize_failed")
    if parent is None or parent.GetNumAtoms() == 0:
        return Std(None, None, "standardize_failed")
    return Std(parent, labelled_smiles(parent), "ok")


def standard_inchikey(std: Std) -> str | None:
    """Standard InChIKey of a standardized molecule (keeps tetrahedral and E/Z stereo layers)."""
    if not std.valid or any(a.GetAtomicNum() == 0 for a in std.mol.GetAtoms()):
        return None
    key = Chem.MolToInchiKey(std.mol)
    return key or None


def flat_smiles(std: Std) -> str | None:
    """Canonical SMILES with all stereo removed (constitution only)."""
    if not std.valid:
        return None
    m = Chem.Mol(std.mol)
    Chem.RemoveStereochemistry(m)
    return labelled_smiles(m)


def leakage_key(std: Std) -> str | None:
    """Standard InChIKey, or a namespaced canonical-label digest for pseudo-atoms.

    This fallback is only for dataset overlap detection, never an InChI metric.
    For labelled molecules, ``key[:14]`` hashes the stereo-free constitution (matching
    the 14-character connectivity prefix rule of InChIKey), while the full 27-character
    key appends the stereo-specific digest so exact stereoisomers stay distinguishable.
    """
    if not std.valid:
        return None
    if any(a.GetAtomicNum() == 0 for a in std.mol.GetAtoms()):
        import hashlib

        flat_h = hashlib.sha256((flat_smiles(std) or "").encode()).hexdigest()[:13]
        iso_h = hashlib.sha256((std.smiles or "").encode()).hexdigest()[:12]
        return f"L{flat_h}-{iso_h}"
    return standard_inchikey(std)
