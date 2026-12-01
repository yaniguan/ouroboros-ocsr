"""Randomized property tests for bugs we fixed before.

Each test turns one fixed bug class into a rule that must always hold, then throws many
random and extreme inputs at the code. All randomness is seeded, so a failure message names
the seed and case index and can be replayed exactly.

Knobs (environment variables):
    STRESS_EXAMPLES  random cases per property (default 50; use 500 for a long local run)
    STRESS_SEED      base seed (default 20261201)

The bug catalog behind these tests is in docs/BUG_CLASSES.md.
"""

from __future__ import annotations

import os
import random
import re
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import Chem

from ouroboros.data.loader import (
    ResumableSampler,
    StereoOversampled,
    collate,
    has_stereo_label,
    rotate_batch,
    rotate_images,
)
from ouroboros.data.stereo import assign_random_stereo, defined_stereo
from ouroboros.decode.tokenizer import SPECIALS, SmilesTokenizer, tokenize
from ouroboros.encoder.stereo_head import SpatialStereoHead
from ouroboros.eval import smiles as S
from ouroboros.eval.metrics import score_pair
from ouroboros.eval.standardize import flat_smiles, leakage_key, standardize
from ouroboros.geometry.propagation import categorize, mirror_smiles
from ouroboros.geometry.splits import NAMES, assign_split
from ouroboros.labels import ISOTOPE_LABELS, normalize_labels
from ouroboros.model import OCSRModel

N_EXAMPLES = max(1, int(os.environ.get("STRESS_EXAMPLES", "50")))
BASE_SEED = int(os.environ.get("STRESS_SEED", "20261201"))

# Drug-like scaffolds with tetrahedral centres, E/Z bonds, rings, bridged rings, heteroatom
# stereocentres, charges, salts, and labelled pseudo-atoms (R groups).
POOL = [
    "CC(N)C(=O)O",
    "CC(O)CC(C)Cl",
    "OC(F)C(Cl)Br",
    "CC=CC(C)O",
    "FC=CC=CCl",
    "CC1CCC(O)CC1",
    "OC1CC2CCC1C2",
    "CC1(C)C2CCC1(C)C(=O)C2",
    "C1CC2CC1C=C2",
    "CS(=O)c1ccccc1",
    "CP(=O)(O)OCC",
    "C[N+](C)(CC)CCC",
    "NC(CS)C(=O)O",
    "CC(C)CC(NC(=O)C(Cc1ccccc1)NC(C)=O)C(=O)O",
    "OCC1OC(O)C(O)C(O)C1O",
    "CC(=O)OC1CCC2(C)C(CCC3C2CCC2(C)C(O)CCC32)C1",
    "C/C=C/C(=O)O",
    "ClC=CBr",
    "CC(Cl)=C(C)C(O)CN",
    "c1ccc2c(c1)CC(N)C2",
    "CC(O)c1ccncc1",
    "O=C(O)C1CCCN1",
    "CC(C)(C)OC(=O)NC(C)C(=O)O",
    "CN1CCC(O)(c2ccc(Cl)cc2)CC1",
    "CC(O)C(C)(O)C=CC",
    "[R1]c1ccc(CC(N)C(=O)O)cc1",
    "[R]CC(O)C[R2]",
    "[Ar]C(O)C=CC",
    "OC(c1ccccc1)C(=O)[OMe]",
    "CC(N)C(=O)O.[Na+].[Cl-]",
    "OC(=O)C(O)C(O)C(=O)O",
]


def cases(name, n=None):
    """Yield (label, rng) pairs seeded from BASE_SEED, the property name and the case index."""
    n = N_EXAMPLES if n is None else max(1, int(n))
    for i in range(n):
        seed = (BASE_SEED * 1_000_003 + zlib.crc32(name.encode()) + i) % (2**63)
        yield f"{name}[case={i} seed={seed}]", np.random.default_rng(seed)


def _public(smiles: str) -> str:
    """Turn internal [5xx*] isotope pseudo-atoms back into public bracket labels."""
    return re.sub(
        r"\[(\d+)\*\]",
        lambda m: f"[{ISOTOPE_LABELS[int(m[1])]}]" if int(m[1]) in ISOTOPE_LABELS else m[0],
        smiles,
    )


def random_molecule(rng):
    """A random pool molecule with random stereo, as an RDKit mol (labels kept as isotopes)."""
    from ouroboros.labels import parse_labelled

    smi = POOL[int(rng.integers(len(POOL)))]
    mol = parse_labelled(smi)
    assert mol is not None, smi
    stereo = assign_random_stereo(
        mol, random.Random(int(rng.integers(1 << 31))), tetrahedral=bool(rng.random() < 0.9)
    )
    for a in stereo.GetAtoms():  # assign_random_stereo round-trips through SMILES; restore labels
        if a.GetAtomicNum() == 0 and a.GetIsotope() in ISOTOPE_LABELS:
            a.SetProp("atomLabel", ISOTOPE_LABELS[a.GetIsotope()])
    return stereo


def random_writings(mol, rng, k=3):
    """k random (non-canonical) SMILES strings for the same molecule, with public labels."""
    out = Chem.MolToRandomSmilesVect(mol, k, randomSeed=int(rng.integers(1, 1 << 30)))
    return [_public(s) for s in out]


# ------------------------------------------------ tokenizer and stereo token weight (#147)


def test_tokenizer_round_trips_and_weights_every_chirality_token():
    """Bug class: stereo token weight only matched a bare '@', so 30 bracket tokens like
    [C@@H] were never weighted (PR #147 follow-up, commit 8d25689).

    Rule: tokenize() rebuilds the input exactly (no dropped characters); bracket atoms stay
    whole so '@' never appears as its own token for bracketed chirality; encode/decode
    round-trips; every vocabulary token that contains '@' or is '/' or '\\' gets the stereo
    weight, and no other token (or special token) does; weight 1.0 changes nothing.
    Inputs: random pool molecules with random stereo, random atom orderings (non-canonical
    SMILES), labelled R groups, charged and heteroatom stereocentres, weights 0.1-50.
    """
    for label, rng in cases("tokenizer_weights"):
        mols = [random_molecule(rng) for _ in range(int(rng.integers(1, 6)))]
        smiles = [w for m in mols for w in random_writings(m, rng, k=int(rng.integers(1, 4)))]
        tok = SmilesTokenizer.build(smiles)
        for s in smiles:
            toks = tokenize(s)
            assert "".join(toks) == normalize_labels(s), f"{label}: {s!r}"
            assert "@" not in toks and "@@" not in toks, f"{label}: bare chirality token in {s!r}"
            assert tok.decode(tok.encode(s)) == normalize_labels(s), f"{label}: {s!r}"
        weight = float(rng.uniform(0.1, 50.0))
        stub = SimpleNamespace(tokenizer=tok, is_stereo_token=OCSRModel.is_stereo_token)
        w = OCSRModel._vocab_token_weights(stub, weight, torch.device("cpu"))
        for t, x in zip(tok.itos, w.tolist(), strict=True):
            want = (t in ("/", "\\") or "@" in t) and t not in SPECIALS
            assert (x == pytest.approx(weight)) if want else (x == 1.0), (
                f"{label}: token {t!r} weight {x}"
            )
        assert torch.all(OCSRModel._vocab_token_weights(stub, 1.0, torch.device("cpu")) == 1.0), (
            label
        )


def test_tokenizer_never_silently_drops_characters_from_garbage():
    """Bug class: malformed SMILES silently tokenized with characters lost (tokenizer audit, #115).

    Rule: for any string, tokenize() either raises ValueError or returns tokens whose
    concatenation equals the label-normalized input; decode() of arbitrary ids (out of range,
    negative, specials) never crashes and stops at <eos>.
    Inputs: random strings over SMILES characters, unbalanced brackets, unicode, whitespace,
    digits and '%nn' ring labels; random id lists including -5 and len(vocab) + 10.
    """
    alphabet = list("CNOSPFIBrclnos()[]=#@+-/\\.%0123456789*$:~?> \t") + [
        "\u00e9",
        "\u2192",
        "[C@@H]",
        "[R1]",
        "Cl",
        "Br",
    ]
    tok = SmilesTokenizer.build(["C[C@@H](N)C(=O)O", "F/C=C/F", "c1ccccc1"])
    for label, rng in cases("tokenizer_garbage", n=N_EXAMPLES * 4):
        s = "".join(str(rng.choice(alphabet)) for _ in range(int(rng.integers(0, 40))))
        try:
            toks = tokenize(s)
        except ValueError:
            continue
        assert "".join(toks) == normalize_labels(s), f"{label}: {s!r} -> {toks}"
        ids = [int(x) for x in rng.integers(-5, len(tok) + 10, size=int(rng.integers(0, 30)))]
        out = tok.decode(ids)
        if tok.eos_id in ids:
            assert out == tok.decode(ids[: ids.index(tok.eos_id)]), label


# ------------------------------------------------ scoring and leakage keys (#143, cee33cd, #23)


def test_scoring_is_invariant_to_how_a_molecule_is_written():
    """Bug class: scoring and leakage keys depending on atom order or salts (#115, #143).

    Rule: for any molecule, every random SMILES writing has the same standardized SMILES,
    exact match and InChIKey match against the canonical form are True, Tanimoto is 1, and
    adding a counter-ion or water does not change the standardized SMILES.
    Inputs: random pool molecules with random stereo, 3 random atom orders each, labelled
    pseudo-atoms, and appended '.O', '.[Na+]', '.Cl' fragments.
    """
    for label, rng in cases("scoring_writings"):
        mol = random_molecule(rng)
        canon = _public(Chem.MolToSmiles(mol))
        ref = standardize(canon)
        assert ref.valid, f"{label}: {canon}"
        for w in random_writings(mol, rng):
            sw = standardize(w)
            assert sw.smiles == ref.smiles, f"{label}: {w} -> {sw.smiles} vs {ref.smiles}"
            assert S.exact_match(w, canon) and S.exact_match(canon, w), label
            ps = score_pair(w, canon)
            assert ps.exact and ps.valid, label
            if leakage_key(ref) and not leakage_key(ref).startswith("L"):
                assert ps.inchikey, label
            assert leakage_key(sw) == leakage_key(ref), label
        if mol.GetNumHeavyAtoms() >= 4 and "." not in canon:
            salted = canon + str(rng.choice([".O", ".[Na+]", ".Cl"]))
            assert standardize(salted).smiles == ref.smiles, f"{label}: salt changed {salted}"


def test_leakage_key_prefix_ignores_stereo_and_full_key_keeps_it():
    """Bug class: stereoisomers slipping past the leakage gate, or labelled molecules getting
    a stereo-dependent connectivity key (commit cee33cd, issue #143).

    Rule: two stereoisomers of the same constitution share leakage_key[:14] and the same
    flat (stereo-free) SMILES; a different full key always means different standardized
    SMILES, and different SMILES give a different key except for the documented InChI
    mobile-H case on P/S acids; the key has the InChIKey shape (14-10-1 chars) for real atoms.
    Inputs: pairs of independent random stereo assignments of the same pool molecule, with
    and without labelled pseudo-atoms.
    """
    for label, rng in cases("leakage_key_stereo"):
        idx = int(rng.integers(len(POOL)))
        sub = np.random.default_rng(int(rng.integers(1 << 31)))
        a = b = None
        for _ in range(4):  # try to get two different stereoisomers
            sub_a = np.random.default_rng(int(sub.integers(1 << 31)))
            sub_b = np.random.default_rng(int(sub.integers(1 << 31)))
            sub_a.integers(len(POOL)), sub_b.integers(len(POOL))
            ma = _with_pool_index(idx, sub_a)
            mb = _with_pool_index(idx, sub_b)
            a, b = (
                standardize(_public(Chem.MolToSmiles(ma))),
                standardize(_public(Chem.MolToSmiles(mb))),
            )
            if a.smiles != b.smiles:
                break
        assert a.valid and b.valid, label
        ka, kb = leakage_key(a), leakage_key(b)
        assert ka[:14] == kb[:14], f"{label}: {a.smiles} {b.smiles} {ka} {kb}"
        assert flat_smiles(a) == flat_smiles(b), label
        if ka != kb:
            assert a.smiles != b.smiles, f"{label}: {a.smiles} {b.smiles} {ka} {kb}"
        elif a.smiles != b.smiles:
            # Known finding: RDKit keeps a tetrahedral tag on P/S acids with an OH
            # (e.g. CCO[P@](C)(=O)O)
            # while standard InChI treats that H as mobile and drops the centre. Exact match then
            # calls the two forms different but the InChIKey calls them equal. Allow only that case.
            assert _has_mobile_h_stereo(a.mol), f"{label}: {a.smiles} {b.smiles} share key {ka}"
        assert len(ka) == 27 and ka[14] == "-", label
        if not ka.startswith(
            "L"
        ):  # labelled molecules use an 'L' digest key with the same 14-char prefix rule
            assert ka[25] == "-", label


def _has_mobile_h_stereo(mol) -> bool:
    """True if a P or S stereocentre carries both =O and -OH (InChI mobile-H, not a real centre)."""
    for atom in mol.GetAtoms():
        if (
            atom.GetSymbol() not in ("P", "S")
            or atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED
        ):
            continue
        nbrs = [(b.GetBondType(), b.GetOtherAtom(atom)) for b in atom.GetBonds()]
        has_oxo = any(bt == Chem.BondType.DOUBLE and o.GetSymbol() == "O" for bt, o in nbrs)
        has_oh = any(
            bt == Chem.BondType.SINGLE and o.GetSymbol() == "O" and o.GetTotalNumHs() > 0
            for bt, o in nbrs
        )
        if has_oxo and has_oh:
            return True
    return False


def _with_pool_index(idx, rng):
    from ouroboros.labels import parse_labelled

    mol = parse_labelled(POOL[idx])
    out = assign_random_stereo(mol, random.Random(int(rng.integers(1 << 31))), tetrahedral=True)
    for a in out.GetAtoms():
        if a.GetAtomicNum() == 0 and a.GetIsotope() in ISOTOPE_LABELS:
            a.SetProp("atomLabel", ISOTOPE_LABELS[a.GetIsotope()])
    return out


def test_split_assignment_keeps_stereoisomers_and_writings_together():
    """Bug class: train/test leakage through stereoisomers or different SMILES writings
    (PR #23 connectivity groups, issue #143 leakage checks).

    Rule: assign_split depends only on the stereo-free constitution and the seed: every
    stereoisomer, random writing and salt form of a molecule lands in the same split; the
    result is one of train/val/test; bad fractions (wrong count, negative, NaN, not summing
    to 1) raise ValueError; molecules made only of pseudo-atoms raise ValueError.
    Inputs: random pool molecules, random stereo, random writings, random seeds 0-10^6,
    random valid fractions and random invalid fraction tuples.
    """
    for label, rng in cases("split_assignment"):
        mol = random_molecule(rng)
        seed = int(rng.integers(0, 10**6))
        f = rng.dirichlet([1.0, 1.0, 1.0])
        fr = (float(f[0]), float(f[1]), 1.0 - float(f[0]) - float(f[1]))
        canon = _public(Chem.MolToSmiles(mol))
        std = standardize(canon)
        if any(a.GetAtomicNum() == 0 for a in std.mol.GetAtoms()):
            with pytest.raises(ValueError):
                assign_split(canon, fr, seed)
            continue
        want = assign_split(canon, fr, seed)
        assert want in NAMES, label
        flat = Chem.Mol(mol)
        Chem.RemoveStereochemistry(flat)
        others = random_writings(mol, rng, 2) + [Chem.MolToSmiles(flat)]
        other_iso = assign_random_stereo(flat, random.Random(int(rng.integers(1 << 31))), True)
        others.append(Chem.MolToSmiles(other_iso))
        for s in others:
            assert assign_split(s, fr, seed) == want, f"{label}: {s} moved split"
        bad = [
            (0.5, 0.5),
            (0.8, 0.3, -0.1),
            (float("nan"), 0.5, 0.5),
            (0.5, 0.2, 0.2),
            (0.4, 0.3, 0.2, 0.1),
        ]
        with pytest.raises(ValueError):
            assign_split(canon, bad[int(rng.integers(len(bad)))], seed)


def test_mirror_is_an_involution_and_categorize_is_consistent():
    """Bug class: mirror/categorize breaking on pseudo-atoms or mixing up stereo classes
    (commit cee33cd, issue #137 mirror pairs).

    Rule: mirror(mirror(s)) equals the canonical form; categorize(s, s) is 'correct' for any
    writing; categorize(mirror(s), s) is 'enantiomer' when the mirror differs and 'correct'
    when it does not; dropping all stereo gives 'correct' or a stereo class, never
    'constitutional'; an unparsable prediction is 'invalid'; empty input raises ValueError.
    Inputs: random pool molecules with random tetrahedral and E/Z stereo, labelled R groups,
    random writings, and garbage predictions.
    """
    for label, rng in cases("mirror_categorize"):
        mol = random_molecule(rng)
        canon = standardize(_public(Chem.MolToSmiles(mol))).smiles
        mir = mirror_smiles(canon)
        assert standardize(mirror_smiles(mir)).smiles == canon, f"{label}: {canon}"
        for w in random_writings(mol, rng, 2):
            assert categorize(w, canon) == "correct", f"{label}: {w}"
        cat = categorize(mir, canon)
        assert cat == ("correct" if standardize(mir).smiles == canon else "enantiomer"), (
            f"{label}: {canon} {mir} {cat}"
        )
        flat = Chem.Mol(standardize(canon).mol)
        Chem.RemoveStereochemistry(flat)
        assert categorize(_public(Chem.MolToSmiles(flat)), canon) in (
            "correct",
            "diastereomer",
            "enantiomer",
        ), label
        assert (
            categorize(str(rng.choice(["C1CC", "((", "[Xx]", "C(C)(C)(C)(C)C"])), canon)
            == "invalid"
        ), label
        with pytest.raises(ValueError):
            mirror_smiles("")


def test_has_stereo_label_agrees_with_rdkit():
    """Bug class: stereo subsets and oversampling picking the wrong rows (#57/#63/#68, #142).

    Rule: for canonical label SMILES, has_stereo_label() is True exactly when RDKit sees at
    least one defined tetrahedral centre or E/Z bond; StereoOversampled lists every stereo
    row `factor` times and every other row once; factor < 1 raises ValueError.
    Inputs: random pool molecules with stereo on or off, random factors 1-6, random
    stereo/non-stereo row mixes from 0 to 40 rows.
    """
    for label, rng in cases("has_stereo"):
        mol = random_molecule(rng)
        if rng.random() < 0.3:
            Chem.RemoveStereochemistry(mol)
        smi = Chem.MolToSmiles(mol)
        assert has_stereo_label(smi) == (sum(defined_stereo(mol)) > 0), f"{label}: {smi}"
        rows = [
            str(rng.choice(["C[C@H](N)O", "F/C=C/F", "CCO", "c1ccccc1"]))
            for _ in range(int(rng.integers(0, 41)))
        ]
        base_obj = type(
            "Base",
            (),
            {
                "__len__": lambda self, r=rows: len(r),
                "meta": lambda self, i, r=rows: {"smiles": r[i]},
                "__getitem__": lambda self, i, r=rows: r[i],
                "identity": lambda self: {},
            },
        )()
        factor = int(rng.integers(1, 7))
        over = StereoOversampled(base_obj, factor)
        n_st = sum(has_stereo_label(r) for r in rows)
        assert len(over) == len(rows) + n_st * (factor - 1) and over.n_stereo == n_st, label
        counts = {}
        for i in range(len(over)):
            counts[over.index[i]] = counts.get(over.index[i], 0) + 1
        for i, r in enumerate(rows):
            assert counts.get(i, 0) == (factor if has_stereo_label(r) else 1), label
        with pytest.raises(ValueError):
            StereoOversampled(base_obj, int(rng.integers(-3, 1)))


# ---------------------------------------------------------------- rotation (#144, #138, cee33cd)


def test_rotate_images_matches_rot90_exactly_at_quarter_turns():
    """Bug class: rotation conventions drifting between exact and interpolated paths, and CPU
    fp16 rotation errors (#144 fp32 rot90 checks, #138 rot4 TTA, commit cee33cd).

    Rule: for any angle that is a multiple of 90 deg (negative, > 360) rotate_images is
    exactly torch.rot90 and keeps the dtype; an odd quarter turn of a non-square batch raises
    a clear ValueError instead of an opaque tensor-size error; four quarter turns
    are the identity; the batched bilinear rotate_batch agrees with rotate_images at non-quarter
    angles near the centre of the image.
    Inputs: random image batches 1-4 x 1-3 x (8-40) x (8-40) (square and non-square), fp32 and
    fp16, angles k*90 for k in [-8, 8], and random angles in (-720, 720).
    """
    for label, rng in cases("rotate_images"):
        b, c = int(rng.integers(1, 5)), int(rng.integers(1, 4))
        h = int(rng.integers(8, 41))
        w = h if rng.random() < 0.7 else int(rng.integers(8, 41))
        dtype = torch.float16 if rng.random() < 0.3 else torch.float32
        x = torch.as_tensor(rng.random((b, c, h, w)), dtype=torch.float32).to(dtype)
        ks = rng.integers(-8, 9, size=b)
        if h != w and (ks % 2 == 1).any():
            # found by this test: this used to fail with an opaque tensor-size RuntimeError
            with pytest.raises(ValueError, match="non-square"):
                rotate_images(x, torch.as_tensor(ks * 90.0, dtype=torch.float64))
            ks = ks - (ks % 2)
        out = rotate_images(x, torch.as_tensor(ks * 90.0, dtype=torch.float64))
        assert out.dtype == dtype, label
        for i in range(b):
            if h == w or ks[i] % 2 == 0:
                assert torch.equal(out[i], torch.rot90(x[i], int(ks[i]) % 4, dims=(-2, -1))), (
                    f"{label} k={ks[i]}"
                )
        if h == w:
            y = x
            for _ in range(4):
                y = rotate_images(y, torch.full((b,), 90.0))
            assert torch.equal(y, x), label
            ang = torch.as_tensor(rng.uniform(-720, 720, size=b), dtype=torch.float32)
            a1 = rotate_images(x.float(), ang)
            a2 = rotate_batch(x.float(), ang)
            yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            centre = ((xx + 0.5 - w / 2) ** 2 + (yy + 0.5 - h / 2) ** 2) < (0.3 * h) ** 2
            assert (a1 - a2)[..., centre].abs().max() < 1e-4, (
                f"{label}: rotate_batch convention differs"
            )


def test_resumable_sampler_resume_equals_uninterrupted_stream():
    """Bug class: resume replaying or skipping samples (commit 0e54446, real fine-tune resume).

    Rule: a sampler resumed with set_position(p) yields exactly the same indices as an
    uninterrupted sampler after p samples, across epoch boundaries; each epoch is a
    permutation of range(n).
    Inputs: n from 1 to 200, random seeds, positions from 0 to 5 epochs, shuffle on/off.
    """
    for label, rng in cases("resumable_sampler"):
        n, seed = int(rng.integers(1, 201)), int(rng.integers(0, 10**6))
        shuffle = bool(rng.random() < 0.8)
        p = int(rng.integers(0, 5 * n + 1))
        k = int(rng.integers(1, 2 * n + 2))
        full = ResumableSampler(n, seed, shuffle)
        it = iter(full)
        stream = [next(it) for _ in range(p + k)]
        res = ResumableSampler(n, seed, shuffle)
        res.set_position(p)
        it2 = iter(res)
        assert [next(it2) for _ in range(k)] == stream[p:], label
        if len(stream) >= n:
            assert sorted(stream[:n]) == list(range(n)), label


def test_collate_pads_without_touching_real_tokens():
    """Bug class: padding corrupting targets or CIP labels (#142 Trainer wiring, PR #152).

    Rule: collate keeps every sequence as a prefix of its padded row, fills the rest with
    pad_id (ids) or -100 (CIP targets), and stacks stereo targets with a bool validity mask.
    Inputs: batches of 1-8 rows with lengths 1-60, random pad ids 0-5, random stereo_valid.
    """
    for label, rng in cases("collate"):
        b, pad = int(rng.integers(1, 9)), int(rng.integers(0, 6))
        rows = []
        for i in range(b):
            n = int(rng.integers(1, 61))
            rows.append(
                {
                    "image": torch.zeros(1, 4, 4),
                    "smiles": "C",
                    "index": i,
                    "ids": torch.as_tensor(rng.integers(6, 50, size=n)),
                    "cip_targets": torch.as_tensor(rng.integers(0, 3, size=n)),
                    "stereo_targets": torch.as_tensor(rng.random((4, 4, 4)), dtype=torch.float32),
                    "stereo_valid": bool(rng.random() < 0.5),
                }
            )
        out = collate(rows, pad_id=pad)
        for i, r in enumerate(rows):
            n = len(r["ids"])
            assert torch.equal(out["ids"][i, :n], r["ids"]) and torch.all(
                out["ids"][i, n:] == pad
            ), label
            assert torch.equal(out["cip_targets"][i, :n], r["cip_targets"]) and torch.all(
                out["cip_targets"][i, n:] == -100
            ), label
            assert bool(out["stereo_valid"][i]) == r["stereo_valid"], label
        assert out["stereo_valid"].dtype == torch.bool and out["stereo_targets"].shape == (
            b,
            4,
            4,
            4,
        ), label


# ---------------------------------------------------------------- stereo head (#142, #144, PR #150)


def test_stereo_head_is_c4_equivariant_and_gets_gradient_from_targets():
    """Bug class: stereo head trained with no target signal (issue #142) and a false C4
    claim (issue #144).

    Rule: for any weights, also after random optimizer steps, head(rot90(x)) equals
    rot90(head(x)); with any target heatmap that has a positive pixel the loss is finite and
    > 0 and every head parameter gets a nonzero gradient; the loss is finite for extreme
    logits and targets outside [0, 1] are clipped; a zero-initialized feedback branch
    outputs exactly zero memory.
    Inputs: random d_model / hidden / orbit sizes, grids 3x3 to 12x12, inputs scaled 1e-3 to
    1e3, targets with 1 to all pixels on, targets in [-1, 2], 0-3 SGD steps with random lr.
    """
    for label, rng in cases("stereo_head", n=max(4, N_EXAMPLES // 5)):
        torch.manual_seed(int(rng.integers(1 << 31)))
        orbit = int(rng.choice([1, 2, 4]))
        d_model = orbit * int(rng.integers(1, 9))
        hidden = int(rng.integers(2, 17))
        fb = int(rng.integers(1, 9)) if rng.random() < 0.5 else None
        head = SpatialStereoHead(
            d_model,
            hidden=hidden,
            pos_weight=float(rng.uniform(1, 20)),
            orbit_size=orbit,
            feedback_dim=fb,
        )
        g = int(rng.integers(3, 13))
        b = int(rng.integers(1, 4))
        x = torch.as_tensor(
            rng.normal(size=(b, d_model, g, g)) * 10.0 ** rng.uniform(-3, 3), dtype=torch.float32
        )
        opt = torch.optim.SGD(head.parameters(), lr=float(10.0 ** rng.uniform(-4, -1)))
        for _ in range(int(rng.integers(0, 4))):
            opt.zero_grad()
            head.loss(x, torch.as_tensor(rng.random((b, 4, g, g)), dtype=torch.float32)).backward()
            opt.step()
        with torch.no_grad():
            k = int(rng.integers(1, 4))
            lhs = head(torch.rot90(x, k, dims=(-2, -1)))
            rhs = torch.rot90(head(x), k, dims=(-2, -1))
            scale = float(rhs.abs().max()) + 1.0
            assert (lhs - rhs).abs().max() <= 1e-5 * scale, (
                f"{label}: C4 error {(lhs - rhs).abs().max()}"
            )
        tgt = torch.zeros(b, 4, g, g)
        n_on = int(rng.integers(1, b * 4 * g * g + 1))
        flat = tgt.view(-1)
        flat[torch.as_tensor(rng.choice(flat.numel(), size=n_on, replace=False))] = torch.as_tensor(
            rng.uniform(0.05, 2.0, size=n_on), dtype=torch.float32
        )
        if rng.random() < 0.3:
            flat[torch.as_tensor(rng.choice(flat.numel(), size=1))] = -1.0
        head.zero_grad(set_to_none=True)
        loss = head.loss(x, tgt)
        assert torch.isfinite(loss) and float(loss) > 0, f"{label}: loss {loss}"
        loss.backward()
        for name, p in head.net.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (
                f"{label}: {name} has no finite grad"
            )
        assert (
            float(head.net[-1].weight.grad.abs().max()) > 0
            or float(head.net[-1].bias.grad.abs().max()) > 0
        ), label
        extreme = torch.full((b, 4, g, g), float(rng.choice([-1e4, 1e4])))
        assert torch.isfinite(head.loss_from_logits(extreme, tgt)), label
        if fb:
            fresh = SpatialStereoHead(d_model, hidden=hidden, orbit_size=orbit, feedback_dim=fb)
            _, mem = fresh.forward_with_memory(x)
            assert mem.shape == (b, g * g, fb) and torch.count_nonzero(mem) == 0, label


def test_safe_name_never_allows_path_traversal():
    """Bug class: dot-segment and path traversal in manifest names (commit cee33cd, hf_manifest).

    Rule: _safe_name() output is never empty, only uses [A-Za-z0-9._-], never starts or ends
    with '.', and is never '.' or '..'.
    Inputs: random strings mixing '../', '/', '\\', NUL, unicode, spaces and dots, up to 60
    characters, including only dots and only separators.
    """
    from ouroboros.data.hf_manifest import _safe_name

    parts = [
        "..",
        ".",
        "/",
        "\\",
        "\x00",
        " ",
        "\u00e9",
        "\u202e",
        "a",
        "B",
        "9",
        "_",
        "-",
        "../",
        "~",
        ":",
        "*",
    ]
    for label, rng in cases("safe_name", n=N_EXAMPLES * 4):
        s = "".join(str(rng.choice(parts)) for _ in range(int(rng.integers(0, 30))))
        out = _safe_name(s)
        assert out and re.fullmatch(r"[A-Za-z0-9._-]+", out), f"{label}: {s!r} -> {out!r}"
        assert not out.startswith(".") and not out.endswith(".") and out not in (".", ".."), (
            f"{label}: {out!r}"
        )


def test_compose_splits_are_disjoint_and_respect_exclusions(tiny_dataset, tmp_path):
    """Bug class: train/val/test leakage and excluded eval molecules entering training
    (Am1-A leakage control, commit 1999173 connectivity gate, #143).

    Rule: for any exclusion set and split sizes, no InChIKey connectivity block appears in two
    splits, no excluded block appears anywhere, every row's stereo-assigned SMILES has the
    same connectivity block as its key14, and split_of() never depends on the seed. When a
    split's pool is too small, compose raises 'ran out of ...' instead of borrowing rows.
    Inputs: the tiny synthetic pool with random exclusion subsets (0-30 %), random split sizes,
    random seeds, and random val/test fractions.
    """
    from ouroboros.data import build

    root, _ = tiny_dataset
    pool = build.read_pool(root / "pool.tsv.gz")
    keys = sorted({r["key14"] for r in pool})
    for label, rng in cases("compose_splits", n=max(2, N_EXAMPLES // 10)):
        excl = frozenset(k for k in keys if rng.random() < rng.uniform(0, 0.3))
        cfg = build.ComposeConfig(
            stereo_fraction=float(rng.uniform(0, 1)),
            sizes={
                "train": int(rng.integers(1, 60)),
                "val": int(rng.integers(0, 15)),
                "test": int(rng.integers(0, 15)),
            },
            val_frac=float(rng.uniform(0.05, 0.3)),
            test_frac=float(rng.uniform(0.05, 0.3)),
            seed=int(rng.integers(0, 1000)),
            exclude_key14=excl,
        )
        out = tmp_path / f"m{label.split('seed=')[1].rstrip(']')}"
        try:
            build.compose(pool, cfg, out)
        except (
            RuntimeError
        ) as exc:  # a too-small pool must fail loudly, never borrow rows from another split
            assert "ran out of" in str(exc), f"{label}: {exc}"
            continue
        seen = {}
        for split in build.SPLITS:
            path = out / f"{split}.tsv"
            if not path.exists():
                continue
            for r in build.read_manifest(path):
                assert r["key14"] not in excl, f"{label}: excluded key in {split}"
                assert seen.setdefault(r["key14"], split) == split, f"{label}: key in two splits"
                lk = leakage_key(standardize(r["smiles"]))
                assert lk is not None and lk[:14] == r["key14"], (
                    f"{label}: key14 mismatch for {r['smiles']}"
                )
        other = build.ComposeConfig(
            val_frac=cfg.val_frac, test_frac=cfg.test_frac, seed=cfg.seed + 1
        )
        for k in keys[:50]:
            assert build.split_of(k, cfg) == build.split_of(k, other), label
