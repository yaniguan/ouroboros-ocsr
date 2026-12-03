"""Metric functions against hand-built prediction/reference pairs."""

import math

import pytest
from rdkit import Chem

from ouroboros.eval.metrics import aggregate, bootstrap_ci, score_pair
from ouroboros.eval.standardize import standardize


def _enantiomer(smi: str) -> str:
    return smi.replace("@@", "\0").replace("@", "@@").replace("\0", "@")


def test_identity_and_reordering():
    s = score_pair("OCC", "CCO")
    assert s.valid and s.exact and s.exact_flat and s.inchikey and s.tanimoto == 1.0
    assert (s.stereo_total, s.stereo_correct) == (0, 0)


def test_salt_and_charge_standardization():
    assert score_pair("CC(=O)[O-].[Na+]", "CC(=O)O").exact
    assert score_pair("C[C@H](N)C(=O)O.Cl", "C[C@H](N)C(=O)O").exact
    assert score_pair("O.O.CCCCN", "CCCCN").exact  # solvate
    assert score_pair("CN(=O)=O", "C[N+](=O)[O-]").exact  # nitro normalization
    assert standardize("[Na+].[Cl-]").smiles == "Cl"


def test_enantiomer():
    ref = "C[C@H](N)C(=O)O"
    s = score_pair(_enantiomer(ref), ref)
    assert s.valid and not s.exact and s.exact_flat and not s.inchikey
    assert s.tanimoto == 1.0  # Morgan FP without chirality
    assert (s.stereo_total, s.stereo_correct) == (1, 0)


def test_missing_stereo():
    s = score_pair("CC(N)C(=O)O", "C[C@H](N)C(=O)O")
    assert not s.exact and s.exact_flat and (s.stereo_total, s.stereo_correct) == (1, 0)


def test_one_of_two_centres_wrong():
    ref = "C[C@@H](O)[C@@H](C)Cl"
    s = score_pair("C[C@H](O)[C@@H](C)Cl", ref)
    assert not s.exact and s.exact_flat and (s.stereo_total, s.stereo_correct) == (2, 1)


def test_double_bond_stereo():
    ref = "C/C=C/CC"
    same = score_pair("CC/C=C/C", ref)
    assert same.exact and same.stereo_correct == 1
    s = score_pair("C/C=C\\CC", ref)
    assert not s.exact and s.exact_flat and (s.stereo_total, s.stereo_correct) == (1, 0)


def test_ring_cis_trans_mismatch():
    s = score_pair("C[C@H]1CC[C@H](C)CC1", "C[C@H]1CC[C@@H](C)CC1")
    assert not s.exact and s.exact_flat and s.stereo_total == 2 and s.stereo_correct < 2
    s = score_pair("C[C@@H]1CC[C@H](C)CC1", "C[C@H]1CC[C@@H](C)CC1")  # same molecule
    assert s.exact and s.stereo_correct == 2


@pytest.mark.parametrize(
    "ref",
    [
        "C[C@H](N)C(=O)O",
        "C/C=C/[C@@H](Cl)[C@H](O)c1ccccc1",
        "O[C@H]1C[C@@H](O)C1",
        "C[C@@H]1CCCC[C@H]1N",
        "F/C=C/C=C\\C[C@](C)(Br)Cl",
        "N[C@@H]1C[C@H]2CC[C@@H]1C2",
    ],
)
def test_random_smiles_orderings(ref):
    mol = Chem.MolFromSmiles(ref)
    n_tet = sum(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms())
    for variant in Chem.MolToRandomSmilesVect(mol, 10, randomSeed=0):
        s = score_pair(variant, ref)
        assert s.exact and s.stereo_correct == s.stereo_total > 0, variant
        # the mirror image keeps every E/Z bond and inverts every tetrahedral centre
        ent = score_pair(_enantiomer(variant), ref)
        if Chem.CanonSmiles(_enantiomer(ref)) == Chem.CanonSmiles(ref):  # achiral (meso/cis)
            assert ent.exact and ent.stereo_correct == ent.stereo_total
        else:
            assert not ent.exact
            assert ent.stereo_correct == ent.stereo_total - n_tet, variant


def test_invalid_and_empty():
    for bad in ["C1CC(", "", "   ", None, "Xx"]:
        s = score_pair(bad, "C[C@H](N)C(=O)O")
        assert not s.valid and not s.exact and not s.inchikey and s.tanimoto == 0.0
        assert (s.stereo_total, s.stereo_correct) == (1, 0)
    with pytest.raises(ValueError):
        score_pair("CCO", "C1CC(")


def test_constitutional_error_and_tautomer_inchikey():
    s = score_pair("CCN", "CCO")
    assert s.valid and not s.exact and not s.exact_flat and s.tanimoto < 1.0
    t = score_pair("Oc1ccccn1", "O=c1cccc[nH]1")  # tautomers: SMILES differ, std InChIKey equal
    assert not t.exact and t.inchikey


def test_aggregate_and_bootstrap():
    ref = "C[C@@H](O)[C@@H](C)Cl"
    scores = [
        score_pair(ref, ref),  # exact, 2/2
        score_pair("C[C@H](O)[C@@H](C)Cl", ref),  # 1/2
        score_pair("CCO", "CCO"),  # exact, no stereo
        score_pair("C1CC(", "CCO"),  # invalid
    ]
    agg = aggregate(scores)
    assert agg["n"] == 4
    assert agg["exact"] == 0.5 and agg["invalid_rate"] == 0.25
    assert agg["tanimoto_1"] == 0.75  # the one-centre-wrong prediction keeps Tanimoto 1.0
    assert agg["stereo_elem_acc_strict"] == 3 / 4
    assert agg["stereo_elem_acc_given_flat"] == 3 / 4
    assert agg["n_with_stereo"] == 2 and agg["exact_on_stereo_subset"] == 0.5
    mean, lo, hi = bootstrap_ci([s.exact for s in scores], n_resamples=2000)
    assert mean == 0.5 and 0.0 <= lo < 0.5 < hi <= 1.0
    assert all(math.isnan(v) for v in bootstrap_ci([]))
    assert bootstrap_ci([1.0] * 10) == (1.0, 1.0, 1.0)


def test_hallucinated_stereo_precision_and_recall():
    s = score_pair("C[C@H](O)CC", "CC(O)CC")
    assert s.exact_flat and not s.exact
    assert (s.stereo_total, s.stereo_correct, s.stereo_pred_total) == (0, 0, 1)
    agg = aggregate([s])
    assert agg["stereo_elem_precision"] == 0.0
    assert math.isnan(agg["stereo_elem_acc_strict"]) and math.isnan(agg["stereo_elem_f1"])
    assert agg["n_stereo_hallucinated"] == 1 and math.isnan(agg["enantiomer_rate"])


def test_dropped_stereo_precision_and_recall():
    s = score_pair("CC(O)CC", "C[C@H](O)CC")
    assert (s.stereo_total, s.stereo_correct, s.stereo_pred_total) == (1, 0, 0)
    agg = aggregate([s])
    assert math.isnan(agg["stereo_elem_precision"]) and agg["stereo_elem_acc_strict"] == 0.0
    assert math.isnan(agg["stereo_elem_f1"]) and agg["n_stereo_hallucinated"] == 0
    assert agg["enantiomer_rate"] == 0.0 and not s.mirror_error


def test_mirror_error_flag():
    s = score_pair("C[C@@H](O)CC", "C[C@H](O)CC")
    assert s.mirror_error and not s.exact and s.exact_flat
    assert aggregate([s])["enantiomer_rate"] == 1.0
    assert not score_pair("C[C@H](O)CC", "C[C@H](O)CC").mirror_error  # exact
    assert not score_pair("C[C@@H](O)CCC", "C[C@H](O)CC").mirror_error  # constitution differs
    # meso 2,3-butanediol is its own mirror image: the inverted SMILES is an exact match,
    # and the chiral diastereomer is not an enantiomer error
    meso = "C[C@@H](O)[C@H](C)O"
    assert score_pair(_enantiomer(meso), meso).exact
    dia = score_pair("C[C@@H](O)[C@@H](C)O", meso)
    assert not dia.exact and dia.exact_flat and not dia.mirror_error
    # two centres, only one inverted: a diastereomer, not the mirror image
    assert not score_pair("C[C@H](O)[C@@H](C)Cl", "C[C@@H](O)[C@@H](C)Cl").mirror_error


def test_tetrahedral_and_ez_split():
    ref = "C/C=C/[C@@H](C)O"
    s = score_pair("C/C=C\\[C@@H](C)O", ref)  # E/Z bond flipped, centre kept
    assert (s.stereo_tet_total, s.stereo_tet_correct) == (1, 1)
    assert (s.stereo_ez_total, s.stereo_ez_correct) == (1, 0)
    assert (s.stereo_total, s.stereo_correct, s.stereo_pred_total) == (2, 1, 2)
    assert not s.mirror_error
    agg = aggregate([s])
    assert agg["stereo_tet_acc"] == 1.0 and agg["stereo_ez_acc"] == 0.0
    assert agg["stereo_elem_precision"] == 0.5 and agg["stereo_elem_f1"] == 0.5


def test_summarize_accepts_rows_without_new_fields():
    from ouroboros.eval.evaluate import summarize

    legacy = {"set": "s", "kind": "rendered", "angle": 0.0, "valid": True, "exact": False,
              "exact_flat": True, "inchikey": False, "tanimoto": 1.0,
              "stereo_total": 1, "stereo_correct": 0}
    (entry,) = summarize([legacy], n_boot=10)["entries"]
    assert entry["exact"] == 0.0 and entry["stereo_elem_acc_strict"] == 0.0
    assert entry["enantiomer_rate"] == 0.0 and math.isnan(entry["stereo_elem_precision"])
