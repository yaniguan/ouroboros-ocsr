"""Failure audit for R-groups / abbreviations and extended SMILES with attachment points (#158)."""

from __future__ import annotations

import csv
import importlib.util
import json
import random
from pathlib import Path

import pytest
from rdkit import Chem

from ouroboros.data.extended_smiles import (
    SEP,
    ExtendedSmiles,
    attachment_example,
    attachment_split,
    extended_vocab_tokens,
    from_labelled,
    markush_match,
    parse_extended,
    render_extended,
    to_labelled_mol,
    tokenize_extended,
)
from ouroboros.decode.tokenizer import SmilesTokenizer
from ouroboros.eval.failure_audit import (
    abbreviation_sites,
    audit_miss,
    audit_rows,
    phase0_decision,
    stereo_error_pool,
    summarize,
)
from ouroboros.labels import labelled_smiles

ROOT = Path(__file__).resolve().parents[1]
GOLD = "COc1ccc(C(=O)OCC)cc1N"


# --- audit ------------------------------------------------------------------------------------


def test_abbreviation_sites_are_complete_pendants():
    sites = abbreviation_sites(Chem.MolFromSmiles(GOLD))
    assert sorted(n for n, _, _ in sites) == ["CO2Et", "OMe"]
    assert [n for n, _, _ in abbreviation_sites(Chem.MolFromSmiles("c1ccccc1-c1ccccc1"))] == ["Ph"]
    assert abbreviation_sites(Chem.MolFromSmiles("CCCC")) == []  # plain alkyls are excluded
    assert abbreviation_sites(Chem.MolFromSmiles("COC1CC1")) == [("OMe", 2, frozenset({0, 1}))]


@pytest.mark.parametrize(
    ("pred", "gold", "category"),
    [
        ("C1CC", GOLD, "invalid"),
        ("", GOLD, "invalid"),
        ("COc1ccc(C(=O)OCC)cc1N", "[R1]c1ccc(C(=O)OCC)cc1N", "rgroup_in_gold"),
        ("[OMe]c1ccc(C(=O)OCC)cc1N", GOLD, "abbreviation_in_pred"),
        ("C[C@@H](N)O", "C[C@H](N)O", "stereo_only"),
        ("CCOc1ccc(C(=O)OCC)cc1N", GOLD, "abbreviation_group_error"),
        ("COc1ccc(C(=O)OC)cc1N", GOLD, "abbreviation_group_error"),
        ("COc1ccc(C(=O)OCC)cc1NC", GOLD, "other_constitution"),  # error on the core
        ("COc1ccc(C(=O)OCC)c(C)c1N", GOLD, "other_constitution"),
    ],
)
def test_audit_categories(pred, gold, category):
    assert audit_miss(pred, gold).category == category


def test_expansion_recovers_flag_and_bad_gold():
    a = audit_miss("[OMe]c1ccc(C(=O)OCC)cc1N", GOLD)
    assert a.pred_has_pseudo_atoms and a.expansion_recovers
    b = audit_miss("[R]c1ccc(C(=O)OCC)cc1N", GOLD)
    assert b.category == "abbreviation_in_pred" and not b.expansion_recovers
    with pytest.raises(ValueError):
        audit_miss("CCO", "not smiles")


def _rows():
    return [
        {"id": "1", "gold": GOLD, "pred": GOLD, "subset": "ACS"},
        {"id": "2", "gold": "[R1]c1ccccc1", "pred": "Cc1ccccc1", "subset": "ACS"},
        {"id": "3", "gold": GOLD, "pred": "CCOc1ccc(C(=O)OCC)cc1N", "subset": "ACS"},
        {"id": "4", "gold": "C[C@H](N)O", "pred": "C[C@@H](N)O", "subset": "USPTO"},
        {"id": "5", "gold": "CCO", "pred": "CCN", "subset": "USPTO"},
        {"id": "6", "gold": "bad(", "pred": "CCN", "subset": "USPTO"},
    ]


def test_summarize_pool_and_gate():
    audited = audit_rows(_rows())
    assert audited[-1]["category"] == "gold_invalid"
    s = summarize(audited)
    assert s["ALL"]["n"] == 5 and s["ALL"]["n_misses"] == 4
    assert s["ACS"]["rgroup_pool"] == 2 and s["ACS"]["rgroup_share_of_misses"] == 1.0
    assert s["USPTO"]["rgroup_share_of_misses"] == 0.0
    assert s["ACS"]["gold_has_pseudo_atoms"] == 1
    pool = stereo_error_pool(audited)
    assert pool == {"n_has_stereo": 1, "n_exact": 0, "n_failures": 1, "n_stereo_only": 1,
                    "stereo_only_share_of_failures": 1.0, "max_gain_points": 100.0}
    gate = phase0_decision(s)
    assert gate["decision"] == "proceed" and not gate["audit_success_bar_met"]
    low = {k: {**v, "rgroup_share_of_misses": 0.1} for k, v in s.items()}
    assert phase0_decision(low)["decision"] == "kill"
    rec = {k: {**v, "expansion_recovers": v["rgroup_pool"]} for k, v in s.items()}
    assert phase0_decision(rec)["decision"] == "kill"


def test_audit_script_end_to_end(tmp_path):
    preds = tmp_path / "p.csv"
    with preds.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "gold", "pred", "subset"])
        w.writeheader()
        w.writerows(_rows())
    spec = importlib.util.spec_from_file_location(
        "audit", ROOT / "scripts" / "audit_rgroup_failures.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out, md = tmp_path / "a.json", tmp_path / "a.md"
    assert mod.main(["--preds", f"x={preds}", "--gate-input", "x", "--json", str(out),
                     "--md", str(md)]) == 0
    rep = json.loads(out.read_text())
    assert rep["phase0"]["decision"] == "proceed"
    assert "| x | ACS |" in md.read_text()
    with pytest.raises(SystemExit):
        mod.main(["--preds", "y=benchmarks/frozen-test-v2/x.csv", "--json", str(out)])


# --- extended SMILES --------------------------------------------------------------------------


def test_round_trip_and_tokens():
    es = from_labelled("[R1]c1ccc(C(=O)O)cc1")
    text = es.format()
    assert text == "*c1ccc(C(=O)O)cc1<sep><a>0:R1</a>"
    assert parse_extended(text) == es
    assert labelled_smiles(to_labelled_mol(es)) == labelled_smiles(
        Chem.MolFromSmiles(f"[{500 + 1}*]c1ccc(C(=O)O)cc1")
    )
    toks = tokenize_extended(text)
    assert toks[-6:] == [SEP, "<a>", "0", ":", "R1", "</a>"]
    tok = SmilesTokenizer.build(["c1ccc(C(=O)O)cc1"])
    tok.extend(["*", *extended_vocab_tokens()])
    assert all(t in tok.stoi for t in toks)
    assert tokenize_extended("CCO") == ["C", "C", "O"]
    assert ExtendedSmiles("CCO").is_plain and ExtendedSmiles("CCO").format() == "CCO"


def test_connections_and_ring_attachments_validate():
    es = from_labelled("*CC(=O)O")
    assert es.connections == [0] and es.format().endswith("<c>0</c>")
    ring = ExtendedSmiles("c1ccncc1", ring_attachments=[(0, "R1")])
    assert parse_extended(ring.format()).ring_attachments == [(0, "R1")]
    for bad in ["CC<sep><a>0:R1</a>", "*C<sep><a>0:Nope</a>", "c1ccccc1C<sep><r>6:R1</r>",
                "*C<sep>junk", "C1CC<sep>", "*C<sep><a>0:R1</a><c>0</c>"]:
        with pytest.raises(ValueError):
            parse_extended(bad)


def test_markush_match_rules():
    es = from_labelled("[R1]c1ccc(C(=O)O)cc1")
    assert markush_match(es, "Clc1ccc(C(=O)O)cc1")
    assert markush_match(es, "CCOc1ccc(C(=O)O)cc1")
    assert not markush_match(es, "Clc1ccc(C(=O)O)cc1C")  # extra group on the core
    assert not markush_match(es, "c1ccc(C(=O)O)cc1")  # R = H is not an instance
    known = from_labelled("[OMe]c1ccc([R1])cc1")
    assert markush_match(known, "COc1ccc(CC)cc1")
    assert not markush_match(known, "CCc1ccc(CC)cc1")
    ring = ExtendedSmiles("c1ccncc1", ring_attachments=[(0, "R1")])
    assert markush_match(ring, "Cc1ccncc1") and markush_match(ring, "Clc1cccnc1")
    assert not markush_match(ring, "c1ccncc1") and not markush_match(ring, "Cc1cc(C)ncc1")
    assert markush_match("CCO", "OCC") and not markush_match("CCO", "CCN")
    assert not markush_match(es, "not smiles")


def test_attachment_examples_and_split():
    rng = random.Random(0)
    made = attachment_example("CC(=O)Nc1ccc(OC)cc1", rng)
    assert made is not None
    mol, es = made
    assert any(a.GetAtomicNum() == 0 for a in mol.GetAtoms())
    assert parse_extended(es.format()) == es and not es.is_plain
    assert attachment_example("C", rng) is None
    splits = [attachment_split(f"C{'C' * i}O") for i in range(300)]
    assert set(splits) == {"train", "val", "heldout"}
    assert attachment_split("CCO") == attachment_split("OCC")
    assert attachment_split("C[C@H](N)O") == attachment_split("CC(N)O")


def test_ring_attachment_renders_centre_bond():
    import numpy as np

    from ouroboros.data.render import RenderStyle, render

    es = ExtendedSmiles("OC(=O)c1ccncc1", ring_attachments=[(3, "R1")])
    style = RenderStyle()
    r1, t1 = render_extended(es, style, size=256, seed=0)
    r2, t2 = render_extended(es, style, size=256, seed=0)
    a1 = np.asarray(r1.image)
    assert r1.image.size == (256, 256) and r1.image.mode == "L"
    assert np.array_equal(a1, np.asarray(r2.image))
    assert t1 == t2 and t1.ring_attachments and t1.ring_attachments[0][1] == "R1"
    assert parse_extended(t1.format()) == t1
    assert markush_match(t1, "OC(=O)c1ccnc(C)c1")
    assert r1.label == r2.label == Chem.MolToSmiles(Chem.MolFromSmiles(es.core))
    plain = np.asarray(render(to_labelled_mol(es), style, size=256, seed=0).image)
    assert (a1 < 128).sum() > (plain < 128).sum()  # the centre bond and label add ink
