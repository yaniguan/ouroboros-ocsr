"""Unit and end-to-end CPU smoke tests for Extended SMILES Phase 1 (#163)."""

from __future__ import annotations

import csv
import io
import json
import tarfile
from pathlib import Path
from random import Random

import pytest
import torch
import yaml
from rdkit import Chem

from ouroboros.data import build
from ouroboros.data.extended_smiles import (
    SEP,
    attachment_example,
    attachment_split,
    extended_vocab_tokens,
    parse_extended,
    tokenize_extended,
)
from ouroboros.data.loader import ShardDataset
from ouroboros.decode.tokenizer import SmilesTokenizer
from ouroboros.eval import harness
from ouroboros.eval.metrics import markush_score, score_pair
from ouroboros.model import build_model
from ouroboros.train.trainer import Trainer
from scripts import build_dataset

ROOT = Path(__file__).resolve().parents[1]

# Pendant-rich SMILES so attachment_example reliably produces extended targets
PENDANT_SMILES = [
    "COc1ccc(CC(=O)O)cc1",
    "CCOc1ccc(C(=O)NC)cc1",
    "Cc1ccc(C(=O)OC)cc1",
    "Clc1ccc(NC(=O)C)cc1",
    "Fc1ccc(OC)cc1C(=O)O",
    "COc1cccc(C(=O)OCC)c1",
    "CC(=O)Nc1ccc(OC)cc1",
    "CCOC(=O)c1ccc(C)cc1",
    "COc1ccc(CN(C)C)cc1",
    "Cc1ccc(S(=O)(=O)N)cc1",
    "CC(C)c1ccc(C(=O)O)cc1",
    "COc1ccc(C(=O)N)cc1C",
    "Clc1ccc(OCC(=O)O)cc1",
    "Fc1ccc(NC(=O)CC)cc1",
    "COc1ccc(CC(=O)OC)cc1",
    "Cc1cc(OC)ccc1C(=O)O",
    "CCOC(=O)Cc1ccc(Cl)cc1",
    "CC(=O)Oc1ccc(C(=O)O)cc1",
    "COc1ccc(NC(=O)OC)cc1",
    "Cc1ccc(OCC(=O)NC)cc1",
]


def _manifest_rows(smiles_list: list[str]) -> list[dict]:
    rows = []
    for idx, s in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(s)
        ik = Chem.MolToInchiKey(mol)[:14]
        rows.append({"idx": str(idx), "smiles": s, "key14": ik, "stereo": "0"})
    return rows


def _write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "smiles", "key14", "stereo"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def test_tokenizer_extended_preserves_ids_and_validates():
    base = SmilesTokenizer.build(["c1ccccc1CC(=O)OC", "*"])
    orig_itos = list(base.itos)
    plain_ids_before = base.encode("c1ccccc1CC(=O)OC")

    ex = attachment_example("c1ccccc1CC(=O)OC", Random(0))
    assert ex is not None
    ext_str = ex[1].format()
    assert SEP in ext_str

    # Plain vocab rejects extended strings clearly
    with pytest.raises(ValueError, match="vocab lacks extended tokens"):
        base.encode(ext_str)

    # Extending appends only, keeping every existing ID identical
    base.extend(extended_vocab_tokens())
    assert base.itos[: len(orig_itos)] == orig_itos
    assert base.encode("c1ccccc1CC(=O)OC") == plain_ids_before

    # Extended round-trip succeeds
    enc = base.encode(ext_str)
    assert base.stoi[SEP] in enc
    assert base.decode(enc) == ext_str

    # Junk in suffix raises instead of silently dropping
    with pytest.raises(ValueError, match="extended suffix not fully tokenized"):
        tokenize_extended("*C<sep>garbage")
    with pytest.raises(ValueError, match="extended suffix not fully tokenized"):
        base.encode("*C<sep>garbage")


def test_heldout_guard_in_render_row_shard_and_loader(tmp_path, monkeypatch):
    rows = _manifest_rows(PENDANT_SMILES[:4])
    # Force attachment_split to return "heldout": train render_row must fall back to plain
    monkeypatch.setattr("ouroboros.data.extended_smiles.attachment_split", lambda _s: "heldout")
    res = build.render_row(rows[0], "train", size=64, seed=0, extended_attachments=1.0)
    assert isinstance(res, tuple)
    _, _, meta = res
    assert not meta.get("extended")
    assert SEP not in meta["smiles"]

    # Hard backstop in _render_shard refuses a forged heldout meta in train
    forged_meta = {
        "smiles": "*C<sep><a>0:R1</a>",
        "extended": True,
        "attachment_split": "heldout",
        "key14": rows[0]["key14"],
        "stereo": 0,
    }
    monkeypatch.setattr(
        build, "render_row", lambda *a, **kw: ("train_00000000", b"png", forged_meta)
    )
    with pytest.raises(RuntimeError, match="refusing to write attachment_split"):
        build._render_shard((rows[:1], "train", tmp_path / "train-000000.tar", 64, 0,
                             0.0, False, None, False, 0.0, 1.0))

    # Loader also refuses a forged heldout extended sample in train
    shard = tmp_path / "train-000000.tar"
    from PIL import Image

    buf = io.BytesIO()
    Image.new("L", (32, 32), 255).save(buf, format="PNG")
    with tarfile.open(shard, "w", format=tarfile.USTAR_FORMAT) as tar:
        build._add(tar, "train_00000000.png", buf.getvalue())
        build._add(tar, "train_00000000.json", json.dumps(forged_meta).encode())
    tok = SmilesTokenizer.build(["C", "*"])
    tok.extend(extended_vocab_tokens())
    ds = ShardDataset(tmp_path, "train", tokenizer=tok)
    with pytest.raises(ValueError, match="refusing to load attachment_split"):
        _ = ds[0]


def test_build_dataset_cli_rejects_conflicting_extended_flags(tmp_path):
    with pytest.raises(SystemExit):
        build_dataset.main(["--out", str(tmp_path), "--extended-attachments", "1.5"])
    with pytest.raises(SystemExit):
        build_dataset.main([
            "--out", str(tmp_path), "--extended-attachments", "0.5", "--rgroup-probability", "0.2",
        ])
    with pytest.raises(SystemExit):
        build_dataset.main([
            "--out", str(tmp_path), "--extended-attachments", "0.5", "--mirror-pairs",
        ])


def test_markush_column_in_eval_harness(tmp_path):
    gold = "c1ccccc1CC(=O)OC"
    ex = attachment_example(gold, Random(0))
    assert ex is not None
    ext_pred = ex[1].format()

    # Extended pred fails strict exact/valid, succeeds under markush_score
    strict = score_pair(ext_pred, gold)
    assert not strict.valid and not strict.exact
    assert markush_score(ext_pred, gold, exact=strict.exact) is True
    assert markush_score(gold, gold, exact=True) is True
    assert markush_score("", gold, exact=False) is False
    assert markush_score("not_a_smiles<sep>junk", gold, exact=False) is False

    # Plain CSV without --markush has NO markush key or column
    plain_csv = tmp_path / "plain.csv"
    plain_csv.write_text(f"id,gold,pred\n1,{gold},{gold}\n2,CCO,CC\n", encoding="utf-8")
    plain_json = tmp_path / "plain.json"
    plain_md = tmp_path / "plain.md"
    assert harness.main([
        str(plain_csv), "--json", str(plain_json), "--md", str(plain_md),
        "--n-boot", "20", "--quiet",
    ]) == 0
    rep_plain = json.loads(plain_json.read_text())
    assert "markush" not in rep_plain["metrics"]
    assert "markush" not in plain_md.read_text()

    # Extended pred auto-enables markush column without altering strict exact
    ext_csv = tmp_path / "ext.csv"
    ext_csv.write_text(f"id,gold,pred\n1,{gold},{ext_pred}\n2,CCO,CCO\n", encoding="utf-8")
    ext_json = tmp_path / "ext.json"
    ext_md = tmp_path / "ext.md"
    per_sample = tmp_path / "ext_per_sample.jsonl"
    assert harness.main([
        str(ext_csv), "--json", str(ext_json), "--md", str(ext_md),
        "--per-sample", str(per_sample), "--n-boot", "20", "--quiet",
    ]) == 0
    rep_ext = json.loads(ext_json.read_text())
    all_row = next(g for g in rep_ext["groups"] if g["subset"] == "ALL")
    assert all_row["exact"] == pytest.approx(0.5)
    assert all_row["markush"] == pytest.approx(1.0)
    assert "| markush |" in ext_md.read_text()
    rows = [json.loads(line) for line in per_sample.read_text().splitlines()]
    assert rows[0]["exact"] is False and rows[0]["markush"] is True
    assert rows[1]["exact"] is True and rows[1]["markush"] is True


def test_subset100_v2a_strict_exact_unchanged():
    preds = ROOT / "benchmarks/rgroup-audit/subset100_v2A_greedy_cpu_preds.csv"
    records = harness.read_records(preds)
    cols = harness.resolve_columns(records)
    items, _ = harness.split_unlabeled(harness.to_items(records, cols), skip=False)
    scores = harness.score_items(items, workers=1)
    rep = harness.build_report(items, scores, n_boot=20, seed=0)
    all_row = next(g for g in rep["groups"] if g["subset"] == "ALL")
    assert round(all_row["exact"] * 100, 2) == 50.67


def test_extended_smiles_phase1_cpu_smoke_e2e(tmp_path):
    """Build 20 extended shards via CLI, take 1 training step from a plain checkpoint,
    decode with greedy, and verify parse_extended + cip_targets alignment."""
    data_out = tmp_path / "data"
    train_rows = _manifest_rows(PENDANT_SMILES)
    val_rows = _manifest_rows(PENDANT_SMILES[:4])
    test_rows = _manifest_rows(PENDANT_SMILES[:4])
    _write_manifest(data_out / "manifests/train.tsv", train_rows)
    _write_manifest(data_out / "manifests/val.tsv", val_rows)
    _write_manifest(data_out / "manifests/test.tsv", test_rows)

    build_dataset.main([
        "--out", str(data_out),
        "--stages", "render",
        "--extended-attachments", "1.0",
        "--image-size", "32",
        "--shard-size", "10",
        "--workers", "1",
        "--seed", "0",
    ])

    # Build a plain vocab (no extended tokens yet) and save a tiny plain checkpoint
    plain_tok = SmilesTokenizer.build(PENDANT_SMILES)
    plain_tok.add_label_tokens()
    vocab_path = tmp_path / "vocab.json"
    plain_tok.save(vocab_path)

    base_model_cfg = {
        "encoder": {
            "type": "baseline",
            "widths": [4, 8, 8, 16],
            "blocks": [1, 1, 1, 1],
            "mixer_layers": 1,
            "mixer_heads": 2,
            "mixer_ff": 32,
        },
        "decoder": {
            "d_model": 16,
            "n_layers": 1,
            "n_heads": 2,
            "d_ff": 32,
            "dropout": 0.0,
            "max_len": 64,
        },
    }
    plain_cfg = {"data": {"image_size": 32}, "model": base_model_cfg}
    plain_model = build_model(plain_cfg, plain_tok)
    plain_ckpt = tmp_path / "plain_init.pt"
    torch.save({
        "schema": 1,
        "model": plain_model.state_dict(),
        "vocab": plain_tok.itos,
        "config": plain_cfg,
        "step": 0,
    }, plain_ckpt)

    # Verify shards contain extended targets, no heldout in train, and cip_targets align
    ext_tok = SmilesTokenizer.load(vocab_path)
    ext_tok.extend(extended_vocab_tokens())
    ds = ShardDataset(
        data_out / "shards", "train", tokenizer=ext_tok, image_size=32, cip_targets=True
    )
    assert len(ds) == 20
    n_ext = 0
    for i in range(len(ds)):
        item = ds[i]
        meta = ds.meta(i)
        assert ext_tok.decode(item["ids"]) == meta["smiles"]
        assert len(item["cip_targets"]) == len(item["ids"]) - 1
        if meta.get("extended"):
            n_ext += 1
            assert meta["attachment_split"] == "train"
            assert attachment_split(parse_extended(meta["smiles"]).core) == "train"
            assert ext_tok.stoi[SEP] in item["ids"].tolist()
    assert n_ext >= 10

    # Fine-tune 1 step from the plain checkpoint with data.extended_smiles=True
    train_cfg = {
        "seed": 0,
        "data": {
            "synthetic_root": str(data_out / "shards"),
            "synthetic_max_samples": 20,
            "real_roots": [],
            "real_fraction": 0.0,
            "image_size": 32,
            "vocab": str(vocab_path),
            "extended_smiles": True,
            "num_workers": 0,
        },
        "model": base_model_cfg,
        "train": {
            "device": "cpu",
            "init_checkpoint": str(plain_ckpt),
            "batch_size": 4,
            "steps": 1,
            "lr": 1e-3,
            "warmup": 0,
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "amp": "off",
            "label_smoothing": 0.0,
            "rotation_aug": False,
            "log_every": 1,
            "ckpt_every": 1,
        },
    }
    run_dir = tmp_path / "run"
    trainer = Trainer(train_cfg, run_dir)
    assert trainer.tok.itos[: len(plain_tok.itos)] == plain_tok.itos
    assert SEP in trainer.tok.stoi
    trainer.fit(stop_at=1)
    assert trainer.step == 1

    # Greedy decode on a batch of images and pass through parse_extended
    trainer.model.eval()
    imgs = torch.stack([ds[0]["image"], ds[1]["image"]])
    preds = trainer.model.generate(imgs, max_len=32)
    assert len(preds) == 2 and all(isinstance(p, str) for p in preds)
    for p in preds:
        try:
            parse_extended(p)
        except ValueError:
            pass  # 1-step random weights may emit unparsable SMILES, never another exception

    # Verify config yaml parses cleanly
    parsed_yaml = yaml.safe_load((ROOT / "configs/phase1_extended.yaml").read_text())
    assert parsed_yaml["data"]["extended_smiles"] is True
