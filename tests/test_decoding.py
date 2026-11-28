"""Beam search, teacher-forced scoring, validity reranking, ensembling and TTA at inference."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from ouroboros.decode.rerank import choose, ensemble_choose, ensemble_rank, normalized
from ouroboros.decode.tokenizer import SmilesTokenizer
from ouroboros.model import OCSRModel, build_model

ROOT = Path(__file__).resolve().parents[1]
MAX_LEN = 24
SMILES = ["CCO", "OCC", "c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O", "N#CC(Cl)Br"]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tiny_cfg() -> dict:
    return {
        "data": {"image_size": 64},
        "model": {
            "encoder": {
                "type": "baseline",
                "widths": [8, 16, 16, 32],
                "blocks": [1, 1, 1, 1],
                "mixer_layers": 1,
                "mixer_heads": 2,
                "mixer_ff": 64,
            },
            "decoder": {
                "d_model": 32, "n_layers": 2, "n_heads": 2, "d_ff": 64, "max_len": MAX_LEN,
            },
        },
    }


def tiny_model(seed: int = 0) -> OCSRModel:
    torch.manual_seed(seed)
    model = build_model(tiny_cfg(), SmilesTokenizer.build(SMILES))
    # peaked (non-uniform) next-token distributions: no near-ties, and EOS is actually emitted
    torch.nn.init.normal_(model.decoder.tok.weight, std=1.0)
    return model.eval()


@pytest.fixture(scope="module")
def model() -> OCSRModel:
    return tiny_model()


@pytest.fixture(scope="module")
def images() -> torch.Tensor:
    return torch.rand(4, 1, 64, 64, generator=torch.Generator().manual_seed(1))


def _memory(model, images):
    enc = model.encoder(images)
    return enc.tokens, enc.padding_mask


def _until_eos(row: list[int], eos: int) -> list[int]:
    return row[: row.index(eos) + 1] if eos in row else row


@torch.no_grad()
def test_beam_size_one_equals_greedy(model, images):
    tok = model.tokenizer
    mem, pad = _memory(model, images)
    greedy = model.decoder.greedy(mem, tok.bos_id, tok.eos_id, padding_mask=pad).tolist()
    beams = model.decoder.beam(mem, tok.bos_id, tok.eos_id, beam_size=1, padding_mask=pad)
    for row, hyps in zip(greedy, beams, strict=True):
        assert len(hyps) == 1
        assert hyps[0][0] == [t for t in _until_eos(row, tok.eos_id) if t != tok.eos_id]
    assert [h[0][0] for h in model.generate_nbest(images, beam_size=1)] == model.generate(images)


@torch.no_grad()
def test_beam_returns_k_sorted_hypotheses(model, images):
    tok, K = model.tokenizer, 4
    mem, pad = _memory(model, images)
    for hyps in model.decoder.beam(mem, tok.bos_id, tok.eos_id, beam_size=K, padding_mask=pad):
        assert len(hyps) == K
        assert len({tuple(ids) for ids, _ in hyps}) == K
        # unfinished hypotheses (hit max_len) have MAX_LEN - 1 tokens and no EOS to count
        norm = [lp / (len(ids) + (len(ids) < MAX_LEN - 1)) for ids, lp in hyps]
        assert norm == sorted(norm, reverse=True)
        # BOS may appear from a random model, as in greedy
        assert all(tok.eos_id not in ids for ids, _ in hyps)
    nbest = model.generate_nbest(images, beam_size=K)
    assert len(nbest) == len(images) and all(len(c) == K for c in nbest)


@torch.no_grad()
def test_score_matches_greedy_logprob(model, images):
    tok = model.tokenizer
    mem, pad = _memory(model, images)
    greedy = model.decoder.greedy(mem, tok.bos_id, tok.eos_id, padding_mask=pad).tolist()
    beams = model.decoder.beam(mem, tok.bos_id, tok.eos_id, beam_size=1, padding_mask=pad)
    for b, row in enumerate(greedy):
        ids = torch.tensor([[tok.bos_id, *_until_eos(row, tok.eos_id)]])
        lp = model.decoder.score(ids, mem[b : b + 1], None if pad is None else pad[b : b + 1])
        assert lp.item() == pytest.approx(beams[b][0][1], abs=1e-4)
    # string-level scoring (padded batch) agrees wherever the decoded string re-tokenizes to the
    # generated tokens (a random model may emit e.g. <pad> mid-sequence, which decode drops)
    smiles = [tok.decode(h[0][0]) for h in beams]
    scored = model.score_smiles(images, smiles)
    for b, s in enumerate(smiles):
        ids, lp = beams[b][0]
        if len(ids) < MAX_LEN - 1 and model._score_ids(s) == [tok.bos_id, *ids, tok.eos_id]:
            assert scored[b].item() == pytest.approx(lp, abs=1e-4)


@torch.no_grad()
def test_score_smiles_rejects_unscorable(model, images):
    long = "C" * MAX_LEN  # BOS + MAX_LEN atoms + EOS > max_len
    cands = ["CCO", "xyz", "[Pt]", long, "c1ccccc1O"]
    scores = model.score_smiles(images[:2], cands, image_index=[0, 0, 1, 1, 1])
    assert torch.isfinite(scores[[0, 4]]).all() and (scores[[0, 4]] < 0).all()
    assert torch.isneginf(scores[[1, 2, 3]]).all()
    alone = model.score_smiles(images[1:2], ["c1ccccc1O"])
    assert alone[0].item() == pytest.approx(scores[4].item(), rel=1e-5)


def test_choose_prefers_valid():
    cands = [("C1CC", -0.1), ("CCO", -0.5), ("CCN", -0.9)]
    assert choose(cands) == ("CCO", -0.5)
    assert choose([("C1CC", -0.1), ("C(", -0.2)]) == ("C1CC", -0.1)  # none valid: top
    assert choose(cands, valid_fn=lambda s: True) == ("C1CC", -0.1)
    with pytest.raises(ValueError):
        choose([])


def test_ensemble_merges_equivalent_smiles():
    a = [("OCC", -1.0), ("C1CC", -0.1)]
    b = [("C(O)C", -1.2), ("CCN", -3.0)]
    rescored = {
        "OCC": [-1.0, -1.1],
        "C(O)C": [-0.9, -1.2],
        "C1CC": [-0.1, -0.2],
        "CCN": [-4.0, -3.0],
    }
    ranked = ensemble_rank([a, b], rescored)
    assert [s for s, _ in ranked].count("OCC") + [s for s, _ in ranked].count("C(O)C") == 1
    assert len(ranked) == 3
    ethanol = next(c for c in ranked if c[0] in ("OCC", "C(O)C"))
    # represented by the better spelling: mean normalized score over both models
    assert ethanol == ("C(O)C", pytest.approx((-0.9 / 6 + -1.2 / 6) / 2))
    assert ranked[0][0] == "C1CC"  # best score overall, but invalid ...
    assert ensemble_choose([a, b], rescored)[0] == "C(O)C"  # ... so the valid one is chosen
    assert ensemble_choose([a, b], rescored, prefer_valid=False)[0] == "C1CC"
    assert normalized("CCO", -4.0) == pytest.approx(-1.0)
    assert normalized("xyz", -1.0) == float("-inf")


def test_tta_views_keep_ink_convention():
    mod = _load_script("predict_real")
    x = torch.zeros(2, 1, 64, 64)
    x[:, :, 10:54, 30:34] = 1.0  # a vertical bond touching the margins
    padded = mod.tta_pad(x)
    assert padded.shape == x.shape and padded.min() >= 0 and padded.max() <= 1
    assert padded[..., :3, :].abs().max() == 0 and padded[..., -3:, :].abs().max() == 0
    assert padded.sum() < x.sum()  # content shrunk
    sharp = mod.tta_sharpen(x)
    assert sharp.shape == x.shape and sharp.min() >= 0 and sharp.max() <= 1
    assert torch.equal(mod.tta_sharpen(torch.zeros(1, 1, 8, 8)), torch.zeros(1, 1, 8, 8))


def _shards(tmp_path: Path) -> Path:
    from ouroboros.data.real import ingest

    (tmp_path / "img").mkdir()
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "smiles", "source", "split", "id"])
        for i, smi in enumerate(["CCO", "c1ccccc1O", "N#CC(Cl)Br"]):
            arr = np.full((80, 120), 255, np.uint8)
            arr[20 + 10 * i : 30 + 10 * i, 10:-10] = 0
            Image.fromarray(arr, "L").save(tmp_path / "img" / f"{i}.png")
            w.writerow([f"img/{i}.png", smi, "TINY", "test", f"id{i}"])
    ingest(tmp_path / "manifest.csv", tmp_path / "shards", size=64)
    return tmp_path / "shards"


def _ckpt(path: Path, seed: int) -> Path:
    m = tiny_model(seed)
    torch.save({"vocab": m.tokenizer.itos, "config": tiny_cfg(), "model": m.state_dict()}, path)
    return path


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_predict_real_beam_ensemble_tta(tmp_path):
    mod = _load_script("predict_real")
    shards = _shards(tmp_path)
    c0, c1 = _ckpt(tmp_path / "a.pt", 0), _ckpt(tmp_path / "b.pt", 1)
    base = ["--shards", str(shards), "--batch-size", "2"]

    mod.main(["--ckpt", str(c0), *base, "--out", str(tmp_path / "greedy.csv")])
    greedy = _rows(tmp_path / "greedy.csv")
    assert list(greedy[0]) == ["id", "gold", "pred", "subset"] and len(greedy) == 3

    # beam 1 through the n-best path reproduces greedy exactly
    mod.main(["--ckpt", str(c0), *base, "--out", str(tmp_path / "b1.csv"),
              "--nbest-out", str(tmp_path / "b1.jsonl")])
    assert _rows(tmp_path / "b1.csv") == greedy

    out, nb = tmp_path / "ens.csv", tmp_path / "ens.jsonl"
    mod.main(["--ckpt", str(c0), "--ckpt", str(c1), *base, "--beam", "2",
              "--tta", "pad,sharpen", "--out", str(out), "--nbest-out", str(nb)])
    rows = _rows(out)
    assert list(rows[0]) == ["id", "gold", "pred", "subset"]
    assert [r["id"] for r in rows] == [r["id"] for r in greedy]
    recs = [json.loads(line) for line in nb.read_text().splitlines()]
    assert [r["pred"] for r in recs] == [r["pred"] for r in rows]
    for r in recs:
        assert r["pred"] in [c["smiles"] for c in r["candidates"]]
        scores = [c["score"] if c["score"] is not None else -np.inf for c in r["candidates"]]
        assert scores == sorted(scores, reverse=True)

    mod.main(["--ckpt", str(c0), *base, "--beam", "2", "--out", str(tmp_path / "b2.csv")])
    assert len(_rows(tmp_path / "b2.csv")) == 3


def _unlabeled_shards(tmp_path: Path) -> Path:
    """Images only: the sample metadata has no ``smiles`` key."""
    import tarfile

    from ouroboros.data.build import _add
    from ouroboros.data.render import encode_png

    out = tmp_path / "unlabeled"
    out.mkdir()
    with tarfile.open(out / "test-000000.tar", "w", format=tarfile.USTAR_FORMAT) as tar:
        for i in range(3):
            arr = np.full((64, 64), 255, np.uint8)
            arr[20 + 8 * i : 26 + 8 * i, 10:-10] = 0
            _add(tar, f"fig{i}.png", encode_png(Image.fromarray(arr, "L")))
            _add(tar, f"fig{i}.json", json.dumps({"id": f"fig{i}", "source": "FIGS"}).encode())
    return out


def test_predict_real_unlabeled(tmp_path):
    from ouroboros.data.loader import ShardDataset
    from ouroboros.eval import harness

    mod = _load_script("predict_real")
    shards = _unlabeled_shards(tmp_path)
    ds = ShardDataset(shards, "test", labeled=False)
    assert len(ds) == 3 and ds[0]["smiles"] == "" and ds[0]["image"].shape == (1, 64, 64)
    with pytest.raises(ValueError, match="labeled=False"):
        ShardDataset(shards, "test", labeled=False, exclude_key14={"X"})
    with pytest.raises(KeyError):  # labeled mode still needs smiles
        ShardDataset(shards, "test")[0]

    ckpt = _ckpt(tmp_path / "a.pt", 0)
    base = ["--ckpt", str(ckpt), "--shards", str(shards), "--batch-size", "2", "--unlabeled"]
    out = tmp_path / "preds.csv"
    mod.main([*base, "--out", str(out)])
    rows = _rows(out)
    assert list(rows[0]) == ["id", "gold", "pred", "subset"]
    assert [r["id"] for r in rows] == ["fig0", "fig1", "fig2"]
    assert all(r["gold"] == "" and r["subset"] == "FIGS" for r in rows)

    nb = tmp_path / "preds.jsonl"
    mod.main([*base, "--beam", "2", "--out", str(tmp_path / "b2.csv"), "--nbest-out", str(nb)])
    recs = [json.loads(line) for line in nb.read_text().splitlines()]
    assert len(recs) == 3 and all(r["gold"] == "" for r in recs)

    with pytest.raises(ValueError, match="--skip-unlabeled"):
        harness.main([str(out), "--quiet"])


def test_tta_rot4_exact_pixel_permutations_and_max_view_selection():
    from ouroboros.decode.ensemble import predict_batch, predict_rot4, tta_rot4
    from ouroboros.decode.rerank import ensemble_rank, max_view_rank

    # 1. Verify rot4 views are exact pixel permutations (no interpolation or value drift).
    x = torch.arange(2 * 1 * 8 * 8, dtype=torch.float32).reshape(2, 1, 8, 8) / 128.0
    views = tta_rot4(x)
    assert len(views) == 4
    assert torch.equal(views[0], x)
    for k in range(4):
        vk = views[k]
        assert vk.shape == x.shape and vk.dtype == x.dtype
        assert torch.equal(vk, torch.rot90(x, k=k, dims=(-2, -1)))
        assert torch.equal(torch.rot90(vk, k=(4 - k) % 4, dims=(-2, -1)), x)
        assert torch.equal(vk.flatten().sort().values, x.flatten().sort().values)

    # Asymmetric single-pixel marker moves to exact 90-degree grid coordinates.
    marker = torch.zeros(1, 1, 8, 8)
    marker[0, 0, 1, 2] = 1.0
    m0, m1, m2, m3 = tta_rot4(marker)
    assert m0[0, 0, 1, 2] == 1.0 and m0.sum() == 1.0
    assert m1[0, 0, 8 - 1 - 2, 1] == 1.0 and m1.sum() == 1.0
    assert m2[0, 0, 8 - 1 - 1, 8 - 1 - 2] == 1.0 and m2.sum() == 1.0
    assert m3[0, 0, 2, 8 - 1 - 1] == 1.0 and m3.sum() == 1.0

    # 2. Verify selection takes MAXIMUM single-view length-normalized log-prob (never averaging).
    # "CCO" (len=3 tokens + EOS = 4) has norm score -0.05 on view k=1, and -10.0 on sideways views.
    # "CC"  (len=2 tokens + EOS = 3) has norm score -0.40 on all 4 views.
    # Averaging views picks "CC" (-0.40 > -7.51), whereas rot4 max-view picks "CCO" (-0.05 > -0.40).
    view_cands = [
        [("CC", -1.20), ("CCO", -40.0)],
        [("CCO", -0.20), ("CC", -1.20)],
        [("CC", -1.20), ("OCC", -40.0)],
        [("CC", -1.20)],
    ]
    rescored_avg = {"CCO": [-40.0, -0.20, -40.0, -40.0], "CC": [-1.20, -1.20, -1.20, -1.20]}
    assert ensemble_rank(view_cands, rescored_avg)[0][0] == "CC"
    ranked_max = max_view_rank(view_cands)
    assert ranked_max[0] == ("CCO", pytest.approx(-0.05))

    class _FakeRotModel:
        def generate_with_logprob(self, v: torch.Tensor, length_penalty: float = 1.0):
            out = []
            for b in range(v.shape[0]):
                # View k=1 puts marker at (5, 1): emit "CCO"; sideways views emit "CC"
                if float(v[b, 0, 5, 1]) == 1.0:
                    out.append(("CCO", -0.20, -0.05))
                else:
                    out.append(("CC", -1.20, -0.40))
            return out

        def generate_nbest(self, v: torch.Tensor, beam_size: int = 1):
            out = []
            for b in range(v.shape[0]):
                if float(v[b, 0, 5, 1]) == 1.0:
                    out.append([("CCO", -0.20), ("CC", -1.20)][:beam_size])
                else:
                    out.append([("CC", -1.20), ("CCO", -40.0)][:beam_size])
            return out

        def score_smiles(self, *_args, **_kwargs):
            raise AssertionError("single-model rot4 must not cross-score sideways views")

    fake = _FakeRotModel()
    [(pred_r4, ranked_r4, view_preds)] = predict_rot4(fake, marker, beam=1, prefer_valid=False)
    assert pred_r4 == "CCO"
    assert ranked_r4[0] == ("CCO", pytest.approx(-0.05))
    assert view_preds == ["CC", "CCO", "CC", "CC"]

    diag: list[list[str]] = []
    [(pred_b, ranked_b)] = predict_batch(
        [fake], marker, beam=2, tta=["rot4"], prefer_valid=False, diagnostics=diag
    )
    assert pred_b == "CCO"
    assert ranked_b[0] == ("CCO", pytest.approx(-0.05))
    assert diag == [["CC", "CCO", "CC", "CC"]]
