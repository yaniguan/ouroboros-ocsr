"""Temperature sampling, chemistry reward, pass@k and the GRPO update step (#156)."""

from __future__ import annotations

import math

import pytest
import torch

from ouroboros.decode.sampling import _filter_logits, sample_ids, sample_smiles
from ouroboros.decode.tokenizer import SmilesTokenizer
from ouroboros.model import build_model
from ouroboros.train.grpo import (
    GRPOConfig,
    completion_mask,
    decoder_parameters,
    frozen_reference,
    group_advantages,
    grpo_loss,
    grpo_step,
    token_logprobs,
)
from ouroboros.train.grpo_data import (
    SyntheticAnchor,
    check_training_source,
    encode_batch,
    val_half,
)
from ouroboros.train.grpo_reward import (
    RewardWeights,
    group_rewards,
    make_reward_fn,
    pass_at_k,
    reward_parts,
    summarize_groups,
)

SMILES = ["CCO", "OCC", "c1ccccc1O", "C[C@H](N)O", "C[C@@H](N)O", "N#CC(Cl)Br"]
MAX_LEN = 16


def _cfg(image_size: int = 32) -> dict:
    return {
        "data": {"image_size": image_size},
        "model": {
            "encoder": {
                "type": "baseline",
                "widths": [4, 8, 8, 16],
                "blocks": [1, 1, 1, 1],
                "mixer_layers": 1,
                "mixer_heads": 2,
                "mixer_ff": 32,
            },
            "decoder": {"d_model": 16, "n_layers": 1, "n_heads": 2, "d_ff": 32,
                        "max_len": MAX_LEN},
        },
    }


def _model(seed: int = 0):
    torch.manual_seed(seed)
    return build_model(_cfg(), SmilesTokenizer.build(SMILES)).eval()


@pytest.fixture(scope="module")
def model():
    return _model()


@pytest.fixture(scope="module")
def images():
    return torch.rand(3, 1, 32, 32, generator=torch.Generator().manual_seed(0))


# --- sampling -------------------------------------------------------------------------------


def test_temperature_zero_equals_greedy(model, images):
    greedy = model.generate(images)
    groups = sample_smiles(model, images, num_samples=2, temperature=0.0)
    assert [g[0].smiles for g in groups] == greedy
    assert all(g[0] == g[1] for g in groups)


def test_sampling_is_seeded_and_grouped(model, images):
    a = sample_smiles(model, images, num_samples=5, temperature=1.0, seed=3)
    b = sample_smiles(model, images, num_samples=5, temperature=1.0, seed=3)
    assert len(a) == 3 and all(len(g) == 5 for g in a)
    assert a == b
    c = sample_smiles(model, images, num_samples=5, temperature=1.0, seed=4)
    assert a != c


def test_sample_logprob_matches_teacher_forcing(model, images):
    tok = model.tokenizer
    enc = model.encode(images)
    gen = torch.Generator().manual_seed(0)
    ids, sum_lp, n_tok = sample_ids(model.decoder, enc.tokens, tok.bos_id, tok.eos_id,
                                    num_samples=4, temperature=1.0, generator=gen)
    mem = enc.tokens.repeat_interleave(4, 0)
    with torch.no_grad():
        lp = token_logprobs(model.decoder, mem, ids, tok.bos_id)
    mask = completion_mask(ids, tok.eos_id)
    torch.testing.assert_close((lp * mask).sum(1), sum_lp, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mask.sum(1).long(), n_tok)


def test_top_k_and_top_p_filters():
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
    k2 = _filter_logits(logits, 2, None)
    assert torch.isinf(k2[0, 2:]).all() and torch.isfinite(k2[0, :2]).all()
    p = _filter_logits(logits, None, 0.5)  # first token already holds > 0.5 of the mass
    assert torch.isfinite(p[0, 0]) and torch.isinf(p[0, 1:]).all()
    assert torch.equal(_filter_logits(logits, None, None), logits)


def test_sample_ids_validates_arguments(model, images):
    enc = model.encode(images)
    tok = model.tokenizer
    with pytest.raises(ValueError):
        sample_ids(model.decoder, enc.tokens, tok.bos_id, tok.eos_id, num_samples=0)
    with pytest.raises(ValueError):
        sample_ids(model.decoder, enc.tokens, tok.bos_id, tok.eos_id, temperature=-1)


# --- reward and pass@k ------------------------------------------------------------------------


def test_reward_parts_exact_flat_and_stereo_f1():
    gold = "C[C@H](N)O"
    exact = reward_parts("O[C@H](C)N", gold)  # same molecule, other spelling
    assert exact.exact and exact.flat and exact.stereo_f1 == 1.0
    enant = reward_parts("C[C@@H](N)O", gold)
    assert enant.flat and not enant.exact and enant.stereo_f1 == 0.0
    flat_only = reward_parts("CC(N)O", gold)  # stereo dropped: precision undefined -> 0
    assert flat_only.flat and flat_only.stereo_recall == 0.0 and flat_only.stereo_f1 == 0.0
    wrong = reward_parts("CCO", gold)
    assert wrong.valid and not wrong.flat and wrong.stereo_f1 == 0.0
    invalid = reward_parts("C1CC", gold)
    assert not invalid.valid and invalid.total(RewardWeights.week2()) == 0.0


def test_reward_no_stereo_gold_and_extra_stereo():
    plain = reward_parts("CCO", "OCC")
    assert plain.stereo_f1 == 1.0
    w = RewardWeights.week2()
    assert plain.total(w) == pytest.approx(w.max_reward)
    extra = reward_parts("C[C@H](N)O", "CC(N)O")  # invented a centre: precision 0
    assert extra.flat and extra.n_pred_stereo == 1 and extra.stereo_f1 == 0.0


def test_partial_stereo_f1():
    gold = "C[C@H](N)[C@@H](C)O"
    one_right = reward_parts("C[C@H](N)C(C)O", gold)
    assert one_right.n_gold_stereo == 2 and one_right.n_pred_stereo == 1
    assert one_right.stereo_precision == 1.0 and one_right.stereo_recall == 0.5
    assert one_right.stereo_f1 == pytest.approx(2 / 3)


def test_reward_weights_and_group_rewards():
    w = RewardWeights.full()
    rewards, parts = group_rewards(["CCO", "CCO", "CCN", ""], "OCC", w)
    assert rewards[0] == rewards[1] == pytest.approx(w.max_reward)
    assert rewards[2] == pytest.approx(w.valid) and rewards[3] == 0.0
    fn = make_reward_fn()
    assert fn(["CCO"], "OCC") == [pytest.approx(RewardWeights.week2().max_reward)]
    with pytest.raises(ValueError):
        reward_parts("CCO", "not a smiles")


def test_pass_at_k_estimator():
    assert pass_at_k(16, 0, 8) == 0.0
    assert pass_at_k(16, 16, 1) == 1.0
    assert pass_at_k(4, 1, 1) == pytest.approx(0.25)
    assert pass_at_k(4, 1, 2) == pytest.approx(1 - math.comb(3, 2) / math.comb(4, 2))
    assert pass_at_k(4, 3, 2) == 1.0
    with pytest.raises(ValueError):
        pass_at_k(4, 5, 1)
    with pytest.raises(ValueError):
        pass_at_k(4, 1, 5)


def test_summarize_groups():
    groups = [["CCO", "CCN"], ["C[C@@H](N)O", "C[C@H](N)O"]]
    golds = ["OCC", "C[C@H](N)O"]
    s = summarize_groups(groups, golds, ks=(1, 2, 8))
    assert s["n_images"] == 2 and s["samples_per_image"] == [2]
    assert s["exact_pass@1"] == pytest.approx(0.5)
    assert s["exact_pass@2"] == 1.0
    assert s["flat_pass@1"] == pytest.approx(0.75)
    assert "exact_pass@8" not in s
    assert s["zero_variance_group_rate"] == 0.0
    assert s["best_of_n_reward"] == pytest.approx(RewardWeights.week2().max_reward)


# --- GRPO core ------------------------------------------------------------------------------


def test_group_advantages_and_mask():
    adv = group_advantages(torch.tensor([[1.0, 0.0, 1.0, 0.0], [2.0, 2.0, 2.0, 2.0]]))
    assert torch.allclose(adv[0], torch.tensor([1.0, -1.0, 1.0, -1.0]), atol=1e-3)
    assert torch.equal(adv[1], torch.zeros(4))
    with pytest.raises(ValueError):
        group_advantages(torch.zeros(3))
    m = completion_mask(torch.tensor([[5, 2, 2], [5, 6, 7]]), eos_id=2)
    assert m.tolist() == [[1, 1, 0], [1, 1, 1]]


def test_grpo_loss_on_policy_gradient_direction():
    pol = torch.zeros(2, 3, requires_grad=True)
    loss, stats = grpo_loss(pol, pol.detach(), pol.detach(), torch.tensor([1.0, -1.0]),
                            torch.ones(2, 3), kl_coef=0.1)
    loss.backward()
    assert stats["kl"] == pytest.approx(0.0) and stats["clip_frac"] == 0.0
    # descending the loss raises log p of the positive-advantage sample, lowers the other
    assert (pol.grad[0] < 0).all() and (pol.grad[1] > 0).all()


def test_grpo_step_increases_reward_on_toy_task(images):
    """A reward that prefers sequences starting with 'C' is learned in a few steps."""
    policy = _model(1)
    reference = frozen_reference(policy)
    opt = torch.optim.Adam(decoder_parameters(policy), lr=3e-2)
    cfg = GRPOConfig(group_size=8, kl_coef=0.0, anchor_weight=0.0, max_len=6)

    def reward_fn(preds, gold):
        return [1.0 if p.startswith("C") else 0.0 for p in preds]

    def rate():
        groups = sample_smiles(policy, images, num_samples=32, temperature=1.0, seed=99,
                               max_len=6)
        return sum(s.smiles.startswith("C") for g in groups for s in g) / (3 * 32)

    before = rate()
    gen = torch.Generator().manual_seed(0)
    for _ in range(15):
        stats = grpo_step(policy, reference, images, ["CCO"] * 3, reward_fn, opt, cfg,
                          generator=gen)
    assert set(stats) >= {"loss", "reward_mean", "kl", "clip_frac", "grad_norm"}
    assert rate() > before + 0.2
    # the encoder is frozen by default; the reference never moves
    assert all(not p.requires_grad for p in policy.encoder.parameters())
    assert all(not p.requires_grad for p in reference.parameters())


def test_grpo_step_with_anchor_and_chemistry_reward(images):
    policy = _model(2)
    reference = frozen_reference(policy)
    opt = torch.optim.AdamW(decoder_parameters(policy), lr=1e-3)
    anchor_ids = encode_batch(policy.tokenizer, ["CCO", "c1ccccc1O"])
    stats = grpo_step(
        policy, reference, images[:2], ["CCO", "C[C@H](N)O"], make_reward_fn(), opt,
        GRPOConfig(group_size=4, anchor_weight=0.5),
        anchor=(images[:2], anchor_ids), generator=torch.Generator().manual_seed(0),
    )
    assert stats["anchor_loss"] > 0 and math.isfinite(stats["loss"])
    with pytest.raises(ValueError):
        grpo_step(policy, reference, images, ["CCO"], make_reward_fn(), opt)


# --- data helpers -----------------------------------------------------------------------------


def test_val_half_is_stable_and_balanced():
    halves = [val_half(f"PMC{i}") for i in range(2000)]
    assert set(halves) == {"select", "report"}
    assert 0.45 < halves.count("select") / len(halves) < 0.55
    assert val_half("PMC1") == val_half("PMC1")


def test_training_source_guard():
    check_training_source("real/pmc_train", "train")
    for shards, split in [("real/pmc_val", "val"), ("real/x", "test"),
                          ("benchmarks/frozen-test-v2", "train")]:
        with pytest.raises(ValueError):
            check_training_source(shards, split)


def test_synthetic_anchor_and_encode_batch():
    anchor = SyntheticAnchor(["CCO", "not smiles", "c1ccccc1"], 64, seed=0, random_style=False)
    imgs, labels = anchor.sample(2)
    assert imgs.shape == (2, 1, 64, 64) and 0.0 <= float(imgs.min()) <= float(imgs.max()) <= 1
    assert all(lab in {"CCO", "c1ccccc1"} for lab in labels)
    tok = SmilesTokenizer.build(SMILES)
    ids = encode_batch(tok, ["CCO", "c1ccccc1O"])
    assert ids.shape[0] == 2 and ids[0, 0] == tok.bos_id and ids[0, -1] == tok.pad_id
    with pytest.raises(ValueError):
        SyntheticAnchor(["nope"], 32)


# --- CLI smoke runs on the tiny synthetic shards ---------------------------------------------


def _script(name):
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(name, root / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def tiny_ckpt(tiny_dataset, tmp_path):
    from ouroboros.data import build

    root, _ = tiny_dataset
    rows = build.read_manifest(root / "manifests/train.tsv")
    tok = SmilesTokenizer.build(r["smiles"] for r in rows)
    cfg = _cfg(64)
    cfg["model"]["decoder"]["max_len"] = 48
    torch.manual_seed(0)
    model = build_model(cfg, tok)
    path = tmp_path / "tiny.pt"
    torch.save({"config": cfg, "vocab": tok.itos, "model": model.state_dict()}, path)
    return path, root / "shards", [r["smiles"] for r in rows[:20]]


def test_sample_passk_cli(tiny_ckpt, tmp_path):
    ckpt, shards, _ = tiny_ckpt
    out = tmp_path / "passk.json"
    mod = _script("sample_passk")
    assert mod.main(["--ckpt", str(ckpt), "--shards", str(shards), "--split", "val",
                     "--subset", "all", "--limit", "3", "--num-samples", "4", "--ks", "1,4",
                     "--beam", "2", "--out", str(out),
                     "--samples-out", str(tmp_path / "s.jsonl")]) == 0
    import json

    rep = json.loads(out.read_text())
    assert rep["n_images"] == 3 and "exact_pass@4" in rep["sampled"]
    assert "exact_pass@2" in rep["beam2_oracle"]
    assert len((tmp_path / "s.jsonl").read_text().splitlines()) == 3


def test_grpo_finetune_cli_synthetic_smoke(tiny_ckpt, tmp_path):
    ckpt, shards, smiles = tiny_ckpt
    pool = tmp_path / "pool.txt"
    pool.write_text("\n".join(smiles) + "\n")
    out = tmp_path / "grpo"
    mod = _script("grpo_finetune")
    assert mod.main(["--ckpt", str(ckpt), "--synthetic-smiles", str(pool), "--steps", "2",
                     "--batch-size", "1", "--group-size", "2", "--anchor-batch", "1",
                     "--val-shards", str(shards), "--val-split", "val", "--val-limit", "4",
                     "--eval-every", "1", "--lr", "1e-4", "--out", str(out)]) == 0
    import json

    summary = json.loads((out / "summary.json").read_text())
    assert summary["steps"] == 2 and (out / "last.pt").is_file()
    assert summary["baseline_select_half"]["n"] >= 1
    with pytest.raises(SystemExit):
        mod.main(["--ckpt", str(ckpt), "--train-shards", str(shards), "--train-split", "val",
                  "--out", str(out)])
