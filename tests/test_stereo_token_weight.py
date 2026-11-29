"""The stereo token weight must reach chirality tags inside bracket atoms."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from ouroboros.decode.tokenizer import SmilesTokenizer, tokenize
from ouroboros.model import OCSRModel


def _weights(tok: SmilesTokenizer, value: float) -> torch.Tensor:
    stub = SimpleNamespace(tokenizer=tok, is_stereo_token=OCSRModel.is_stereo_token)
    return OCSRModel._vocab_token_weights(stub, value, torch.device("cpu"))


def test_bracket_chirality_tokens_are_weighted():
    smiles = [
        "C[C@@H](N)C(=O)O",
        "C[C@H](N)C(=O)O",
        "F/C=C/F",
        "F/C=C\\Cl",
        "C[N@+](C)(CC)CCC",
        "c1ccccc1",
    ]
    tok = SmilesTokenizer.build(smiles)
    w = _weights(tok, 2.5)
    weighted = {t for t, x in zip(tok.itos, w.tolist(), strict=True) if x == 2.5}
    assert {"[C@@H]", "[C@H]", "[N@+]", "/", "\\"} <= weighted
    for t in ("C", "c", "N", "O", "(", ")", "=", "1", "[N+]") + tuple(tok.itos[:4]):
        if t in tok.stoi:
            assert w[tok.stoi[t]].item() == 1.0, t


def test_every_token_with_at_sign_is_weighted():
    tok = SmilesTokenizer.build(
        ["[C@@H]1CC[C@]2(C)CC[S@@](=O)C2C1", "O[Si@H](C)Cl", "C[P@](=O)(O)F"]
    )
    w = _weights(tok, 3.0)
    at_tokens = [t for t in tok.itos if "@" in t]
    assert len(at_tokens) >= 4
    for t in at_tokens:
        assert w[tok.stoi[t]].item() == 3.0, t


def test_tokenizer_keeps_chirality_inside_bracket_atoms():
    assert "[C@@H]" in tokenize("C[C@@H](N)C(=O)O")
    assert "@" not in tokenize("C[C@@H](N)C(=O)O")


def test_weight_one_leaves_all_tokens_unweighted():
    tok = SmilesTokenizer.build(["C[C@@H](N)C(=O)O", "F/C=C/F"])
    assert torch.all(_weights(tok, 1.0) == 1.0)
