import hashlib
import io
import json

import pytest
import torch

from ouroboros.weights import export_checkpoint, fetch


def test_export_preserves_weights_without_training_objects(tmp_path):
    original = tmp_path / "train.pt"
    model = {"weight": torch.randn(5, 7), "counter": torch.tensor(3)}
    torch.save(
        {
            "model": model,
            "config": {
                "data": {"image_size": 384, "synthetic_root": "/private/data"},
                "model": {"encoder": {"type": "baseline"}},
            },
            "vocab": ["<pad>"],
            "step": 100,
            "optimizer": {"large": torch.ones(100)},
            "rng": (1, 2, 3),
        },
        original,
    )
    output = tmp_path / "inference.pt"
    receipt = export_checkpoint(original, output, "A")
    restored = torch.load(output, weights_only=True)
    assert "optimizer" not in restored and "rng" not in restored
    assert restored["config"]["data"] == {"image_size": 384}
    assert torch.equal(restored["model"]["weight"], model["weight"])
    assert receipt["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        export_checkpoint(original, output, "A")


def test_fetch_verifies_download_and_never_installs_corruption(tmp_path, monkeypatch):
    data = b"test checkpoint"
    entry = {
        "filename": "test.pt",
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "url": "https://github.com/yaniguan/ouroboros-ocsr/releases/download/test/test.pt",
    }
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: io.BytesIO(b"corrupt"))
    with pytest.raises(ValueError, match="checksum"):
        fetch(entry, tmp_path)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: io.BytesIO(data))
    assert fetch(entry, tmp_path).read_bytes() == data
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **kw: pytest.fail("cached file redownloaded")
    )
    assert fetch(entry, tmp_path).read_bytes() == data
    with pytest.raises(ValueError, match="filename"):
        fetch(entry | {"filename": "../escape.pt"}, tmp_path)


def test_release_manifest_complete():
    from pathlib import Path

    manifest = json.loads((Path(__file__).parents[1] / "ouroboros/weights.json").read_text())
    assert set(manifest["weights"]) == {"A", "B", "C"}
    for arm, entry in manifest["weights"].items():
        assert entry["filename"] == f"ouroboros-{arm}.pt"
        assert len(entry["sha256"]) == 64 and int(entry["sha256"], 16) > 0
        assert entry["bytes"] > 1_000_000

    assert set(manifest["presets"]) == {
        "param-matched",
        "handdrawn",
        "real-v2",
        "stereo-v3",
        "stereo-v4",
        "edge",
    }
    assert manifest["presets"]["param-matched"]["license"] == "MIT"
    for nc_preset in ("handdrawn", "real-v2", "stereo-v3", "stereo-v4", "edge"):
        assert manifest["presets"][nc_preset]["license"] == "CC-BY-NC-4.0"
    for pdata in manifest["presets"].values():
        assert len(pdata["files"]) >= 2
        for fentry in pdata["files"]:
            assert fentry["url"].startswith(
                "https://github.com/yaniguan/ouroboros-ocsr/releases/download/"
            )
            assert len(fentry["sha256"]) == 64 and int(fentry["sha256"], 16) > 0
            assert fentry["bytes"] > 50_000_000
            assert fentry["requires_escnn"] is False


def test_weights_cli_preset_fetch_and_arm_filter(tmp_path, monkeypatch, capsys):
    from ouroboros.weights import main as weights_main

    fetched = []

    def _fake_fetch(entry, directory):
        fetched.append(entry["filename"])
        return directory / entry["filename"]

    monkeypatch.setattr("ouroboros.weights.fetch", _fake_fetch)
    weights_main(["fetch", "--preset", "handdrawn", "--out", str(tmp_path)])
    err = capsys.readouterr().err
    assert "CC-BY-NC-4.0" in err
    assert fetched == ["ouroboros-hd-A.pt", "ouroboros-hd-C-pure.pt"]

    fetched.clear()
    weights_main(["fetch", "--preset", "param-matched", "--arm", "D", "--out", str(tmp_path)])
    err_mit = capsys.readouterr().err
    assert "MIT" in err_mit
    assert fetched == ["ouroboros-pm-D-pure.pt"]
