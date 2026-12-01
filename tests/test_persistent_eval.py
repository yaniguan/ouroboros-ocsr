import json

import pytest
import torch

from ouroboros.eval.evaluate import run_eval


class Dataset:
    def __init__(self):
        self.reads = 0

    def __len__(self):
        return 3

    def __getitem__(self, i):
        self.reads += 1
        return {"image": torch.full((1, 4, 4), i / 3)}

    def meta(self, i):
        return {"smiles": "CCCCC"}

    def identity(self):
        return {"fixture": "three-pentanes"}


def test_evaluation_recovers_completed_batches_and_rejects_changed_identity(tmp_path):
    calls = []

    def interrupted(images):
        calls.append(len(images))
        if len(calls) == 2:
            raise RuntimeError("disconnect")
        return ["CCCCC"] * len(images)

    kwargs = dict(
        sets={"synth": (Dataset(), "rendered"), "real": (Dataset(), "real")},
        out_dir=tmp_path,
        batch_size=2,
        angles=[0, 90],
        n_boot=10,
        identity={"checkpoint": "one"},
    )
    with pytest.raises(RuntimeError, match="disconnect"):
        run_eval(interrupted, **kwargs)
    assert len(list((tmp_path / "batches").glob("*.json"))) == 1
    assert sum(ds.reads for ds, _ in kwargs["sets"].values()) == 2
    calls.clear()

    def resumed(images):
        calls.append(len(images))
        return ["CCCCC"] * len(images)

    summary = run_eval(resumed, **kwargs)
    assert sum(ds.reads for ds, _ in kwargs["sets"].values()) == 8
    assert len(calls) == 7  # 2 sets x 2 angles x 2 batches, one already completed
    assert len(summary["entries"]) == 4
    assert all(e["exact"] == 1 for e in summary["entries"])
    original = (tmp_path / "predictions.jsonl").read_bytes()
    assert json.dumps(run_eval(resumed, **kwargs), sort_keys=True) == json.dumps(
        summary, sort_keys=True
    )
    assert len(calls) == 7
    assert sum(ds.reads for ds, _ in kwargs["sets"].values()) == 8
    assert (tmp_path / "predictions.jsonl").read_bytes() == original
    with pytest.raises(ValueError, match="identity changed"):
        run_eval(resumed, **{**kwargs, "identity": {"checkpoint": "two"}})


