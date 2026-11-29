"""colab/finetune_stereo.ipynb: in sync with its generator, cells compile, key outputs exist."""

import ast
import json
import runpy
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def notebook(tmp_path_factory):
    root = tmp_path_factory.mktemp("finetune_stereo")
    (root / "scripts").mkdir()
    (root / "colab").mkdir()
    gen = root / "scripts/make_stereo_finetune_nb.py"
    gen.write_text((ROOT / "scripts/make_stereo_finetune_nb.py").read_text(encoding="utf-8"))
    runpy.run_path(str(gen))
    nb = json.loads((root / "colab/finetune_stereo.ipynb").read_text(encoding="utf-8"))
    nbformat.validate(nbformat.from_dict(nb))
    return nb


def _codes(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_committed_stereo_notebook_matches_generator(notebook):
    committed = json.loads((ROOT / "colab/finetune_stereo.ipynb").read_text(encoding="utf-8"))
    pairs = [(c["cell_type"], "".join(c["source"])) for c in notebook["cells"]]
    assert pairs == [(c["cell_type"], "".join(c["source"])) for c in committed["cells"]]


def test_stereo_notebook_cells_compile_and_cover_the_contract(notebook):
    codes = _codes(notebook)
    for src in codes:
        ast.parse(src)
    text = "\n".join(codes)
    for needle in (
        "configs/finetune-stereo.yaml",
        "train.stereo_token_weight",
        "model.stereo_head.loss_weight",
        "loss_curve.csv",
        "stereo_probe_loss",
        "frozen-test-v2/manifest.csv",
        "--fail-on-connectivity",
        "scripts/profile_train.py",
        "nvidia_smi_train.csv",
        "stereo_only_acc",
        "ouroboros_runs",
        "'molblock' in m",
    ):
        assert needle in text, needle
    assert (ROOT / "configs/finetune-stereo.yaml").is_file()
