"""Phase 0 audit for extended SMILES (#158): which share of misses involves R-groups,
attachment points or abbreviations? Also reports the stereo-only error pool (#157).

    python scripts/audit_rgroup_failures.py \
        --preds pmc_val=runs/ideas/pmc_val_v2A_greedy.csv \
        --preds subset100=runs/ideas/subset100_v2A_greedy.csv \
        --gate-input subset100 --json benchmarks/rgroup-audit/v2A_greedy_audit.json \
        --md benchmarks/rgroup-audit/README_table.md

Inputs are prediction CSVs of ``scripts/predict_real.py`` (``id,gold,pred,subset``). Categories
and the gate are defined in ``ouroboros.eval.failure_audit``. Paths under ``frozen-test`` are
refused: this audit must not rescore the locked holdout.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from ouroboros.eval.failure_audit import (
    CATEGORIES,
    audit_rows,
    phase0_decision,
    stereo_error_pool,
    summarize,
)

_SHORT = {
    "invalid": "invalid",
    "rgroup_in_gold": "R in gold",
    "abbreviation_in_pred": "alias in pred",
    "stereo_only": "stereo only",
    "abbreviation_group_error": "abbrev. group",
    "other_constitution": "other",
}


def _pct(x: float) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def _clean(x):
    """NaN -> None so the JSON stays standard."""
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def markdown_table(results: dict) -> str:
    head = ["Input", "Subset", "n", "Misses", *[_SHORT[c] for c in CATEGORIES],
            "R-group share of misses", "Fixed by alias expansion"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, res in results["inputs"].items():
        for subset, s in res["summary"].items():
            cells = [name, subset, str(s["n"]), str(s["n_misses"])]
            cells += [str(s["categories"][c]) for c in CATEGORIES]
            cells += [f"{_pct(s['rgroup_share_of_misses'])} ({s['rgroup_pool']})",
                      str(s["expansion_recovers"])]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preds", action="append", required=True, help="NAME=PATH (repeatable)")
    ap.add_argument("--gate-input", default=None, help="input whose ACS/USPTO rows feed the gate")
    ap.add_argument("--gate-subsets", default="ACS,USPTO")
    ap.add_argument("--json", required=True)
    ap.add_argument("--md", default=None)
    a = ap.parse_args(argv)

    results: dict = {"inputs": {}}
    for spec in a.preds:
        name, _, path = spec.partition("=")
        if not path:
            ap.error(f"--preds expects NAME=PATH, got {spec!r}")
        if "frozen-test" in path or "frozen_test" in path:
            ap.error("refusing to audit frozen-test predictions")
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        audited = audit_rows(rows)
        summary = summarize(audited)
        pools = {k: stereo_error_pool(audited, k) for k in summary}
        results["inputs"][name] = {
            "path": path,
            "n_rows": len(rows),
            "summary": summary,
            "stereo_error_pool": pools,
            "misses": [r for r in audited if r["category"] not in ("exact",)],
        }
    if a.gate_input:
        subsets = [s for s in a.gate_subsets.split(",") if s]
        results["phase0"] = phase0_decision(
            results["inputs"][a.gate_input]["summary"], subsets=subsets
        )
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(_clean(results), indent=2) + "\n", encoding="utf-8")
    table = markdown_table(results)
    if a.md:
        Path(a.md).write_text(table, encoding="utf-8")
    print(table)
    if "phase0" in results:
        print(json.dumps(results["phase0"], indent=2))
    for name, res in results["inputs"].items():
        print(name, "stereo pool:", json.dumps(_clean(res["stereo_error_pool"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
