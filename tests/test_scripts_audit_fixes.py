"""Regression tests for script, pre-commit guard, HPC bounds, and doc link fixes."""

from __future__ import annotations

import re
from pathlib import Path

from scripts import check_no_data

ROOT = Path(__file__).resolve().parents[1]


def test_check_no_data_allows_profiling_charts_and_blocks_leaks() -> None:
    clean = [
        ("benchmarks/rotation/plot.png", 1024),
        ("site/assets/fig.png", 2048),
        ("docs/profiling/charts/throughput.png", 4096),
    ]
    assert check_no_data.violations(clean) == []

    bad = [
        ("docs/profiling/charts/real_sample.png", 1024),
        ("docs/random_plot.png", 1024),
        ("checkpoints/model.pt", 1024),
    ]
    probs = check_no_data.violations(bad)
    assert len(probs) == 3


def test_markdown_local_links_resolve() -> None:
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    md_files = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    missing: list[str] = []
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        # Strip fenced code blocks so example markdown snippets do not false-trigger.
        stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for raw_target in link_re.findall(stripped):
            target = raw_target.strip().split()[0]
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_path = target.split("#", 1)[0]
            if not rel_path:
                continue
            resolved = (md.parent / rel_path).resolve()
            if not resolved.exists():
                missing.append(f"{md.relative_to(ROOT)} -> {raw_target}")
    assert missing == [], f"Broken markdown links: {missing}"
