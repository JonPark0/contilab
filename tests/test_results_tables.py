"""The Results page's generated tables match the per-run CSVs (scripts/results_tables.py, scripts/paired_tests.py)."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "assets" / "results" / "data"
PAGE = (ROOT / "docs" / "wiki" / "Results.md").read_text()


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rows(markdown: str) -> list[str]:
    return [l for l in markdown.splitlines() if l.startswith("| ") and not l.startswith(("| Method", "| Rank"))]


def test_overview_and_benchmark_tables_match_the_csv():
    t = _load("results_tables")
    df = pd.read_csv(DATA / "cpu_main.csv")
    rows = _rows(t.overview(df)) + [r for p in t.PRESETS for r in _rows(t.per_preset(df, p))] + _rows(t.ranks(df))
    assert len(rows) == 16 + 6 * 16 + 16
    assert [r for r in rows if r not in PAGE] == []  # rerun scripts/results_tables.py after the CSV changes
    full = pd.read_csv(DATA / "cpu_text5_full.csv")
    assert [r for r in _rows(t.per_preset(full, "text5_class")) if r not in PAGE] == []


def test_paired_test_table_matches_the_csv():
    pt = _load("paired_tests")
    df = pd.read_csv(DATA / "cpu_main.csv")
    rows = [pt.row(df, *p) for p in pt.PAIRS]
    section = PAGE[PAGE.index("### Paired tests"):PAGE.index("## Findings")]
    assert rows == [l for l in section.splitlines() if l.startswith("| ") and not l.startswith("| Benchmark")]


def test_p_values_round_half_up():
    pt = _load("paired_tests")
    assert [pt.sig2(p) for p in (0.03125, 0.0625, 0.4375, 1.0)] == ["0.031", "0.063", "0.44", "1"]
