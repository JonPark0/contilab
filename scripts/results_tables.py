"""Markdown tables of the Results page (docs/wiki/Results.md) from an experiment's results CSV.

    python scripts/results_tables.py docs/assets/results/data/cpu_main.csv           # every table
    python scripts/results_tables.py docs/assets/results/data/cpu_main.csv overview  # one section

Sections: `overview` (final accuracy, mean ± std over seeds), `presets` (per-benchmark metrics), `ranks` (average
ranks, Friedman p and Nemenyi CD across benchmarks). Needs the contilab package (pip install -e .).
"""

from __future__ import annotations

import sys

import pandas as pd

from contilab.report.tables import METHOD_ORDER, only_selected, rank_table, with_labels

PRESETS = {"split_mnist_class": "Split MNIST (Class-IL)", "split_mnist_task": "Split MNIST (Task-IL)",
           "permuted_mnist": "Permuted MNIST (Domain-IL)", "split_cifar10_class": "Split CIFAR-10 (Class-IL)",
           "split_cifar100_class": "Split CIFAR-100 (Class-IL)", "text5_class": "text5 + Pythia-70M (Class-IL)"}
NAMES = {"naive": "Naive", "joint": "Joint", "ewc": "EWC", "lwf": "LwF", "er": "ER", "er_ace": "ER-ACE",
         "derpp": "DER++", "agem": "A-GEM", "gem": "GEM", "lora_per_task": "LoRA-per-task", "olora": "O-LoRA",
         "consolidate:ta": "Task Arithmetic", "consolidate:ties": "TIES", "consolidate:magmax": "MagMax",
         "consolidate:distill": "Multi-teacher distill.", "consolidate:continual_distill": "Continual distill."}
RANK_NAMES = {**NAMES, "consolidate:distill": "Multi-teacher distillation",
              "consolidate:continual_distill": "Continual distillation"}
METRICS = ["acc", "bwt", "learning_acc", "min_acc", "stability_gap"]
COST = ["buffer_bytes", "state_bytes", "wall_time"]


def mb(v: float) -> str:
    return f"{v / 2**20:.2f} MB"


def fmt(metric: str, v: float) -> str:
    if pd.isna(v):
        return "—"
    if metric == "wall_time":
        return f"{v:.0f} s"
    if metric.endswith("_bytes"):
        return "0" if v == 0 else mb(v)
    if metric == "general_ppl_delta":
        return f"{v:+.0f}"
    return f"{v:.3f}"


def label_order(d: pd.DataFrame) -> list[str]:
    rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    labs = list(dict.fromkeys(d.label))
    base = dict(zip(d.label, d.method))
    return sorted(labs, key=lambda l: (rank.get(base[l], 99), labs.index(l)))


def pretty(label: str, method: str) -> str:
    return label.replace(method, NAMES.get(method, method), 1)


def overview(df: pd.DataFrame) -> str:
    d = with_labels(only_selected(df[df.status.isin(["done", "diverged"])]))
    cols = [p for p in PRESETS if p in set(df.preset)]
    out = ["| Method | " + " | ".join(PRESETS[p] for p in cols) + " |", "|---|" + "---|" * len(cols)]
    for lab in label_order(d):
        sub = d[d.label == lab]
        cells = []
        for p in cols:
            s = sub[sub.preset == p]
            ok = s[s.status == "done"].acc.dropna()
            ndiv = int((s.status == "diverged").sum())
            if len(s) == 0:
                cells.append("—")
            elif len(ok) == 0:
                cells.append(f"diverged ({ndiv}/{len(s)})")
            else:
                c = f"{ok.mean():.3f} ± {ok.std(ddof=1) if len(ok) > 1 else 0:.3f}"
                cells.append(c + (f" †{ndiv}" if ndiv else ""))
        out.append(f"| {pretty(lab, sub.method.iloc[0])} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def per_preset(df: pd.DataFrame, preset: str) -> str:
    """Means over seeds; wall time over seeds 0–2 only (later seeds ran in other sessions, see the Results page)."""
    extra = ["general_ppl_delta"] if preset.startswith("text5") else ["recency_bias"] if preset.endswith("_class") else []
    d = with_labels(only_selected(df[(df.preset == preset) & (df.status == "done")]))
    ms = [m for m in METRICS + extra + COST if m in d.columns and d[m].notna().any()]
    out = ["| Method | " + " | ".join(ms) + " |", "|---|" + "---|" * len(ms)]
    for lab in label_order(d):
        sub = d[d.label == lab]
        out.append(f"| {pretty(lab, sub.method.iloc[0])} | "
                   + " | ".join(fmt(m, (sub[sub.seed <= 2] if m == "wall_time" else sub)[m].mean()) for m in ms) + " |")
    return "\n".join(out)


def ranks(df: pd.DataFrame) -> str:
    _, st = rank_table(df)
    rows = sorted(st["avg_ranks"].items(), key=lambda kv: kv[1])
    out = ["| Rank | Method |", "|---|---|"] + [f"| {r:.1f} | {RANK_NAMES.get(m, m)} |" for m, r in rows]
    return "\n".join(out) + f"\n\nFriedman p = {st['friedman_p']:.2g}, Nemenyi CD = {st['cd']:.2f} (α = 0.05)"


def main(argv: list[str]) -> None:
    if not argv:
        sys.exit(__doc__)
    df = pd.read_csv(argv[0])
    which = argv[1] if len(argv) > 1 else "all"
    if which in ("all", "overview"):
        print("## Accuracy overview\n\n" + overview(df) + "\n")
    if which in ("all", "presets"):
        for p in (p for p in PRESETS if p in set(df.preset)):
            print(f"### {PRESETS[p]}\n\n" + per_preset(df, p) + "\n")
    if which in ("all", "ranks") and df.preset.nunique() >= 2:
        print("## Ranks\n\n" + ranks(df))


if __name__ == "__main__":
    main(sys.argv[1:])
