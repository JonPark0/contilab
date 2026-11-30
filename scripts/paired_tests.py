"""Exact paired Wilcoxon tests over seeds, as rows of the Results page table "Paired tests on the MNIST benchmarks".

    python scripts/paired_tests.py docs/assets/results/data/cpu_main.csv                          # the page's pairs
    python scripts/paired_tests.py docs/assets/results/data/cpu_main.csv permuted_mnist,er,er_ace  # extra pairs

Seed i of method A is paired with seed i of method B; done and diverged runs count, like the overview. "Seeds where
B is higher" counts the pairs with B > A. With 6 pairs the smallest two-sided p is 0.031. Needs pandas and scipy.
"""

from __future__ import annotations

import sys
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd
from scipy import stats

NAMES = {"naive": "Naive", "joint": "Joint", "ewc": "EWC", "lwf": "LwF", "er": "ER", "er_ace": "ER-ACE",
         "derpp": "DER++", "agem": "A-GEM", "gem": "GEM", "lora_per_task": "LoRA-per-task", "olora": "O-LoRA",
         "consolidate:ta": "Task Arithmetic", "consolidate:ties": "TIES", "consolidate:magmax": "MagMax",
         "consolidate:distill": "Multi-teacher distill.", "consolidate:continual_distill": "Continual distill."}
BENCH = {"split_mnist_class": "Split MNIST Class-IL", "split_mnist_task": "Split MNIST Task-IL",
         "permuted_mnist": "Permuted MNIST"}
_CLS, _TASK, _PERM = "split_mnist_class", "split_mnist_task", "permuted_mnist"
# the rows of the Results page, in its order
PAIRS = [
    (_CLS, "naive", "ewc"), (_CLS, "ewc", "lwf"), (_CLS, "lwf", "er"), (_CLS, "er", "derpp"), (_CLS, "derpp", "joint"),
    (_CLS, "consolidate:distill", "derpp"), (_CLS, "consolidate:distill", "er"),
    (_CLS, "consolidate:ta", "consolidate:ties"), (_CLS, "naive", "consolidate:continual_distill"),
    (_CLS, "er", "er_ace"), (_CLS, "agem", "gem"), (_CLS, "er", "gem"), (_CLS, "derpp", "gem"), (_CLS, "er_ace", "gem"),
    (_CLS, "derpp", "er_ace"), (_CLS, "consolidate:distill", "gem"), (_CLS, "consolidate:distill", "er_ace"),
    (_CLS, "consolidate:ties", "consolidate:magmax"), (_CLS, "lora_per_task", "olora"),
    (_TASK, "lwf", "derpp"), (_TASK, "er", "er_ace"), (_TASK, "lora_per_task", "olora"),
    (_PERM, "naive", "ewc"), (_PERM, "ewc", "lwf"), (_PERM, "naive", "lwf"), (_PERM, "naive", "consolidate:continual_distill"),
    (_PERM, "consolidate:distill", "naive"), (_PERM, "consolidate:distill", "consolidate:continual_distill"),
    (_PERM, "agem", "er"), (_PERM, "consolidate:ta", "consolidate:ties"),
    (_PERM, "er", "er_ace"), (_PERM, "er_ace", "derpp"), (_PERM, "agem", "gem"), (_PERM, "consolidate:ties", "consolidate:magmax"),
    (_PERM, "naive", "consolidate:magmax"), (_PERM, "ewc", "consolidate:magmax"), (_PERM, "lora_per_task", "olora"),
]


def sig2(p: float) -> str:
    """Two significant digits, halves rounded up (0.0625 -> 0.063), whatever float noise the scipy version adds."""
    d = Decimal(repr(round(float(p), 12)))
    if d == 0:
        return "0"
    r = d.quantize(Decimal(1).scaleb(d.adjusted() - 1), rounding=ROUND_HALF_UP)
    return f"{r.normalize():f}"


def row(df: pd.DataFrame, preset: str, a: str, b: str) -> str:
    A = df[(df.preset == preset) & (df.method == a)].set_index("seed").acc
    B = df[(df.preset == preset) & (df.method == b)].set_index("seed").acc
    s = sorted(set(A.index) & set(B.index))
    d = (B[s] - A[s]).to_numpy()
    p = stats.wilcoxon(d, method="exact").pvalue if (d != 0).any() else 1.0
    return (f"| {BENCH.get(preset, preset)} | {NAMES.get(a, a)} vs {NAMES.get(b, b)} | {A[s].mean():.3f} / {B[s].mean():.3f} "
            f"| {(d > 0).sum()} / {len(s)} | {sig2(p)} |")


def main(argv: list[str]) -> None:
    if not argv:
        sys.exit(__doc__)
    df = pd.read_csv(argv[0])
    df = df[df.status.isin(["done", "diverged"])]
    pairs = [tuple(x.split(",")) for x in argv[1:]] or PAIRS
    print("| Benchmark | A vs B | Mean ACC (A / B) | Seeds where B is higher | p |\n|---|---|---|---|---|")
    for p, a, b in pairs:
        print(row(df, p, a, b))


if __name__ == "__main__":
    main(sys.argv[1:])
