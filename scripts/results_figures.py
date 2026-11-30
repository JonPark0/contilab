"""Figures of the Results page from an experiment directory (needs the run directories with their raw logs, which
`runs/` keeps only on the machine that ran them; the CSVs in docs/assets/results/data are not enough).

    python scripts/results_figures.py runs/cpu_main docs/assets/results [split_mnist_class]

Writes into the output directory:
  cd_diagram.png                     average ranks across benchmarks with the Nemenyi critical difference
  <preset>_stream_curves.png         continual evaluation of seed 0 of each method
  <preset>_acc_heatmap.png           accuracy matrices of seed 0 of each method
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

from contilab.report import figures
from contilab.report.render import _representatives
from contilab.report.tables import rank_table


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        sys.exit(__doc__)
    exp, out = Path(argv[0]), Path(argv[1])
    preset = argv[2] if len(argv) > 2 else "split_mnist_class"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(exp / "results.csv")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        written = []
        if df.preset.nunique() >= 2:
            _, st = rank_table(df, "acc")
            if figures.cd_diagram(st["avg_ranks"], st["cd"], tmp):
                written.append(("cd_diagram.png", "cd_diagram.png"))
        runs = _representatives(exp, df, preset)
        if figures.stream_curves(runs, tmp):
            written.append(("stream_curves.png", f"{preset}_stream_curves.png"))
        if figures.acc_heatmap(runs, tmp):
            written.append(("acc_heatmap.png", f"{preset}_acc_heatmap.png"))
        for src, dst in written:
            shutil.copyfile(tmp / src, out / dst)
            print("wrote", out / dst)


if __name__ == "__main__":
    main(sys.argv[1:])
