"""Plot the measured storage/utility curves on the MIT-BIH validation split."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "structured_consumers_20261124"))
from plot_frontiers import frontier, load_csv

OUT = Path(__file__).resolve().parents[3] / "docs/vldb/published_consumers_20261125"
MODELS = [
    ("mlp", "MLP classification", "Balanced accuracy (%)", 100),
    ("shape", "MiniRocket classification", "Balanced accuracy (%)", 100),
    ("ts2vec", "TS2Vec retrieval", "mAP@10", 1),
]


def main():
    fig, grid = plt.subplots(3, 2, sharex=True, sharey="row", figsize=(9.2, 8))
    for axes, (stem, name, ylabel, scale) in zip(grid, MODELS):
        data = load_csv(OUT / f"{stem}_scores.csv")
        for ax, backend in zip(axes, ("sz3", "zfp")):
            rows = [r for r in data if r["dataset"] == "MITBIH" and r["backend"] == backend]
            e_rows = [r for r in rows if r["family"] in {"E", "lossless"}]
            if len(e_rows) != 145 or len(rows) != 280:
                raise ValueError(f"Unexpected number of files for {name} and {backend}")
            max_size = max(int(r["full_bytes"]) for r in rows) / 1024
            for pool, color, style in ((rows, "#ad5319", "-"), (e_rows, "#175984", "--")):
                points = [(int(r["full_bytes"]) / 1024, scale * float(r["score"])) for r in pool]
                x, y = frontier(points, higher=True)
                ax.step(np.r_[x, max_size], np.r_[y, y[-1]], where="post", c=color, ls=style, lw=2)
            ax.axhline(scale * float(rows[0]["raw_score"]), c="#5a626b", ls=":", lw=1.5)
            ax.set_title(f"{name}  ·  {backend.upper()}", loc="left", fontsize=11)
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16, 32, 64]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.grid(alpha=.18)
            ax.spines[["right", "top"]].set_visible(False)
        axes[0].set_ylabel(ylabel)
    for ax in grid[-1]:
        ax.set_xlabel("Complete-file budget (KiB)")
    fig.suptitle("MIT-BIH validation  ·  Best score within each storage budget", fontsize=14, y=.98)
    handles = [
        Line2D([], [], c="#175984", ls="--", lw=2, label="E-only"),
        Line2D([], [], c="#ad5319", lw=2, label="E / ER / EA / ERA"),
        Line2D([], [], c="#5a626b", ls=":", lw=1.5, label="Uncompressed input"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .947), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .9), h_pad=1.5, w_pad=1.2)
    fig.savefig(OUT / "mitbih_model_frontiers.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
