"""Plot measured file-size/utility frontiers for the structured-consumer study."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/vldb/structured_consumers_20261124"
INDEX = ROOT / "docs/vldb/era_same_file_reanalysis_20261119_v2_artifacts/main_existing_files_candidates_5828.csv"
PANELS = [
    ("MITBIH", "shape", "MIT-BIH ECG  /  convolutional classification", "Balanced accuracy (%)"),
    ("WeakShape", "shape", "WeakShape  /  convolutional classification", "Balanced accuracy (%)"),
    ("RespirationExternal", "temporal", "BIDMC respiration  /  multiscale rate estimation", "MAE (breaths/min)"),
    ("WeakPeriod", "temporal", "WeakPeriod  /  multiscale rate estimation", "MAE (cycles/min)"),
    ("MITBIH", "mixed", "MIT-BIH ECG  /  two-view supervised retrieval", "mAP@10 (%)"),
]


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def frontier(points, higher):
    best = -np.inf
    kept = []
    for x, score in sorted(points, key=lambda p: (p[0], -p[1] if higher else p[1])):
        utility = score if higher else -score
        if utility > best + 1e-12:
            kept.append((x, score))
            best = utility
    return np.array(kept).T


def main():
    meta = {r["condition_id"]: r for r in load_csv(INDEX) if r["expanded_pool_member"] == "True"}
    scored = {name: load_csv(OUT / (name + "_scores.csv")) for name in ("shape", "temporal", "mixed")}
    fig, grid = plt.subplots(5, 2, figsize=(10.5, 13.5), layout="constrained")
    for axes, (dataset, kind, title, metric) in zip(grid, PANELS):
        data = [r for r in scored[kind] if r["dataset"] == dataset]
        higher = kind != "temporal"
        multiplier = 100 if higher else 1
        for ax, backend in zip(axes, ("sz3", "zfp")):
            rows = [r for r in data if r["backend"] == backend]
            assert len(rows) == 280
            last = max(int(meta[r["condition_id"]]["full_bytes"]) for r in rows) / 1024
            for pool, color, ls, z in (("expanded_pool_member", "#bc582c", "-", 2), ("e_pool_member", "#205b85", "--", 3)):
                points = [(int(meta[r["condition_id"]]["full_bytes"]) / 1024, multiplier * float(r["score"]))
                          for r in rows if meta[r["condition_id"]][pool] == "True"]
                x, y = frontier(points, higher)
                ax.step(np.r_[x, last], np.r_[y, y[-1]], where="post", color=color, ls=ls, lw=1.65, zorder=z)
                ax.plot(x, y, "o", ms=3, mfc="white", mec=color, mew=.8, zorder=z)
            ax.axhline(multiplier * float(rows[0]["raw_score"]), color="#777", ls=":", lw=1.1)
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            if dataset == "WeakPeriod":
                ax.set_yscale("symlog", linthresh=.01)
                ax.set_yticks([0, .01, .1, 1, 10], labels=["0", ".01", ".1", "1", "10"])
            ax.grid(axis="both", alpha=.17)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylabel(metric)
            ax.set_title(title + "  ·  " + backend.upper(), loc="left", fontsize=9, weight="bold")
            ax.tick_params(labelsize=8)
    for ax in grid[-1]:
        ax.set_xlabel("Complete-file budget (KiB, log scale)")
    fig.suptitle("Downstream performance within each storage budget\n"
                 "Blue dashed: dense E-only     Orange: expanded E / ER / EA / ERA     Dotted: uncompressed input",
                 fontsize=12, weight="medium")
    fig.savefig(OUT / "task_frontiers.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
