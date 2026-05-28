from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def trace(csv_path):
    t, r = [], []
    if not os.path.isfile(csv_path):
        return np.array([]), np.array([])
    for row in csv.DictReader(open(csv_path)):
        try:
            t.append(float(row["throughput/elapsed_s"]))
            r.append(float(row["charts/mean_episodic_return"]))
        except (ValueError, KeyError):
            continue
    arr_t, arr_r = np.array(t), np.array(r)
    keep = arr_r == arr_r
    return arr_t[keep], arr_r[keep]


def cross(summary_path):
    if not os.path.isfile(summary_path):
        return None
    return json.load(open(summary_path)).get("time_to_target_s")


def main(results_dir="results", target=30.0,
         out="results/learning_curves.png"):
    cfgs = [
        ("ttt2_n1_base_n1",     "1 GPU, batch 32k",     "tab:blue",  "-"),
        ("ttt_final_4gpu_n4",   "4 GPUs, batch 131k",   "tab:gray",  "--"),
        ("ttt2_n4_strong64_n4", "4 GPUs, batch 32k",    "tab:green", "-"),
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.axhline(target, color="black", lw=0.8, alpha=0.4, ls=":")

    for stem, label, color, ls in cfgs:
        t, r = trace(f"{results_dir}/{stem}.csv")
        if t.size < 2:
            continue
        ax.plot(t, r, color=color, ls=ls, lw=2.2, label=label)
        x = cross(f"{results_dir}/{stem}.summary.json")
        if x is not None:
            ax.plot([x], [target], "o", color=color, ms=9, mec="white", mew=1.2, zorder=5)
            ax.text(x, target + 2.5, f"{x:.0f}s",
                    color=color, fontsize=11, fontweight="bold", ha="center")

    ax.set_xlabel("seconds")
    ax.set_ylabel("Breakout return")
    ax.set_xlim(0, 650)
    ax.set_ylim(0, 36)
    ax.legend(loc="upper left", frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    Path(os.path.dirname(out)).mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
