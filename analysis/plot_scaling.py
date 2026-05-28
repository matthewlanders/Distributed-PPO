from __future__ import annotations

import glob
import json
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_points(results_dir="results"):
    pts = []
    for f in sorted(glob.glob(f"{results_dir}/stage3_ddp_n*.summary.json")):
        m = re.search(r"_n(\d+)\.summary", f)
        if not m:
            continue
        pts.append((int(m.group(1)), float(json.load(open(f))["throughput/sps"])))
    return sorted(pts)


def main(results_dir="results",
         out="results/scaling.png"):
    pts = load_points(results_dir)
    if not pts:
        print(f"no Stage-3 summaries found in {results_dir}"); return
    ns = [n for n, _ in pts]
    sps = [s for _, s in pts]
    sps1 = sps[0]
    eff = [(s / sps1) / n for n, s in pts]
    ideal = [sps1 * n for n in ns]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = list(range(len(ns)))
    bars = ax.bar(x, sps, width=0.55, color="tab:blue", zorder=2)
    ax.plot(x, ideal, "--", color="gray", lw=1.4, label="ideal (linear)", zorder=3)

    for xi, s, e in zip(x, sps, eff):
        ax.text(xi, s + max(sps) * 0.02, f"{e:.0%}",
                ha="center", va="bottom", fontsize=12, fontweight="bold", color="tab:blue")

    ax.set_xticks(x); ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("GPUs")
    ax.set_ylabel("samples / sec")
    ax.set_ylim(0, max(ideal) * 1.18)
    ax.legend(loc="upper left", frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    fig.tight_layout()
    Path(os.path.dirname(out)).mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")
    for n, s, e in zip(ns, sps, eff):
        print(f"  N={n}: {s:,.0f} SPS  efficiency {e:.0%}")


if __name__ == "__main__":
    main()
