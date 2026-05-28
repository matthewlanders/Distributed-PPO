from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def collect(summary_path):
    if not os.path.isfile(summary_path):
        return []
    d = json.load(open(summary_path))
    out = []
    for k, v in d.items():
        m = re.match(r"batch(\d+)_p99_ms$", k)
        if m:
            out.append((int(m.group(1)), float(v)))
    return sorted(out)


def main(results_dir="results",
         out="results/inference_latency.png",
         exclude_batch_at_or_above=256):
    base = collect(f"{results_dir}/stage5_infer_latency_baseline.summary.json")
    opt = collect(f"{results_dir}/stage5_infer_latency_opt.summary.json")
    base = [(b, p) for b, p in base if b < exclude_batch_at_or_above]
    opt = [(b, p) for b, p in opt if b < exclude_batch_at_or_above]
    if not base or not opt:
        print("no Stage 5 summaries found"); return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    xb, yb = zip(*base); xo, yo = zip(*opt)
    ax.plot(xb, yb, "o-", color="tab:gray",  lw=2.2, ms=8, label="baseline")
    ax.plot(xo, yo, "o-", color="tab:green", lw=2.2, ms=8, label="optimized")

    ax.set_xscale("log", base=2)
    ax.set_xticks([b for b, _ in base])
    ax.set_xticklabels([str(b) for b, _ in base])
    ax.set_xlabel("batch size")
    ax.set_ylabel("p99 latency (ms)")
    ax.set_ylim(0, max(yb) * 1.15)
    ax.legend(loc="upper left", frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    Path(os.path.dirname(out)).mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
