from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from drl.metrics import PIPELINE_BUCKETS


def main(results_dir="results",
         out="results/attribution.png"):
    cfgs = [
        ("stage1_ppo_envpool.summary.json", "Sync PPO\n1 GPU"),
        ("stage2_appo.summary.json",        "Async PPO + V-trace\n(actor/learner)"),
        ("stage3_ddp_n4.summary.json",      "Sync PPO + DDP\n4 GPUs"),
    ]
    rows = []
    for fname, label in cfgs:
        p = f"{results_dir}/{fname}"
        if not os.path.isfile(p):
            continue
        d = json.load(open(p))
        if not any(b in d for b in PIPELINE_BUCKETS):
            continue
        rows.append((label, [float(d.get(b, 0.0)) for b in PIPELINE_BUCKETS]))

    if not rows:
        print("no summaries with attribution found"); return

    labels = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"]
    bottom = [0.0] * len(rows)
    for i, bucket in enumerate(PIPELINE_BUCKETS):
        vals = [r[1][i] * 100 for r in rows]
        ax.bar(labels, vals, bottom=bottom, color=colors[i], label=bucket, width=0.55)
        bottom = [b + v for b, v in zip(bottom, vals)]

    ax.set_ylabel("% of wall-clock")
    ax.set_ylim(0, 100)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    Path(os.path.dirname(out)).mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
