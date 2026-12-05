"""Fine-tuning data size vs. epistemic diversity, one panel per seed.

Reads results/clusters_*seed<k>/<topic>.parquet (base + ft1k/ft5k/ft10k pooled per topic),
rarefies every condition in a topic to that topic's lowest sample coverage C* (within the seed),
and computes Hill-Shannon diversity D1 with the exact interpolation from utils.py
(same as D1_exact in cluster_claims.ipynb).

Output: results/diversity_vs_size_per_seed.csv and results/diversity_vs_size_per_seed.png
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import coverage_observed, exact_rarefied_hsd, hill_shannon_at

RESULTS = Path(__file__).parent / "results"
LEVELS = ["base", "ft1k", "ft5k", "ft10k"]
LABELS = ["base", "1k", "5k", "10k"]
SEEDS = [1, 2]          # seeds reported in the paper

rows = []
for folder in sorted(RESULTS.glob("clusters_*seed*")):
    seed = int(re.search(r"seed(\d+)", folder.name).group(1))
    if seed not in SEEDS:
        continue
    for f in sorted(folder.glob("*.parquet")):
        if f.stem.endswith("_checkpoint"):
            continue
        g = pd.read_parquet(f)
        counts = {c: d.cluster.value_counts().values for c, d in g.groupby("cond")}
        cov = {c: coverage_observed(x) for c, x in counts.items()}
        target = min(cov.values())
        for c, x in counts.items():
            rows.append({"seed": seed, "topic": g.topic.iloc[0], "cond": c,
                         "n_claims": int(x.sum()), "n_classes": len(x),
                         "coverage": cov[c], "target_coverage": target,
                         "D1": exact_rarefied_hsd(x, target),
                         "D1_observed": hill_shannon_at(x, x.sum())})

div = pd.DataFrame(rows)
div.to_csv(RESULTS / "diversity_vs_size_per_seed.csv", index=False)

seeds = sorted(div.seed.unique())
x = np.arange(len(LEVELS))
panels = [(f"Seed {s}", div[div.seed == s]) for s in seeds]
panels.append(("Mean of seeds", div.groupby(["topic", "cond"], as_index=False).D1.mean()))
fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.2), sharey=True)
for ax, (title, d) in zip(axes, panels):
    pt = d.pivot_table(index="topic", columns="cond", values="D1")[LEVELS]
    for _, r in pt.iterrows():
        ax.plot(x, r.values, color="0.82", lw=1, zorder=1)
    mean, sem = pt.mean(), pt.sem()
    ax.errorbar(x, mean, yerr=1.96 * sem, color="#2a6fdb", marker="o", lw=2.5,
                capsize=4, zorder=3, label="mean over topics ± 95% CI")
    for xi, m in zip(x, mean):
        ax.annotate(f"{m:.0f}", (xi, m), textcoords="offset points", xytext=(8, 4), fontsize=9)
    ax.set_xticks(x, LABELS)
    ax.set_title(title)
    ax.set_xlabel("fine-tuning data size")
    ax.grid(axis="y", alpha=0.3)
np.atleast_1d(axes)[0].set_ylabel("Hill–Shannon diversity D1 (rarefied to C*)")
np.atleast_1d(axes)[0].legend(loc="upper right", fontsize=8)
fig.suptitle("Fine-tuning data size vs. epistemic diversity (grey: individual topics)")
plt.tight_layout()
plt.savefig(RESULTS / "diversity_vs_size_per_seed.png", dpi=200)

print(div.pivot_table(index="seed", columns="cond", values="D1", aggfunc="mean")[LEVELS].round(1))
print("\nclaims per condition (mean over topics):")
print(div.pivot_table(index="seed", columns="cond", values="n_claims", aggfunc="mean")[LEVELS].round(0))
