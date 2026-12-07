"""Figures for the Results role: importance heatmaps and the group comparison chart."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from interpret import FEATURES, LABELS, TASKS, unit_label


def importance_heatmap(stab, task, out_dir):
    d = stab[stab["task"] == task]
    if d.empty:
        return False
    d = d.assign(unit=[unit_label(r.category, r.genre, r.level) for r in d.itertuples()],
                 grp=(d["level"] != "group"))
    order = d.drop_duplicates("unit").sort_values(["grp", "category", "genre"])["unit"].tolist()
    pivot = d.pivot_table(index="unit", columns="feature", values="share_pct").reindex(order)
    cols = [c for c in FEATURES + ["genre"] if c in pivot.columns]
    pivot = pivot[cols].rename(columns=LABELS)
    fig, ax = plt.subplots(figsize=(1.3 * len(pivot.columns) + 3, 0.4 * len(pivot) + 2))
    im = ax.imshow(pivot.values, cmap="Blues", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 55 else "black")
    ax.set_title(f"Importance share (%), {TASKS[task].lower()} models that passed the baseline rules")
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / f"importance_{task}.png", dpi=160)
    plt.close(fig)
    return True


def group_comparison_figure(comps, out_dir):
    if comps.empty:
        return False
    comps = comps.assign(task=comps["task"].fillna(""))
    panels = list(comps.groupby(["comparison", "task"], sort=False))
    ncol = 2
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 3.6 * nrow), squeeze=False)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    for ax, ((name, task), g) in zip(axes.ravel(), panels):
        g = g.assign(m=g[["share_a", "share_b"]].max(axis=1)).sort_values("m")
        y = np.arange(len(g))
        a, b = g["label_a"].iloc[0], g["label_b"].iloc[0]
        ax.barh(y + 0.2, g["share_a"] * 100, 0.4, color="#2b6cb0", label=a)
        ax.barh(y - 0.2, g["share_b"] * 100, 0.4, color="#b0b0b0", label=b)
        for yi, differs, top in zip(y, g["differs"], g["m"] * 100):
            if bool(differs):
                ax.text(top + 1, yi, "differs", va="center", fontsize=7, color="crimson")
        ax.set_xlim(0, g["m"].max() * 100 * 1.22)   # room for the "differs" labels
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS.get(f, f) for f in g["feature"]], fontsize=8)
        ax.set_xlabel("Importance share (%)")
        ax.set_title(f"{name}" + (f" ({TASKS.get(task, task)})" if task else ""), fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Importance shares compared. 'differs' = gap above 2x split-to-split noise", fontsize=10)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "group_comparison.png", dpi=150)
    plt.close(fig)
    return True
