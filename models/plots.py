"""Performance chart (Modeling role). Dataset visuals from the Data role can live in this file too."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg

MODELS = {"Ridge": ("#7a7a7a", "s"), "LogisticRegression": ("#7a7a7a", "s"),
          "RandomForest": ("#1f5fbf", "o")}


def performance_chart(res, path):
    """Gain over the STRONGEST reference baseline for every unit, with 95% bootstrap CI on the Random Forest.

    Rating: R2 gain (reference = genre-mean in Games / Nongames, plain mean in genres).
    Install: macro-F1 gain over the better of chance and genre-majority.
    Dashed lines = required gain. A model counts only if its dot is right of the line AND its interval stays above 0.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    spec = [("rating", [(cfg.MIN_R2_GAIN_GROUP, "required (group models)"), (cfg.MIN_R2_GAIN_GENRE, "required (genre models)")],
             "Ratings: R2 gain over strongest baseline"),
            ("install", [(cfg.MIN_F1_GAIN, "required")], "Install tier: macro-F1 gain over strongest baseline")]
    for ax, (task, lines, title) in zip(axes, spec):
        d = res[(res["task"] == task) & (res["model"] != "-") & (~res["is_baseline"].fillna(False).astype(bool))].copy()
        if d.empty:
            ax.set_title(title + " (no models)")
            continue
        d["unit"] = np.where(d["level"] == "group", d["category"] + " (all)", d["category"] + " / " + d["genre"])
        d["_not_group"] = d["level"] != "group"
        units = d.drop_duplicates("unit").sort_values(["category", "_not_group", "genre"])["unit"].tolist()[::-1]
        pos = {u: i for i, u in enumerate(units)}
        for name, (color, mark) in MODELS.items():
            m = d[d["model"] == name]
            if m.empty:
                continue
            y = m["unit"].map(pos) + (0 if name == "RandomForest" else -0.2)
            label = "Linear model (Ridge / Logistic)" if name in ("Ridge", "LogisticRegression") else name
            ax.scatter(m["gain"], y, color=color, marker=mark, s=28, label=label, zorder=3)
            if name == "RandomForest":
                ax.hlines(y, m["gain_ci_low"], m["gain_ci_high"], color=color, lw=1.4, alpha=0.7, zorder=2)
        ax.axvline(0, color="black", lw=0.8)
        for k, (x, lab) in enumerate(lines):
            ax.axvline(x, color="crimson", ls="--" if k == 0 else ":", lw=1, label=lab)
        ax.set_yticks(range(len(units)))
        ax.set_yticklabels(units, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.25)
    h, l = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    seen = dict(zip(l + l2, h + h2))
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle("Held-out gain over the strongest baseline (bars on Random Forest = 95% bootstrap CI)", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion_chart(cm, path):
    """Group install models: each row shows how the apps of one actual tier were predicted."""
    cats = list(cm["category"].unique())
    fig, axes = plt.subplots(1, len(cats), figsize=(6 * len(cats), 5.2), squeeze=False)
    for ax, cat in zip(axes[0], cats):
        m = cm[cm["category"] == cat].pivot(index="actual", columns="predicted", values="n_apps")
        m = m.reindex(index=cfg.TIER_LABELS, columns=cfg.TIER_LABELS)
        share = m.div(m.sum(axis=1).replace(0, np.nan), axis=0).to_numpy(float)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(share):
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white" if v > 0.5 else "black")
        ax.set_xticks(range(len(cfg.TIER_LABELS)), cfg.TIER_LABELS)
        ax.set_yticks(range(len(cfg.TIER_LABELS)), cfg.TIER_LABELS)
        ax.set_xlabel("Predicted tier")
        ax.set_ylabel("Actual tier")
        ax.set_title(f"{cat}: share of each actual tier")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
