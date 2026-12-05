"""Tables for the Data role: descriptive table and dataset profile."""
import numpy as np
import pandas as pd
import config as cfg

UNIT_KEYS = ["category", "genre"]


def descriptive_table(eligible):
    """Step 2: descriptive statistics per genre, plus observed ads / IAP comparisons."""
    rows = []
    for (cat, genre), g in eligible.groupby(UNIT_KEYS):
        row = {"category": cat, "genre": genre, "n_apps": len(g),
               "mean_score": g["score"].mean(), "median_score": g["score"].median(),
               "pct_ads": g["contains_ads"].mean() * 100,
               "pct_iap": g["offers_iap"].mean() * 100,
               "pct_paid": (g["price"] > 0).mean() * 100,
               "median_app_age_days": g["app_age"].median(),
               "median_days_since_update": g["days_since_update"].median()}
        for feat, tag in [("contains_ads", "ads"), ("offers_iap", "iap")]:
            for val, name in [(1, "yes"), (0, "no")]:
                sub = g[g[feat] == val]
                row[f"mean_score_{tag}_{name}"] = sub["score"].mean() if len(sub) else np.nan
                row[f"median_installs_{tag}_{name}"] = sub["installs_num"].median() if len(sub) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def missing_values_table(raw):
    """Missing values in the RAW dataset, before any filtering."""
    t = pd.DataFrame({"n_missing": raw.isna().sum(),
                      "pct_missing": (raw.isna().mean() * 100).round(2)})
    return t.sort_values("n_missing", ascending=False).reset_index(names="column")


def funnel_table(size_log, n_modelled):
    """Apps kept at each filtering step, how many were removed, and the share kept."""
    t = size_log.copy()
    t.loc[len(t)] = ["In genres with enough apps (modelled)", n_modelled]
    t["removed"] = (t["n_apps"].shift(1) - t["n_apps"]).fillna(0).astype(int)
    t["pct_of_original"] = (t["n_apps"] / t["n_apps"].iloc[0] * 100).round(1)
    return t


def eligibility_table(eligible, insufficient):
    """Every genre with its app count and whether it can be modelled.

    Genres below the minimum are 'Insufficient data', never 'no relationship'.
    """
    g = eligible.groupby(UNIT_KEYS)
    ok = g.size().rename("n_total").reset_index()
    ok["n_paid"] = g["price"].apply(lambda s: int((s > 0).sum())).values
    ok["n_free"] = ok["n_total"] - ok["n_paid"]
    ok["price_modelled"] = (ok["n_paid"] >= cfg.MIN_PAID) & (ok["n_free"] >= cfg.MIN_PAID)
    ok["status"] = "Eligible"
    bad = insufficient[UNIT_KEYS + ["n_total"]].assign(status="Insufficient data")
    t = pd.concat([ok, bad], ignore_index=True)
    t[["n_paid", "n_free"]] = t[["n_paid", "n_free"]].astype("Int64")
    t["price_modelled"] = t["price_modelled"].astype("boolean")
    return t.sort_values(["category", "n_total"],
                         ascending=[True, False]).reset_index(drop=True)


def install_tier_table(eligible):
    """How many apps fall in each of the six install tiers, per category."""
    labels = dict(enumerate(cfg.TIER_LABELS))
    t = (eligible.assign(install_tier=eligible["tier0"].map(labels))
         .groupby(["category", "install_tier"]).size().rename("n_apps").reset_index())
    t["pct_of_category"] = (t["n_apps"] / t.groupby("category")["n_apps"].transform("sum") * 100).round(1)
    t["order"] = t["install_tier"].map({v: k for k, v in labels.items()})
    return t.sort_values(["category", "order"]).drop(columns="order").reset_index(drop=True)


def content_rating_table(eligible):
    """Content-rating levels per category. Rare levels (<1%) are grouped inside the model."""
    t = eligible.groupby(["category", "content_rating"]).size().rename("n_apps").reset_index()
    t["pct_of_category"] = (t["n_apps"] / t.groupby("category")["n_apps"].transform("sum") * 100).round(2)
    t["grouped_as_rare_in_model"] = t["pct_of_category"] < 1.0
    return t.sort_values(["category", "n_apps"],
                         ascending=[True, False]).reset_index(drop=True)


def numeric_summary(eligible):
    """Mean, spread and quartiles of the numeric variables (after filtering)."""
    cols = ["score", "ratings", "installs_num", "price", "app_age", "days_since_update"]
    t = eligible[cols].describe(percentiles=[0.25, 0.5, 0.75]).T.round(2)
    return t.reset_index(names="variable")


def to_markdown(df, path):
    """Shared helper (also used by the Results tables): save a table as Markdown."""
    try:
        text = df.to_markdown(index=False)
    except ImportError:  # tabulate not installed
        text = df.to_string(index=False)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")