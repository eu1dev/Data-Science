"""Steps 4-7: Interpret the models and their results, and produce the figures for the Results role."""
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------------ settings
# ASSUMPTIONS (not in the proposal, state them in the report; the group must approve them).
MIN_IMPORTANCE_SHARE = 10.0                  # % share needed to call a characteristic "meaningful"
MIN_EFFECT = {"rating": 0.03, "install": 0.10}  # min change in stars / install-tier steps to call a direction

FEATURES = ["contains_ads", "offers_iap", "price", "content_rating", "app_age", "days_since_update"]
DIRECTED = ["contains_ads", "offers_iap", "price"]   # the pipeline tests direction for these only
LABELS = {"contains_ads": "Ads", "offers_iap": "In-app purchases", "price": "Free vs paid",
          "content_rating": "Content rating", "app_age": "App age",
          "days_since_update": "Update recency", "genre": "Genre"}
TASKS = {"rating": "Ratings", "install": "Installs"}


# ------------------------------------------------------------------ helpers
def _read(path):
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame()


def direction_label(change, task):
    if abs(change) >= MIN_EFFECT[task]:
        return "Higher" if change > 0 else "Lower"
    return "No clear link"


def unit_label(category, genre, level):
    return f"{category} (all genres)" if level == "group" else f"{genre} ({category[0]})"


def load(results):
    r = Path(results)
    data = dict(res=_read(r / "model_results.csv"), stab=_read(r / "importance_stability.csv"),
                dirs=_read(r / "direction_of_effects.csv"), elig=_read(r / "eligibility.csv"),
                comps=_read(r / "group_comparisons.csv"))
    if data["res"].empty:
        raise SystemExit(f"No model_results.csv in {r}. Run models/run_pipeline.py first.")
    return data


def prepare(data):
    """Units, model status, importance shares/ranks and directions, keyed for fast lookup."""
    res = data["res"]
    key = ["category", "genre", "level"]
    units = res[key].drop_duplicates().copy()
    units["_g"] = units["level"] != "group"
    units = units.sort_values(["_g", "category", "genre"]).drop(columns="_g").reset_index(drop=True)

    main = res[res["model"].isin(["RandomForest", "-"])]
    status = {(r.category, r.genre, r.task): str(r.status) for r in main.itertuples()}

    stab = data["stab"].copy()
    if len(stab):
        stab["share_pct"] = stab["share_mean"] * 100
        grp = ["category", "genre", "task"]
        stab["rank"] = stab.groupby(grp)["share_mean"].rank(ascending=False, method="min").astype(int)
    shares = {(r.category, r.genre, r.task, r.feature): (r.share_pct, int(r.rank)) for r in stab.itertuples()}

    dirs = data["dirs"]
    changes = {(r.category, r.genre, r.task, r.feature): float(r.mean_change) for r in dirs.itertuples()}
    return units, status, stab, shares, changes


# ------------------------------------------------------------------ status rules
def _outcome_status(feat, useful, change, share, task):
    if not useful or share is None or share < MIN_IMPORTANCE_SHARE:
        return "Inconclusive"
    if feat not in DIRECTED:
        return "Important (direction not tested)"
    if change is None:
        return "Inconclusive"
    label = direction_label(change, task)
    return {"Higher": "Positive Association", "Lower": "Negative Association"}.get(label, "Inconclusive")


def _overall(rating, install):
    directional = {"Positive Association", "Negative Association"}
    if rating in directional and install in directional:
        return rating if rating == install else "Mixed Association"
    if rating in directional:
        return f"{rating} (ratings only)"
    if install in directional:
        return f"{install} (installs only)"
    if rating.startswith("Important") or install.startswith("Important"):
        return "Important (direction not tested)"
    return "Inconclusive"
