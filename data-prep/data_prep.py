"""Step 1: load, clean, filter and engineer features."""
from pathlib import Path
import numpy as np
import pandas as pd
import config as cfg

REQUIRED_COLUMNS = [
    "app_id", "genre", "is_game", "installs", "score", "ratings", "free",
    "price", "contains_ads", "offers_iap", "content_rating", "released",
    "last_updated",
]


def load_raw(path):
    """Read the dataset from .csv or .xlsx."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


def _to_bool(series):
    mapping = {"true": True, "false": False, "1": True, "0": False,
               "1.0": True, "0.0": False, "yes": True, "no": False}
    return series.astype(str).str.strip().str.lower().map(mapping)


def installs_to_number(series):
    """'1,000,000+' -> 1000000 (lower bound of the bracket)."""
    cleaned = series.astype(str).str.replace(r"[+,\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def installs_to_tier(numbers):
    """Map bracket lower bounds to the fixed six-tier scheme (0..5)."""
    return np.searchsorted(cfg.TIER_BOUNDS, np.asarray(numbers, dtype=float),
                           side="left")


def prepare(raw, snapshot=None):
    """Return (eligible, snapshot_date, size_log, insufficient_genres).

    size_log records the number of apps kept at every step.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    log = [("Original records", len(raw))]

    # 1. remove duplicates (they could land in both train and test)
    df = raw.drop_duplicates(subset="app_id").copy()
    log.append(("After removing duplicate app_id", len(df)))

    # 2. fix types, set the snapshot date
    df["released"] = pd.to_datetime(df["released"], errors="coerce")
    df["last_updated"] = pd.to_datetime(df["last_updated"], errors="coerce")
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df["ratings"] = pd.to_numeric(df["ratings"], errors="coerce")

    # The dataset does not state its snapshot date, so the latest
    # last_updated is used (2026-06-08 in this data). Every app is
    # measured against this same date.
    snap = pd.Timestamp(snapshot) if snapshot else df["last_updated"].max()

    # 3. keep >= 100 ratings and a valid score
    df = df[(df["ratings"] >= cfg.MIN_RATINGS) & df["score"].between(1, 5)]
    log.append((f"With >= {cfg.MIN_RATINGS} ratings and valid score", len(df)))

    # 4. valid dates
    df = df[df["released"].notna() & df["last_updated"].notna()]
    log.append(("With valid released and last_updated dates", len(df)))
    df = df[df["released"] <= df["last_updated"]]
    log.append(("After removing released > last_updated", len(df)))
    df = df[df["last_updated"] <= snap]
    log.append(("After removing last_updated after the snapshot date", len(df)))

    # 5. predictors: 0/1 flags, price, installs
    df = df.copy()
    for col in ["is_game", "free", "contains_ads", "offers_iap"]:
        df[col] = _to_bool(df[col])
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    free_missing_price = (df["free"] == True) & df["price"].isna()  # noqa: E712
    df.loc[free_missing_price, "price"] = 0.0
    df["installs_num"] = installs_to_number(df["installs"])
    df["content_rating"] = df["content_rating"].fillna("Unknown").astype(str)

    needed = ["is_game", "free", "contains_ads", "offers_iap", "price",
              "installs_num"]
    df = df.dropna(subset=needed).copy()
    log.append(("With valid installs and predictors", len(df)))

    df["free"] = df["free"].astype(bool)

    # price must not be negative
    df = df[df["price"] >= 0]
    log.append(("With non-negative price", len(df)))

    # free flag must agree with price (free -> 0, paid -> > 0)
    consistent = (df["free"] & (df["price"] == 0)) | (~df["free"] & (df["price"] > 0))
    df = df[consistent].copy()
    log.append(("With price consistent with free flag", len(df)))

    # 6. new variables
    df["app_age"] = (snap - df["released"]).dt.days                # snapshot - released
    df["days_since_update"] = (snap - df["last_updated"]).dt.days  # snapshot - last_updated
    df["contains_ads"] = df["contains_ads"].astype(int)
    df["offers_iap"] = df["offers_iap"].astype(int)
    df["category"] = np.where(df["is_game"].astype(bool), "Games", "Nongames")
    df["tier0"] = installs_to_tier(df["installs_num"])             # install tier 0..5
    log.append(("Final eligible apps", len(df)))

    # 7. keep genres with >= 200 apps; report the rest as "Insufficient data"
    counts = (df.groupby(["category", "genre"]).size()
              .rename("n_total").reset_index())
    insufficient = counts[counts["n_total"] < cfg.MIN_GENRE_APPS].copy()
    insufficient["status"] = "Insufficient data"
    keep = counts.loc[counts["n_total"] >= cfg.MIN_GENRE_APPS,
                      ["category", "genre"]]
    eligible = df.merge(keep, on=["category", "genre"], how="inner")
    eligible = eligible.reset_index(drop=True)

    size_log = pd.DataFrame(log, columns=["step", "n_apps"])
    return eligible, snap, size_log, insufficient.reset_index(drop=True)


def check_prepared(eligible, insufficient, size_log):
    """Sanity checks on the prepared data. Stops the run if something is wrong."""
    e = eligible
    problems = []
    if e["app_id"].duplicated().any():
        problems.append("duplicate app_id remain")
    if not e["score"].between(1, 5).all():
        problems.append("score outside 1-5")
    if (e["ratings"] < cfg.MIN_RATINGS).any():
        problems.append(f"apps with fewer than {cfg.MIN_RATINGS} ratings remain")
    if (e["app_age"] < 0).any() or (e["days_since_update"] < 0).any():
        problems.append("negative app_age or days_since_update")
    if (e["app_age"] < e["days_since_update"]).any():
        problems.append("an app was updated before it was released")
    if not e["contains_ads"].isin([0, 1]).all() or not e["offers_iap"].isin([0, 1]).all():
        problems.append("ads / in-app purchase columns are not 0/1")
    if (e["price"] < 0).any():
        problems.append("negative price")
    if (e["free"] & (e["price"] > 0)).any() or (~e["free"] & (e["price"] == 0)).any():
        problems.append("free flag and price disagree")
    if not e["tier0"].between(0, len(cfg.TIER_LABELS) - 1).all():
        problems.append("install tier outside 0-5")
    predictors = ["contains_ads", "offers_iap", "price", "content_rating",
                  "app_age", "days_since_update", "score", "installs_num"]
    if e[predictors].isna().any().any():
        problems.append("missing values in predictors or outcomes")
    if (e.groupby(["category", "genre"]).size() < cfg.MIN_GENRE_APPS).any():
        problems.append(f"a genre with fewer than {cfg.MIN_GENRE_APPS} apps was kept")
    if (insufficient["n_total"] >= cfg.MIN_GENRE_APPS).any():
        problems.append("a genre with enough apps was marked insufficient")
    if (size_log["n_apps"].diff().dropna() > 0).any():
        problems.append("sample-size log increases between steps")
    if problems:
        raise AssertionError("Data checks failed: " + "; ".join(problems))
    print("Data checks passed: no duplicates, valid ranges, no missing values, "
          "all genres >= %d apps" % cfg.MIN_GENRE_APPS)


if __name__ == "__main__":
    # Quick check: python data_prep.py data/google_play_apps_2026_sample.csv
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/google_play_apps_2026_sample.csv"
    eligible, snapshot, size_log, insufficient = prepare(load_raw(path))
    check_prepared(eligible, insufficient, size_log)
    print(f"Snapshot date: {snapshot.date()}\n")
    print(size_log.to_string(index=False))
    counts = eligible.groupby(["category", "genre"]).size()
    print(f"\nEligible genres: {len(counts)} | Insufficient genres: {len(insufficient)}")
    print(f"Apps modelled: {len(eligible):,}")
    print("\nInsufficient data:", ", ".join(insufficient["genre"]))