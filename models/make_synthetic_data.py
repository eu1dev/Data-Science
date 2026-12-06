"""Make a SYNTHETIC Google-Play-like dataset to test the pipeline.

WARNING: the relationships in this file are invented by this script. Results from
synthetic data only show that the code runs. They must never be reported as findings.

Usage:  python models/make_synthetic_data.py [n_rows] [out_csv]
"""
import sys
import numpy as np
import pandas as pd

SNAPSHOT = pd.Timestamp("2026-06-08")
BRACKETS = [100, 500, 1_000, 5_000, 10_000, 50_000, 100_000, 500_000,
            1_000_000, 5_000_000, 10_000_000, 50_000_000, 100_000_000, 500_000_000]

# genre -> (is_game, weight). The last genre in each group is deliberately tiny.
GENRES = {
    "Action": (True, 10), "Puzzle": (True, 8), "Casual": (True, 9), "Arcade": (True, 7),
    "Racing": (True, 4), "Strategy": (True, 4), "Board": (True, 1.2), "Trivia": (True, 0.1),
    "Tools": (False, 14), "Productivity": (False, 10), "Education": (False, 9),
    "Entertainment": (False, 8), "Finance": (False, 6), "Health & Fitness": (False, 5),
    "Photography": (False, 3), "Medical": (False, 0.15),
}


def make(n=40_000, seed=7):
    rng = np.random.default_rng(seed)
    names = list(GENRES)
    w = np.array([GENRES[g][1] for g in names], float)
    genre = rng.choice(names, n, p=w / w.sum())
    is_game = np.array([GENRES[g][0] for g in genre])
    g_eff = {g: rng.normal(0, 0.25) for g in names}
    g_eff_v = np.array([g_eff[g] for g in genre])

    age = np.clip(rng.gamma(2.0, 700, n), 30, 5000).astype(int)
    dsu = np.minimum(age, rng.exponential(280, n).astype(int))
    ads = rng.random(n) < np.where(is_game, 0.75, 0.45)
    iap = rng.random(n) < np.where(is_game, 0.55, 0.20)
    paid = rng.random(n) < np.where(is_game, 0.03, 0.07)
    price = np.where(paid, rng.choice([0.99, 1.99, 2.99, 4.99, 9.99], n), 0.0)
    content = rng.choice(["Everyone", "Teen", "Everyone 10+", "Mature 17+", "Adults only 18+"],
                         n, p=[0.70, 0.15, 0.10, 0.045, 0.005])

    z = (0.55 * np.log1p(age / 365) - 0.55 * np.log1p(dsu / 90) + 0.35 * ads
         + 0.45 * iap - 1.0 * paid + g_eff_v + rng.normal(0, 1.4, n))
    zs = (z - z.mean()) / z.std()
    idx = np.clip(np.round(4.8 + 2.3 * zs), 0, len(BRACKETS) - 1).astype(int)
    installs_num = np.array(BRACKETS)[idx]
    ratings = (installs_num ** 0.75 * rng.lognormal(-1.2, 0.7, n)).astype(int)

    score = (4.1 + g_eff_v * 0.5 - 0.12 * ads - 0.05 * iap + 0.15 * paid
             - 0.10 * (content == "Mature 17+") - 0.15 * np.log1p(dsu / 365)
             + rng.normal(0, 0.45, n))
    score = np.round(np.clip(score, 1.0, 5.0), 2)

    df = pd.DataFrame({
        "app_id": [f"com.synth.app{i}" for i in range(n)],
        "genre": genre,
        "is_game": np.where(is_game, "True", "False"),
        "installs": [f"{v:,}+" for v in installs_num],
        "score": score,
        "ratings": ratings,
        "free": np.where(paid, "False", "True"),
        "price": price,
        "contains_ads": np.where(ads, "True", "False"),
        "offers_iap": np.where(iap, "True", "False"),
        "content_rating": content,
        "released": (SNAPSHOT - pd.to_timedelta(age, "D")).strftime("%Y-%m-%d"),
        "last_updated": (SNAPSHOT - pd.to_timedelta(dsu, "D")).strftime("%Y-%m-%d"),
    })
    # realistic mess for the cleaning code to handle
    df = pd.concat([df, df.sample(int(n * 0.01), random_state=seed)], ignore_index=True)
    df.loc[rng.choice(len(df), int(n * 0.01), replace=False), "score"] = np.nan
    df.loc[rng.choice(len(df), int(n * 0.005), replace=False), "content_rating"] = np.nan
    df.loc[rng.choice(len(df), int(n * 0.002), replace=False), "released"] = "not a date"
    return df


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40_000
    out = sys.argv[2] if len(sys.argv) > 2 else "data/synthetic_google_play.csv"
    make(n).to_csv(out, index=False)
    print(f"Wrote {out} ({n:,} synthetic rows). FOR PIPELINE TESTING ONLY.")
