"""Run the whole modelling pipeline and write everything to results/.

From the repo root:
    python models/run_pipeline.py --data data/google_play_apps_2026_sample.csv
    python models/run_pipeline.py --synthetic --fast        # code test only, NOT for reporting
"""
import argparse
import pickle
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "data-prep", ROOT / "models"):
    sys.path.insert(0, str(p))

import numpy as np
import pandas as pd

import analysis as an
import config as cfg
import data_prep as dp
import make_synthetic_data as synth
import modeling as md
import plots
import tables as tb

TASKS = {"rating": "Ratings (regression)", "install": "Install tier (classification)"}


def build_units(eligible, elig_table):
    """Games and Non-games (genre is a predictor), then each eligible genre."""
    price_ok = {(r.category, r.genre): bool(r.price_modelled) for r in elig_table.itertuples()
                if r.status == "Eligible"}
    units = []
    for cat in ["Games", "Nongames"]:
        d = eligible[eligible["category"] == cat]
        if d.empty:
            continue
        n_paid = int((d["price"] > 0).sum())
        ok = n_paid >= cfg.MIN_PAID and len(d) - n_paid >= cfg.MIN_PAID
        units.append(dict(category=cat, genre="All genres", level="group", df=d, genre_pred=True, price_ok=ok))
        for g, dg in d.groupby("genre"):
            units.append(dict(category=cat, genre=g, level="genre", df=dg, genre_pred=False,
                              price_ok=price_ok.get((cat, g), False)))
    return units


def run_job(u, task):
    """Fit and evaluate one unit for one task, check the gain on repeated splits, interpret if it holds."""
    n_iter = cfg.N_ITER_GROUP if u["level"] == "group" else cfg.N_ITER_GENRE
    feats = md.feature_list(u["genre_pred"], u["price_ok"])
    rows, art, dropped = md.evaluate_unit(u["df"], task, feats, n_iter)
    tag = dict(category=u["category"], genre=u["genre"], level=u["level"], task=task,
               price_in_model=u["price_ok"], install_tiers_dropped=str(dropped))
    head = f"{u['category']:8s} {u['genre']:22s} {task:7s}"
    out = dict(perf=None, imp=None, st=None, st_plain=None, dir=None, sens=None, cm=None, scores=None, err=None)
    if not rows:
        return dict(rows=[{**tag, "model": "-", "status": "Inconclusive - too few install tiers"}],
                    msg=head + " inconclusive", **out)
    rows = [{**tag, **r, "sample_note": ("indicative only (small test set)" if r["n_test"] < 100 else "")}
            for r in rows]
    rf = next(r for r in rows if r["model"] == md.PRIMARY)
    interpret = rf["status"].startswith("Useful")

    # the gain must also hold on other random splits, not just on this one test set
    imp_long, perf = an.repeated_splits(u["df"], task, art["features"], art["best_params"], interpret)
    g_rf = perf[perf["model"] == md.PRIMARY].set_index("seed")["gain"]
    g_lin = perf[perf["model"] == md.LINEAR[task]].set_index("seed")["gain"]
    rf.update(rv_mean_gain=float(g_rf.mean()), rv_sd_gain=float(g_rf.std()) if len(g_rf) > 1 else np.nan,
              rv_share_positive=float((g_rf > 0).mean()), rv_rf_minus_linear=float((g_rf - g_lin).mean()))
    if interpret and rf["rv_share_positive"] < cfg.MIN_SPLIT_AGREEMENT:
        rf["status"], interpret = "Borderline - unstable across splits", False
    msg = (f"{head} n={rf['n_train'] + rf['n_test']:6d} gain vs {rf['reference'].replace('Baseline-', '')}"
           f"={rf['gain']:+.3f}  {rf['status']}")
    out["perf"] = perf.assign(**tag)
    if u["level"] == "group":   # report extras: hyperparameter sensitivity and confusion matrix
        fit = art["fits"][md.PRIMARY]
        out["sens"] = an.leaf_sensitivity(fit, art["train"], art["features"], task,
                                          art["best_params"][md.PRIMARY]).assign(**tag)
        out["scores"] = an.split_scores(u["df"], task, art["features"], art["best_params"]).assign(**tag)
        if task == "rating":
            out["err"] = an.rating_errors(fit, art["train"], art["test"], art["features"]).assign(**tag)
        if task == "install":
            out["cm"] = an.confusion_table(fit, art["test"], art["features"]).assign(**tag)
    if interpret:
        fit, feats = art["fits"][md.PRIMARY], art["features"]
        st = an.summarise_stability(imp_long)
        out.update(imp=an.permutation_table(fit, art["test"], feats, task, cfg.SEED).assign(**tag, rf_status=rf["status"]),
                   st=st.assign(**tag), st_plain=st,
                   dir=an.binary_effects(fit, art["train"], art["test"], feats, task).assign(**tag))
    return dict(rows=rows, msg=msg, **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/google_play_apps_2026_sample.csv")
    ap.add_argument("--synthetic", action="store_true", help="generate synthetic data (testing only)")
    ap.add_argument("--fast", action="store_true", help="fewer search iterations / bootstraps (testing only)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--fresh", action="store_true", help="ignore cached results and start over")
    ap.add_argument("--max-seconds", type=float, default=1e9, help="stop after this many seconds of new work; rerun to continue")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(exist_ok=True)
    if a.fast:
        cfg.N_ITER_GROUP, cfg.N_ITER_GENRE, cfg.N_BOOT, cfg.STABILITY_SEEDS, cfg.PERM_REPEATS = 3, 2, 100, 3, 3
        cfg.TUNE_MAX_ROWS = 3000

    # ---------------------------------------------------------- 1. data
    if a.synthetic:
        raw = synth.make()
        print("!! SYNTHETIC DATA: results only test the code, do not report them !!")
    else:
        raw = dp.load_raw(ROOT / a.data)
    eligible, snap, size_log, insufficient = dp.prepare(raw)
    dp.check_prepared(eligible, insufficient, size_log)
    elig = tb.eligibility_table(eligible, insufficient)
    tb.funnel_table(size_log, len(eligible)).to_csv(out / "data_funnel.csv", index=False)
    elig.to_csv(out / "eligibility.csv", index=False)
    print(f"Snapshot {snap.date()} | modelled apps {len(eligible):,} | "
          f"eligible genres {int((elig.status == 'Eligible').sum())} | insufficient {len(insufficient)}")

    # ------------------------------------------- 2. fit / evaluate / interpret
    # Each (unit, task) is one job whose result is cached, so an interrupted run can simply be restarted.
    cache = out / "cache"
    if a.fresh and cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(exist_ok=True)
    units = build_units(eligible, elig)
    jobs = [(u, t) for u in units for t in TASKS]
    path_of = lambda u, t: cache / (re.sub(r"\W+", "_", f"{u['category']}_{u['genre']}_{t}") + ".pkl")
    t_start = time.time()
    for k, (u, task) in enumerate(jobs, 1):
        if path_of(u, task).exists():
            continue
        if time.time() - t_start > a.max_seconds:
            left = sum(not path_of(*j_).exists() for j_ in jobs)
            print(f"\nTime budget reached: {left} of {len(jobs)} jobs left. Run the same command again to continue.")
            return
        job = run_job(u, task)
        pickle.dump(job, open(path_of(u, task), "wb"))
        print(f"[{k}/{len(jobs)}] {job['msg']}  ({time.time() - t_start:.0f}s)", flush=True)

    results, importances, stabilities, stab_perf, directions, stab_store = [], [], [], [], [], {}
    for u, task in jobs:
        job = pickle.load(open(path_of(u, task), "rb"))
        results += job["rows"]
        if job["perf"] is not None:
            stab_perf.append(job["perf"])
        if job["imp"] is not None:
            importances.append(job["imp"]); stabilities.append(job["st"]); directions.append(job["dir"])
            stab_store[(u["category"], u["genre"], task)] = job["st_plain"]

    def save(frames, name):
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        df.to_csv(out / name, index=False)
        return df

    extras = [pickle.load(open(path_of(u, t), "rb")) for u, t in jobs if u["level"] == "group"]
    sens = [j["sens"] for j in extras if j.get("sens") is not None]
    cms = [j["cm"] for j in extras if j.get("cm") is not None]
    scores = [j["scores"] for j in extras if j.get("scores") is not None]
    errs = [j["err"] for j in extras if j.get("err") is not None]
    if not sens or not scores:
        print("Some report extras are missing from the cache: rerun with --fresh to create them.")
    if sens:
        save(sens, "sensitivity_min_samples_leaf.csv")
    if scores:
        save(scores, "split_scores.csv")
    if errs:
        save(errs, "rating_error_by_score.csv")
    if cms:
        plots.confusion_chart(save(cms, "confusion_matrix.csv"), out / "confusion_matrix.png")

    res = pd.DataFrame(results)
    res.to_csv(out / "model_results.csv", index=False)
    save(importances, "importance_heldout.csv")
    save(stabilities, "importance_stability.csv")
    save(stab_perf, "repeated_split_gains.csv")
    save(directions, "direction_of_effects.csv")

    # ------------------------------------- 3. group comparisons (H1-H3)
    comps = []
    for task in TASKS:
        a_, b_ = stab_store.get(("Games", "All genres", task)), stab_store.get(("Nongames", "All genres", task))
        if a_ is not None and b_ is not None:        # H3: games vs non-games
            comps.append(an.compare_groups(a_, b_, "Games", "Nongames").assign(comparison="H3 games vs non-games", task=task))
    for cat in ["Games", "Nongames"]:                # H2: ratings vs installs
        a_, b_ = stab_store.get((cat, "All genres", "rating")), stab_store.get((cat, "All genres", "install"))
        if a_ is not None and b_ is not None:
            comps.append(an.compare_groups(a_, b_, "rating", "install").assign(comparison=f"H2 ratings vs installs ({cat})"))
    save(comps, "group_comparisons.csv")
    for task in TASKS:                               # H1: genre x feature matrix
        rows_ = [s for (c, g, t), s in stab_store.items() if t == task and g != "All genres"]
        if rows_:
            m = pd.concat([s.assign(unit=f"{c}/{g}") for (c, g, t), s in stab_store.items()
                           if t == task and g != "All genres"])
            m.pivot(index="unit", columns="feature", values="share_mean").round(3).to_csv(out / f"genre_importance_matrix_{task}.csv")

    # ------------------------------------------------ 4. chart + report
    summary = summarise(res)
    summary.to_csv(out / "model_summary.csv", index=False)
    plots.performance_chart(res, out / "performance_chart.png")
    write_report(res, summary, eligible, out / "run_report.md", a.synthetic or a.fast)
    print(f"\nDone. Open {out / 'run_report.md'} first.")


def summarise(res):
    """One row per unit x task: the Random Forest next to its reference baseline and the linear model."""
    ok = res[res["model"] != "-"]
    key = ["category", "genre", "task"]
    rf = ok[ok["model"] == md.PRIMARY].copy()
    lin = ok[ok["model"].isin(["Ridge", "LogisticRegression"])].set_index(key)["gain"]
    maj = ok[ok["model"] == "Baseline-majority"].set_index(key)["within1_acc"]
    idx = list(zip(rf["category"], rf["genre"], rf["task"]))
    rf["rf_gain"] = rf["gain"]
    rf["linear_model_gain"] = [lin.get(i, np.nan) for i in idx]
    rf["rf_minus_linear"] = rf["rf_gain"] - rf["linear_model_gain"]
    rf["within1_majority"] = [maj.get(i, np.nan) for i in idx]
    keep = ["category", "genre", "level", "task", "n_train", "n_test", "reference", "reference_score", "rf_gain",
            "gain_ci_low", "gain_ci_high", "linear_model_gain", "rf_minus_linear", "rv_mean_gain", "rv_sd_gain",
            "rv_share_positive", "rv_rf_minus_linear", "r2", "mae", "mae_gain_vs_ref_pct", "macro_f1",
            "balanced_acc", "accuracy", "within1_acc", "within1_majority", "status", "sample_note",
            "price_in_model", "install_tiers_dropped"]
    return rf[keep].round(4)


def write_report(res, summary, eligible, path, test_only):
    L = ["# Modelling run report (auto-generated)\n"]
    if test_only:
        L.append("> **TEST RUN: synthetic data and/or --fast. Nothing below is a finding.**\n")
    L += ["## How models are judged\n",
          "Every model is compared with the **strongest baseline that applies**, not with a trivial one:\n",
          "- Ratings: global mean (floor), median (reference), **genre mean** (Games / Nongames models). "
          f"Gain = test R2 minus the reference baseline's R2. Needed: >= {cfg.MIN_R2_GAIN_GROUP} (group models), "
          f">= {cfg.MIN_R2_GAIN_GENRE} (single-genre models).",
          "- Install tiers: majority tier (reference only), **chance guessing**, **genre-majority tier** (group models). "
          f"Gain = macro-F1 minus the better of chance and genre-majority. Needed: >= {cfg.MIN_F1_GAIN}.",
          "- In both: the 95% bootstrap interval of the gain must be above 0, and the gain must be positive on at least "
          f"{cfg.MIN_SPLIT_AGREEMENT:.0%} of {cfg.STABILITY_SEEDS} repeated random splits. "
          "The linear model (Ridge / logistic) is reported next to the forest as the honest competitor.\n"]
    for task, title in TASKS.items():
        s = summary[summary["task"] == task]
        L.append(f"## {title}\n")
        if s.empty:
            L.append("No models could be fitted.\n")
            continue
        counts = s["status"].str.split(" - ").str[0].value_counts()
        L.append("Units by outcome: " + ", ".join(f"{v} {k}" for k, v in counts.items()) + "\n")
        for r in s[s["level"] == "group"].itertuples():
            ref = r.reference.replace("Baseline-", "")
            if task == "rating":
                what = (f"R2 {r.r2:.3f} vs {r.reference_score:.3f} for the {ref} baseline; MAE {r.mae:.3f} "
                        f"({r.mae_gain_vs_ref_pct:+.1f}% vs that baseline)")
            else:
                what = (f"macro-F1 {r.macro_f1:.3f} vs {r.reference_score:.3f} for the {ref} baseline; "
                        f"within-one-tier accuracy {r.within1_acc:.3f} vs {r.within1_majority:.3f} for always guessing "
                        f"the majority tier")
            L.append(f"- **{r.category} (all genres)**: gain {r.rf_gain:+.3f} [{r.gain_ci_low:+.3f}, {r.gain_ci_high:+.3f}]; "
                     f"{what}; linear-model gain {r.linear_model_gain:+.3f}; repeated splits: mean {r.rv_mean_gain:+.3f}, "
                     f"positive on {r.rv_share_positive:.0%}; **{r.status}**")
        L.append("")
    L.append("## What to do about weaknesses (rule-based, read with the numbers above)\n")
    rs, ins = summary[summary["task"] == "rating"], summary[summary["task"] == "install"]
    rg = rs[rs["level"] == "group"]
    if len(rg) and not rg["status"].str.startswith("Useful").any():
        L.append("- **Rating models do not clear the genre baseline in the group models.** Beyond which genre an app is in, "
                 "these characteristics add little. Report that as a finding for H4, or reframe ratings as high vs lower.")
    for task_, df_ in [("rating", rs), ("install", ins)]:
        gap = df_["rf_minus_linear"].median() if len(df_) else np.nan
        if pd.notna(gap) and gap < 0.01:
            L.append(f"- **For {task_}, the Random Forest barely beats the linear model** (median gain difference {gap:+.3f}); "
                     "say so honestly and consider the linear model as the main interpretable result.")
    if len(ins) and (ins["within1_acc"] < ins["within1_majority"]).mean() > 0.5:
        L.append("- Within-one-tier accuracy is mostly BELOW what always guessing the majority tier achieves, because the "
                 "balanced forest trades exact-tier hits for rare tiers. Do not present within-one accuracy as a strength.")
    small = summary[summary["n_test"] < 100]
    if len(small):
        L.append(f"- {len(small)} unit-task models have <100 test apps ('indicative only'). With ~70 models tested, a few "
                 "'Useful' genre results are expected by chance: treat genre-level findings as exploratory.")
    unstable = summary[summary["status"].str.startswith("Borderline")]
    if len(unstable):
        L.append(f"- {len(unstable)} units met the threshold on the main split but were borderline (interval includes 0 "
                 "or gain not stable across splits): not interpreted.")
    L.append("- Importance and direction outputs exist only for units marked Useful. Group differences are called real "
             "only when they exceed split-to-split noise (see group_comparisons.csv).")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
