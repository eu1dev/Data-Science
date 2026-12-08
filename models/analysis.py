"""Step 4: feature importance, stability checks and direction of relationships.

These functions are only applied to a unit's Random Forest when it beat its baseline
(see `status` in modeling.evaluate_unit). Everything here describes PREDICTIVE
patterns, not causes.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

import config as cfg
import modeling as md


def _scoring(task):
    return "r2" if task == "rating" else "f1_macro"


def permutation_table(fit, test, features, task, seed, n_repeats=None):
    """Permutation importance on HELD-OUT data.

    importance = how much worse the score gets when one column is shuffled
    (rating: drop in R2; install: drop in macro-F1). Bigger = more useful.
    Shuffling the raw `genre` column shuffles all its dummy columns together.
    """
    r = permutation_importance(fit, test[features], md._target(test, task),
                               scoring=_scoring(task), n_repeats=n_repeats or cfg.PERM_REPEATS,
                               random_state=seed, n_jobs=1)
    t = pd.DataFrame({"feature": features, "importance": r.importances_mean,
                      "importance_sd": r.importances_std})
    pos = t["importance"].clip(lower=0)
    t["share"] = pos / pos.sum() if pos.sum() > 0 else 0.0
    return t.sort_values("importance", ascending=False).reset_index(drop=True)


def repeated_splits(df, task, features, best_params, with_importance, n_seeds=None):
    """Re-evaluate the TUNED linear model and Random Forest on several different 80:20 splits.

    One split can be lucky. For every split we record each model's gain over the reference
    baseline (same definition as the main test), so we can see how often and by how much it
    holds. When `with_importance`, the forest's permutation importance is also recorded per
    split, which shows how much importances move just because of which apps are in the test set.
    Returns (importance table or None, per-split gain table).
    """
    imps, perf = [], []
    for s in range(n_seeds or cfg.STABILITY_SEEDS):
        seed = cfg.SEED + 1 + s
        split, _ = md.prepare_split(df, task, seed)
        if split is None:
            break
        train, test = split
        ytr, yte = md._target(train, task), md._target(test, task)
        classes = np.unique(ytr) if task == "install" else None
        p_train = md.class_shares(ytr, classes) if task == "install" else None
        base = md.baseline_predictions(task, train, test, features)
        specs = md.model_specs(task, features, seed)
        for name in (md.LINEAR[task], md.PRIMARY):
            est = specs[name][0].set_params(**best_params[name]).fit(train[features], ytr)
            gain, ref, _ = md.point_gain(task, yte, est.predict(test[features]), base, classes, p_train)
            perf.append({"seed": seed, "model": name, "gain": gain, "reference": ref})
            if with_importance and name == md.PRIMARY:
                imps.append(permutation_table(est, test, features, task, seed, n_repeats=5).assign(seed=seed))
    return (pd.concat(imps, ignore_index=True) if imps else None), pd.DataFrame(perf)


def leaf_sensitivity(fit, train, features, task, best_params):
    """Cross-validated score of the tuned forest as ONLY min_samples_leaf changes (training data only)."""
    folds = KFold if task == "rating" else StratifiedKFold
    cv = folds(cfg.CV_FOLDS, shuffle=True, random_state=cfg.SEED)
    out = []
    for leaf in [5, 10, 20, 50, 100]:
        est = clone(fit).set_params(m__min_samples_leaf=leaf)
        s = cross_val_score(est, train[features], md._target(train, task), cv=cv,
                            scoring=_scoring(task), n_jobs=-1)
        out.append({"min_samples_leaf": leaf, "metric": _scoring(task), "cv_mean": s.mean(),
                    "cv_sd": s.std(ddof=1), "chosen": leaf == best_params["m__min_samples_leaf"]})
    return pd.DataFrame(out)


def confusion_table(fit, test, features):
    """Test-set counts: one row per (actual tier, predicted tier)."""
    labels = list(range(len(cfg.TIER_LABELS)))
    counts = confusion_matrix(md._target(test, "install"), fit.predict(test[features]), labels=labels)
    return pd.DataFrame([{"actual": cfg.TIER_LABELS[i], "predicted": cfg.TIER_LABELS[j], "n_apps": int(counts[i, j])}
                         for i in labels for j in labels])


def split_scores(df, task, features, best_params):
    """Actual test scores of every baseline and model on the repeated splits (same seeds as repeated_splits)."""
    out = []
    for s in range(cfg.STABILITY_SEEDS):
        seed = cfg.SEED + 1 + s
        split, _ = md.prepare_split(df, task, seed)
        if split is None:
            break
        train, test = split
        ytr, yte = md._target(train, task), md._target(test, task)
        preds = md.baseline_predictions(task, train, test, features)
        specs = md.model_specs(task, features, seed)
        for name in (md.LINEAR[task], md.PRIMARY):
            preds[name] = specs[name][0].set_params(**best_params[name]).fit(train[features], ytr).predict(test[features])
        classes = np.unique(ytr) if task == "install" else None
        for name, p in preds.items():
            m = md.reg_metrics(yte, p) if task == "rating" else md.clf_metrics(yte, p, classes)
            out += [{"seed": seed, "model": name, "metric": k, "value": v} for k, v in m.items()]
        if task == "install":
            chance = md.chance_macro_f1(md.class_shares(ytr, classes), md.class_shares(yte, classes))
            out.append({"seed": seed, "model": "Baseline-chance", "metric": "macro_f1", "value": chance})
    g = pd.DataFrame(out).groupby(["model", "metric"], sort=False)["value"]
    return g.agg(mean="mean", sd="std", n_splits="count").reset_index()


def rating_errors(fit, train, test, features):
    """Test-set rating errors of the forest, by the app's ACTUAL score, next to the genre-mean baseline."""
    y = md._target(test, "rating")
    pred = fit.predict(test[features])
    base = md.baseline_predictions("rating", train, test, features)["Baseline-genre-mean"]
    d = pd.DataFrame({"actual": y, "predicted": pred, "error": np.abs(pred - y), "base_error": np.abs(base - y)})
    d["actual_score"] = pd.cut(y, [0, 3.0, 3.5, 4.0, 4.5, 5.01], right=False,
                               labels=["below 3.0", "3.0 to <3.5", "3.5 to <4.0", "4.0 to <4.5", "4.5 and up"])
    g = d.groupby("actual_score", observed=False)
    return g.agg(n_apps=("actual", "size"), mean_actual=("actual", "mean"), mean_predicted=("predicted", "mean"),
                 mae_forest=("error", "mean"), mae_genre_mean=("base_error", "mean")).reset_index()


def summarise_stability(imp_long):
    g = imp_long.groupby("feature")
    t = pd.DataFrame({"share_mean": g["share"].mean(), "share_sd": g["share"].std().fillna(0),
                      "importance_mean": g["importance"].mean(),
                      "importance_sd_across_splits": g["importance"].std().fillna(0)})
    t["avg_rank"] = imp_long.assign(rk=imp_long.groupby("seed")["importance"].rank(ascending=False)) \
        .groupby("feature")["rk"].mean()
    return t.sort_values("share_mean", ascending=False).reset_index()


def compare_groups(stab_a, stab_b, label_a, label_b):
    """Feature-by-feature comparison of importance SHARES between two units.

    'differs' only when the gap exceeds 2x the combined split-to-split spread.
    Shares (not raw importances) are compared because the two units have different
    overall predictability. Features missing from one unit (e.g. genre) are skipped.
    """
    m = stab_a.merge(stab_b, on="feature", suffixes=("_a", "_b"))
    m["gap"] = m["share_mean_a"] - m["share_mean_b"]
    m["noise"] = np.sqrt(m["share_sd_a"] ** 2 + m["share_sd_b"] ** 2)
    m["differs"] = m["gap"].abs() > 2 * m["noise"].clip(lower=0.01)   # floor avoids "infinite precision"
    out = m[["feature", "share_mean_a", "share_mean_b", "gap", "noise", "differs"]].copy()
    out.columns = ["feature", "share_a", "share_b", "gap", "split_noise", "differs"]
    return out.assign(label_a=label_a, label_b=label_b)


def binary_effects(fit, train, test, features, task):
    """Average change in the model's estimate when a flag is switched 0 -> 1 (others unchanged).

    rating: change in predicted score. install: change in expected install tier index.
    For `price`: paid (median paid price in training data) versus free.
    This is a partial-dependence style check of direction, averaged over the test apps.
    """
    out = []
    Xte = test[features]

    def est(X):
        if task == "rating":
            return fit.predict(X)
        return fit.predict_proba(X) @ np.asarray(fit.classes_, float)

    for col in [c for c in md.BINARY if c in features]:
        X1, X0 = Xte.copy(), Xte.copy()
        X1[col], X0[col] = 1, 0
        out.append({"feature": col, "contrast": "yes vs no", "mean_change": float((est(X1) - est(X0)).mean())})
    if "price" in features:
        paid = train.loc[train["price"] > 0, "price"]
        if len(paid):
            X1, X0 = Xte.copy(), Xte.copy()
            X1["price"], X0["price"] = float(paid.median()), 0.0
            out.append({"feature": "price", "contrast": f"paid ({paid.median():.2f}) vs free",
                        "mean_change": float((est(X1) - est(X0)).mean())})
    return pd.DataFrame(out)
