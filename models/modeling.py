"""Step 3: baselines, model comparison, hyperparameter tuning and evaluation.

Two tasks:  "rating"  -> regression on `score`
            "install" -> classification on `tier0` (install tier)

For each task we compare: baseline(s), a simple linear model and Random Forest (the
project's primary model). All preprocessing sits inside a
scikit-learn Pipeline, so encoders and scalers are learned from training data only.
"""
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import config as cfg

BINARY = ["contains_ads", "offers_iap"]
NUMERIC = ["price", "app_age", "days_since_update"]
PRIMARY = "RandomForest"          # the project's main model
LINEAR = {"rating": "Ridge", "install": "LogisticRegression"}


# ---------------------------------------------------------------- features
def feature_list(genre_as_predictor, price_ok):
    """Predictors for one unit.

    `free` is left out on purpose: it is price == 0, so it carries no extra information
    and would split importance with `price`. `price` is dropped for genres that fail
    the paid/free minimum (cfg.MIN_PAID).
    """
    nums = [c for c in NUMERIC if c != "price" or price_ok]
    cats = ["content_rating"] + (["genre"] if genre_as_predictor else [])
    return BINARY + nums + cats


def make_preprocessor(features, scale):
    bins = [c for c in BINARY if c in features]
    nums = [c for c in NUMERIC if c in features]
    if scale:   # linear models: log-transform the skewed numbers, then standardise
        num_t = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("sc", StandardScaler())])
    else:
        num_t = "passthrough"
    parts = [("num", num_t, nums), ("bin", "passthrough", bins),
             # rare content ratings (<1%) are pooled, as described in the data tables
             ("cr", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                                  sparse_output=False), ["content_rating"])]
    if "genre" in features:
        parts.append(("ge", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["genre"]))
    return ColumnTransformer(parts)


def model_specs(task, features, seed):
    """{name: (pipeline, search space)}: a simple linear model and the Random Forest.

    Random Forest set-up: no scaling or log transform (trees only compare values), 0/1 flags
    and numbers passed through, categories one-hot encoded, a FIXED number of trees (more trees
    never hurts, so it is not tuned) and the settings that control overfitting tuned instead:
    max_depth, min_samples_leaf (important for noisy targets like ratings) and max_features.
    """
    P = lambda scale: make_preprocessor(features, scale)
    forest_space = {"m__max_depth": [4, 6, 8, 12, None], "m__min_samples_leaf": [5, 10, 20, 50, 100]}
    if task == "rating":
        return {
            "Ridge": (Pipeline([("prep", P(True)), ("m", Ridge())]),
                      {"m__alpha": loguniform(1e-2, 1e3)}),
            "RandomForest": (Pipeline([("prep", P(False)),
                                       ("m", RandomForestRegressor(n_estimators=cfg.N_TREES, n_jobs=1,
                                                                   random_state=seed))]),
                             {**forest_space, "m__max_features": [0.3, 0.5, 0.8, 1.0]}),
        }
    return {
        "LogisticRegression": (Pipeline([("prep", P(True)),
                                         ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
                               {"m__C": loguniform(1e-3, 1e2)}),
        "RandomForest": (Pipeline([("prep", P(False)),
                                   ("m", RandomForestClassifier(n_estimators=cfg.N_TREES,
                                                                class_weight="balanced_subsample",
                                                                n_jobs=1, random_state=seed))]),
                         {**forest_space, "m__max_features": ["sqrt", 0.5, 0.8]}),
    }


# ----------------------------------------------------------------- metrics
def _codes(y, classes):
    return np.searchsorted(classes, y)


def macro_f1(y_true, y_pred, classes):
    """Fast macro-F1 over `classes` (used inside the bootstrap)."""
    k = len(classes)
    cm = np.bincount(_codes(y_true, classes) * k + _codes(y_pred, classes), minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return f1.mean()


def reg_metrics(y, p):
    return {"mae": mean_absolute_error(y, p), "rmse": mean_squared_error(y, p) ** 0.5,
            "r2": r2_score(y, p)}


def clf_metrics(y, p, classes):
    return {"macro_f1": macro_f1(y, p, classes), "balanced_acc": balanced_accuracy_score(y, p),
            "accuracy": accuracy_score(y, p), "within1_acc": float((np.abs(y - p) <= 1).mean())}


def class_shares(y, classes):
    return np.bincount(_codes(y, classes), minlength=len(classes)) / len(y)


def chance_macro_f1(p, q):
    """Expected macro-F1 of guessing each tier at random in proportion to its TRAINING share p,
    on a test set whose tier shares are q (per tier: 2pq/(p+q)). Always about 1/n_tiers."""
    den = p + q
    return float(np.mean(np.divide(2 * p * q, den, out=np.zeros_like(den), where=den > 0)))


def baseline_predictions(task, train, test, features):
    """Baseline predictions for the test set, all learned from the TRAINING data only.

    The genre baselines exist only where genre is a predictor (Games / Nongames models);
    inside a single genre the plain mean / majority already is the genre baseline.
    """
    if task == "rating":
        ytr = train["score"].to_numpy(float)
        out = {"Baseline-mean": np.full(len(test), ytr.mean()),
               "Baseline-median": np.full(len(test), np.median(ytr))}
        if "genre" in features:
            gm = train.groupby("genre")["score"].mean()
            out["Baseline-genre-mean"] = test["genre"].map(gm).fillna(ytr.mean()).to_numpy(float)
        return out
    ytr = train["tier0"].to_numpy(int)
    mode = int(pd.Series(ytr).value_counts().idxmax())
    out = {"Baseline-majority": np.full(len(test), mode)}
    if "genre" in features:
        gm = train.groupby("genre")["tier0"].agg(lambda s: s.value_counts().idxmax())
        out["Baseline-genre-majority"] = test["genre"].map(gm).fillna(mode).to_numpy(int)
    return out


def point_gain(task, y, pred, base, classes=None, p_train=None):
    """Gain of `pred` over the STRONGEST reference baseline. Returns (gain, reference name, reference score).

    rating : R2(model) - R2(reference), reference = genre-mean if available else global mean
    install: macro-F1(model) - max(chance, genre-majority)
    """
    if task == "rating":
        ref = "Baseline-genre-mean" if "Baseline-genre-mean" in base else "Baseline-mean"
        sst = ((y - y.mean()) ** 2).sum()
        r2_ref = 1 - ((y - base[ref]) ** 2).sum() / sst
        return (1 - ((y - pred) ** 2).sum() / sst) - r2_ref, ref, float(r2_ref)
    cands = {"Baseline-chance": chance_macro_f1(p_train, class_shares(y, classes))}
    if "Baseline-genre-majority" in base:
        cands["Baseline-genre-majority"] = macro_f1(y, base["Baseline-genre-majority"], classes)
    ref = max(cands, key=cands.get)
    return macro_f1(y, pred, classes) - cands[ref], ref, cands[ref]


def bootstrap_gain(task, y, pred, base, rng, B, classes=None, p_train=None):
    """95% interval of the gain, resampling the test set (the baseline is re-scored on every resample)."""
    n = len(y)
    if task == "rating":
        ref = "Baseline-genre-mean" if "Baseline-genre-mean" in base else "Baseline-mean"
        idx = rng.integers(0, n, (B, n))
        yb = y[idx]
        sst = ((yb - yb.mean(1, keepdims=True)) ** 2).sum(1)
        g = (((yb - base[ref][idx]) ** 2).sum(1) - ((yb - pred[idx]) ** 2).sum(1)) / sst
        return np.percentile(g, [2.5, 97.5])
    g = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        ref = chance_macro_f1(p_train, class_shares(y[i], classes))
        if "Baseline-genre-majority" in base:
            ref = max(ref, macro_f1(y[i], base["Baseline-genre-majority"][i], classes))
        g[b] = macro_f1(y[i], pred[i], classes) - ref
    return np.percentile(g, [2.5, 97.5])


# ------------------------------------------------------------- one unit
def prepare_split(df, task, seed):
    """80:20 split BEFORE any fitting. Install split is stratified by tier.

    Install tiers with fewer than cfg.MIN_CLASS_N apps in this unit are excluded
    (cannot be stratified or cross-validated); they are reported, not hidden.
    """
    dropped = []
    if task == "install":
        counts = df["tier0"].value_counts()
        dropped = sorted(int(t) for t in counts[counts < cfg.MIN_CLASS_N].index)
        df = df[~df["tier0"].isin(dropped)]
        if df["tier0"].nunique() < 2:
            return None, dropped
    y = df["score"] if task == "rating" else df["tier0"]
    tr, te = train_test_split(df.index, test_size=cfg.TEST_SIZE, random_state=seed,
                              stratify=y if task == "install" else None)
    return (df.loc[tr], df.loc[te]), dropped


def _target(df, task):
    return df["score"].to_numpy(float) if task == "rating" else df["tier0"].to_numpy(int)


def tune(est, space, X, y, task, n_iter, seed, n_jobs):
    """Random search with CV on TRAINING data only; the winner is refit on all training data."""
    if task == "rating":
        cv, scoring = KFold(cfg.CV_FOLDS, shuffle=True, random_state=seed), "r2"
    else:
        cv, scoring = StratifiedKFold(cfg.CV_FOLDS, shuffle=True, random_state=seed), "f1_macro"
    if len(X) > cfg.TUNE_MAX_ROWS:   # keep big groups fast: search on a subsample, refit on everything
        sub = X.sample(cfg.TUNE_MAX_ROWS, random_state=seed).index
        Xs, ys = X.loc[sub], pd.Series(y, index=X.index).loc[sub].to_numpy()
    else:
        Xs, ys = X, y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rs = RandomizedSearchCV(est, space, n_iter=n_iter, cv=cv, scoring=scoring, refit=False,
                                random_state=seed, n_jobs=n_jobs, error_score="raise")
        rs.fit(Xs, ys)
        best = clone(est).set_params(**rs.best_params_).fit(X, y)
    return best, rs.best_params_, float(rs.best_score_)


def evaluate_unit(df, task, features, n_iter, seed=None, n_jobs=-1, keep_fits=True):
    """Fit and evaluate the baseline ladder and every compared model on one unit (a group or a genre).

    Returns (rows, artefacts, dropped_tiers). rows: one dict per baseline / model.
    """
    seed = cfg.SEED if seed is None else seed
    split, dropped = prepare_split(df, task, seed)
    if split is None:
        return [], None, dropped
    train, test = split
    Xtr, Xte = train[features], test[features]
    ytr, yte = _target(train, task), _target(test, task)
    classes = np.unique(ytr) if task == "install" else None
    p_train = class_shares(ytr, classes) if task == "install" else None
    rng = np.random.default_rng(seed)
    is_group = "genre" in features
    thr = (cfg.MIN_R2_GAIN_GROUP if is_group else cfg.MIN_R2_GAIN_GENRE) if task == "rating" else cfg.MIN_F1_GAIN
    metrics = (lambda p: reg_metrics(yte, p)) if task == "rating" else (lambda p: clf_metrics(yte, p, classes))
    common = dict(n_train=len(train), n_test=len(test))

    # ---- baseline ladder
    base = baseline_predictions(task, train, test, features)
    rows = [dict(model=n, is_baseline=True, **common, **metrics(p)) for n, p in base.items()]
    if task == "install":
        rows.append(dict(model="Baseline-chance", is_baseline=True, **common,
                         macro_f1=chance_macro_f1(p_train, class_shares(yte, classes))))

    # ---- compared models (tuned on training data only)
    fits, best_params = {}, {}
    for name, (est, space) in model_specs(task, features, seed).items():
        t0 = time.time()
        fit, bp, cv_score = tune(est, space, Xtr, ytr, task, n_iter, seed, n_jobs)
        pred = fit.predict(Xte)
        gain, ref, ref_score = point_gain(task, yte, pred, base, classes, p_train)
        lo, hi = bootstrap_gain(task, yte, pred, base, rng, cfg.N_BOOT, classes, p_train)
        row = dict(model=name, is_baseline=False, **common, cv_score_train=cv_score,
                   tune_seconds=round(time.time() - t0, 1),
                   best_params=str({k.split("__")[-1]: (round(v, 4) if isinstance(v, float) else v)
                                    for k, v in bp.items()}),
                   **metrics(pred), reference=ref, reference_score=ref_score, gain=gain,
                   gain_ci_low=lo, gain_ci_high=hi, threshold=thr)
        if task == "rating":    # secondary, easy-to-read metric: MAE improvement over the same reference
            ref_mae = reg_metrics(yte, base[ref])["mae"]
            row["mae_gain_vs_ref_pct"] = (ref_mae - row["mae"]) / ref_mae * 100
        meets = gain >= thr
        row["meets_threshold"] = bool(meets)
        row["status"] = ("Useful - interpret" if meets and lo > 0 else
                         "Borderline - CI includes 0" if meets else
                         "Below threshold - do not interpret")
        rows.append(row)
        fits[name], best_params[name] = fit, bp
    art = {"fits": fits, "train": train, "test": test, "features": features,
           "best_params": best_params, "classes": classes} if keep_fits else None
    return rows, art, dropped
