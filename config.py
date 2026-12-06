"""Shared settings. Every value marked PENDING needs group approval before final results."""

# ---- data preparation (used by data_prep.py / tables.py) ------------------
MIN_RATINGS = 100          # from the project plan
MIN_GENRE_APPS = 200       # from the project plan
MIN_PAID = 30              # PENDING: min paid AND min free apps before `price` is modelled in a genre

# Install tiers 0..3 (data_prep.installs_to_tier uses searchsorted(side="left"), so a bracket that
# equals a bound falls in the LOWER tier). Numbers are bracket lower bounds ("10,000+" = 10000).
# Chosen from the real filtered data so every tier is populated (see tiers in run_report.md).
TIER_BOUNDS = [10_000, 100_000, 1_000_000]
TIER_LABELS = ["1K-10K", "50K-100K", "500K-1M", "5M+"]

# ---- modelling (used by models/) ------------------------------------------
SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
N_ITER_GROUP = 8          # random-search candidates for Games / Nongames models
N_ITER_GENRE = 5           # ... for genre models (smaller data)
N_BOOT = 300               # bootstrap resamples of the test set for confidence intervals
PERM_REPEATS = 10          # permutation-importance repeats
STABILITY_SEEDS = 5        # repeated splits used to judge whether importances really differ
MIN_CLASS_N = 10           # install tier needs >= this many apps in a unit to be modelled

# "Meaningful improvement over baseline" rules.  PENDING group approval.  Fixed BEFORE the final run.
# Gain is measured over the STRONGEST reference baseline (see modeling.baseline_predictions):
#   rating : gain = test R2 of the model minus R2 of the reference baseline
#            reference = genre-mean baseline in the Games / Nongames models, global mean in genre models
#   install: gain = macro-F1 of the model minus the better of {chance guessing, genre-majority tier}
MIN_R2_GAIN_GROUP = 0.03   # rating, Games / Nongames models (beyond what genre alone explains)
MIN_R2_GAIN_GENRE = 0.05   # rating, single-genre models (reference is the plain mean, R2 ~ 0)
MIN_F1_GAIN = 0.05         # install tier, macro-F1 points
MIN_SPLIT_AGREEMENT = 0.8  # the gain must be positive on at least 80% of the repeated splits
TUNE_MAX_ROWS = 8_000     # hyperparameter search uses at most this many training rows (final fit uses all)
N_TREES = 200               # Random Forest size (fixed, not tuned)
