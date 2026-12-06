"""Shared settings. All members agree on changes here."""
MIN_RATINGS = 100        # keep apps with >= 100 ratings and a valid score
MIN_GENRE_APPS = 200     # genres below this are reported as "Insufficient data"
MIN_PAID = 20            # min paid AND free apps before `price` can be modelled

# Fixed six install tiers: <=10K, 50K, 100K, 500K, 1M, 5M+
TIER_BOUNDS = [10_000, 50_000, 100_000, 500_000, 1_000_000]
TIER_LABELS = ["<=10K", "50K", "100K", "500K", "1M", "5M+"]
# ---- modelling (used by models/), added by the Modeling role ----------------
SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
N_ITER_GROUP = 8
N_ITER_GENRE = 5
N_BOOT = 300
PERM_REPEATS = 10
STABILITY_SEEDS = 5
MIN_CLASS_N = 10
TUNE_MAX_ROWS = 8_000
N_TREES = 200

# Pass rules (PENDING group approval)
MIN_R2_GAIN_GROUP = 0.03
MIN_R2_GAIN_GENRE = 0.05
MIN_F1_GAIN = 0.05
MIN_SPLIT_AGREEMENT = 0.8
