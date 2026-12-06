"""Shared settings. All members agree on changes here."""
MIN_RATINGS = 100        # keep apps with >= 100 ratings and a valid score
MIN_GENRE_APPS = 200     # genres below this are reported as "Insufficient data"
MIN_PAID = 20            # min paid AND free apps before `price` can be modelled

# Fixed six install tiers: <=10K, 50K, 100K, 500K, 1M, 5M+
TIER_BOUNDS = [10_000, 50_000, 100_000, 500_000, 1_000_000]
TIER_LABELS = ["<=10K", "50K", "100K", "500K", "1M", "5M+"]