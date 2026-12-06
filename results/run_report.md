# Modelling run report (auto-generated)

## How models are judged

Every model is compared with the **strongest baseline that applies**, not with a trivial one:

- Ratings: global mean (floor), median (reference), **genre mean** (Games / Nongames models). Gain = test R2 minus the reference baseline's R2. Needed: >= 0.03 (group models), >= 0.05 (single-genre models).
- Install tiers: majority tier (reference only), **chance guessing**, **genre-majority tier** (group models). Gain = macro-F1 minus the better of chance and genre-majority. Needed: >= 0.05.
- In both: the 95% bootstrap interval of the gain must be above 0, and the gain must be positive on at least 80% of 5 repeated random splits. The linear model (Ridge / logistic) is reported next to the forest as the honest competitor.

## Ratings (regression)

Units by outcome: 21 Below threshold, 8 Useful, 7 Borderline

- **Games (all genres)**: gain +0.078 [+0.040, +0.113]; R2 0.133 vs 0.055 for the genre-mean baseline; MAE 0.414 (+6.7% vs that baseline); linear-model gain +0.048; repeated splits: mean +0.107, positive on 100%; **Useful - interpret**
- **Nongames (all genres)**: gain +0.061 [+0.045, +0.079]; R2 0.135 vs 0.074 for the genre-mean baseline; MAE 0.522 (+4.5% vs that baseline); linear-model gain +0.020; repeated splits: mean +0.058, positive on 100%; **Useful - interpret**

## Install tier (classification)

Units by outcome: 28 Useful, 7 Borderline, 1 Below threshold

- **Games (all genres)**: gain +0.150 [+0.117, +0.180]; macro-F1 0.442 vs 0.292 for the genre-majority baseline; within-one-tier accuracy 0.846 vs 0.853 for always guessing the majority tier; linear-model gain +0.119; repeated splits: mean +0.171, positive on 100%; **Useful - interpret**
- **Nongames (all genres)**: gain +0.139 [+0.123, +0.155]; macro-F1 0.389 vs 0.250 for the chance baseline; within-one-tier accuracy 0.832 vs 0.934 for always guessing the majority tier; linear-model gain +0.075; repeated splits: mean +0.138, positive on 100%; **Useful - interpret**

## What to do about weaknesses (rule-based, read with the numbers above)

- **For rating, the Random Forest barely beats the linear model** (median gain difference -0.003); say so honestly and consider the linear model as the main interpretable result.
- Within-one-tier accuracy is mostly BELOW what always guessing the majority tier achieves, because the balanced forest trades exact-tier hits for rare tiers. Do not present within-one accuracy as a strength.
- 34 unit-task models have <100 test apps ('indicative only'). With ~70 models tested, a few 'Useful' genre results are expected by chance: treat genre-level findings as exploratory.
- 14 units met the threshold on the main split but were borderline (interval includes 0 or gain not stable across splits): not interpreted.
- Importance and direction outputs exist only for units marked Useful. Group differences are called real only when they exceed split-to-split noise (see group_comparisons.csv).
