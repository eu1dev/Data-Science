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

Units by outcome: 24 Useful, 8 Borderline, 4 Below threshold

- **Games (all genres)**: gain +0.111 [+0.081, +0.137]; macro-F1 0.286 vs 0.175 for the genre-majority baseline; within-one-tier accuracy 0.640 vs 0.456 for always guessing the majority tier; linear-model gain +0.081; repeated splits: mean +0.117, positive on 100%; **Useful - interpret**
- **Nongames (all genres)**: gain +0.097 [+0.084, +0.111]; macro-F1 0.264 vs 0.167 for the chance baseline; within-one-tier accuracy 0.614 vs 0.541 for always guessing the majority tier; linear-model gain +0.058; repeated splits: mean +0.098, positive on 100%; **Useful - interpret**

## What to do about weaknesses (rule-based, read with the numbers above)

- **For rating, the Random Forest barely beats the linear model** (median gain difference -0.003); say so honestly and consider the linear model as the main interpretable result.
- 34 unit-task models have <100 test apps ('indicative only'). With ~70 models tested, a few 'Useful' genre results are expected by chance: treat genre-level findings as exploratory.
- 15 units met the threshold on the main split but were borderline (interval includes 0 or gain not stable across splits): not interpreted.
- Importance and direction outputs exist only for units marked Useful. Group differences are called real only when they exceed split-to-split noise (see group_comparisons.csv).
