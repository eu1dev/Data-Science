# Modeling process and results: from baseline to trained model

**Project:** App characteristics associated with user ratings and install popularity across Google Play genres
**Role:** Modeling and Pipeline | **Branch:** `model`
**Data:** Google Play Apps 2026 sample (100,013 records) | **Random seed:** 42
**Settings:** the team's shared `data-prep/config.py` (six install tiers, `MIN_PAID = 20`) plus the modeling block appended at its end.

All numbers below come from one full run of `models/run_pipeline.py` on the real dataset. The run was
reproduced independently on two machines (different Python versions) and gave identical group-level
numbers and identical results for all 68 genre-level models. They describe **predictive patterns, not
causes**, and they apply to apps with at least 100 ratings.

---

## 1. What the models try to do

| Question | Outcome | Model type |
|---|---|---|
| Can app characteristics predict an app's **rating**? | `score` (1 to 5) | regression |
| Can app characteristics predict an app's **install popularity**? | install tier (6 levels) | classification |

Predictors: `contains_ads`, `offers_iap`, `price`, `content_rating`, `app_age`, `days_since_update`,
and `genre` (only in the Games and Non-games models). Identifiers, `ratings` and `reviews` are not used.
`free` is not used because it is the same information as `price == 0`.

We are not predicting scores we don't know. The scores already exist, so the prediction is a **test of
whether the characteristics carry real information** about the outcome.

## 2. Data preparation (data-prep role, summarized)

| Step | Apps left |
|---|---|
| Original records | 100,013 |
| Duplicate `app_id` removed | 100,013 |
| At least 100 ratings and a valid score | 23,872 |
| Valid release and update dates | 23,546 |
| Release date not after update date | 23,539 |
| Valid installs, flags and consistent price | 23,539 |
| In genres with at least 200 apps (**modeled**) | **22,164** |

- Only 24% of apps have enough ratings, so results describe established apps, not new or niche ones.
- 34 genres qualify (11 game, 23 non-game). 15 genres (1,375 apps) had under 200 apps and are reported as
  "insufficient data", not as "no relationship".
- `price` is modeled only in genres with at least 20 paid and 20 free apps (10 of 34 genres).
- Snapshot date: 2026-06-08. `app_age` and `days_since_update` are measured from it.

**Games: 5,657 apps. Non-games: 16,507 apps.**

### Install tiers (six tiers, from the team config)

The dataset gives install brackets (for example "10,000+"). Each bracket's lower bound is mapped to a tier:

| Tier | Brackets | Share of games | Share of non-games |
|---|---|---|---|
| 0: <=10K | 1,000+ to 10,000+ | 19.7% | 26.1% |
| 1: 50K | 50,000+ | 10.0% | 14.6% |
| 2: 100K | 100,000+ | 25.8% | 30.4% |
| 3: 500K | 500,000+ | 9.9% | 9.0% |
| 4: 1M | 1,000,000+ | 20.0% | 13.2% |
| 5: 5M+ | 5,000,000+ and above | 14.7% | 6.6% |

With six tiers, guessing at random is right only 1 time in 6 (macro-F1 of about 0.167), and the top tiers are
small in single genres. Tiers with fewer than 10 apps inside a unit are excluded from that unit and listed in
`results/model_results.csv` (column `install_tiers_dropped`).

## 3. Step by step

### Step 1: Separate games and non-games, then build units

The work is split first, using the `is_game` column. For each of the two categories we fit:

- one **group model** (all eligible genres of that category, with `genre` as a predictor), and
- one **genre model** for each eligible genre (11 game genres, 23 non-game genres).

That is 36 units, each modeled for ratings and for install tiers: 72 model sets in total.

### Step 2: Train/test split (before anything is learned)

Each unit is split 80:20 at random. The install split is stratified, so every tier appears in both parts.

| | Training | Test (hidden until the end) |
|---|---|---|
| Games | 4,525 | 1,132 |
| Non-games | 13,205 | 3,302 |

Encoders, tuning and baselines use **training data only**. The test set is used once, for scoring.
The data does not need to be balanced across genres. Large genres naturally count more in the group
models, which is why every genre also has its own model.

### Step 3: Baselines (the "guesser" the model must beat)

A model is only useful if it beats the strongest simple guess that applies. We use a ladder:

| Rung | Ratings | Install tiers |
|---|---|---|
| Floor | predict the overall mean | predict the most common tier |
| Reference only | predict the median | |
| **Strong baseline** | **predict each genre's mean** (group models) | **guess at chance level, or the genre's most common tier**, whichever scores higher |
| Competitor | Ridge regression | logistic regression |
| Main model | **Random Forest** | **Random Forest** |

Baseline scores on the test set:

| | Games | Non-games |
|---|---|---|
| Ratings R², overall mean | -0.000 | -0.001 |
| Ratings R², **genre mean** | **0.055** | **0.074** |
| Install macro-F1, always the most common tier | 0.068 | 0.078 |
| Install macro-F1, chance guessing | 0.167 | 0.167 |
| Install macro-F1, genre-majority tier | **0.175** | 0.127 |
| Strongest install baseline | genre-majority (0.175) | chance (0.167) |

- **R²** is the share of the variation in ratings a model explains (0 = no better than the average).
- **Macro-F1** scores every install tier equally, so predicting only the common tier cannot score well.
- Judging against the plain overall mean or the always-the-common-tier guess would have made the model look much better than it is. That is why the stronger baselines are used.

### Step 4: Preprocessing, set up for Random Forest

- No scaling or log transforms for the forest (trees only compare values).
- 0/1 flags and numbers pass through unchanged.
- Categories (`content_rating`, `genre`) are one-hot encoded. Content ratings under 1% are pooled as "rare".
- All of this sits inside a scikit-learn Pipeline, so nothing is learned from test data.
- The linear model (Ridge / logistic regression) uses a log transform and standardization, which linear models need.
- Class imbalance in install tiers is handled with class weights in both the forest and logistic regression.

### Step 5: Model comparison and tuning

Two models per outcome are compared: a simple linear model and the Random Forest (the project's main model).

- 200 trees (fixed; more trees do not cause overfitting, so it is not tuned).
- Tuned by random search with 5-fold cross-validation **on the training data only**: `max_depth`,
  `min_samples_leaf`, `max_features` (forest) and `alpha` / `C` (linear models). 8 candidates for group
  models, 5 for genre models. Rating tuning is scored on R², install tuning on macro-F1. Searches on more than
  8,000 rows use a random 8,000-row subsample, and the best settings are then refit on all training rows.
- The final model is scored once on the test set.

Chosen settings (group models, Random Forest):

| | Ratings | Installs |
|---|---|---|
| Games | leaf 5, max_features 0.3, no depth limit | leaf 5, max_features 0.5, depth 8 |
| Non-games | leaf 5, max_features 0.3, no depth limit | leaf 10, sqrt features, no depth limit |

Cross-validation and test scores agree (for example Games ratings R² 0.134 in CV vs 0.132 on the test set;
Non-games installs macro-F1 0.248 vs 0.264), so there is no sign of overfitting.

### Step 6: What counts as "passing"

Fixed before the final run (the pass rules are still **pending group approval**):

| Outcome | Gain measured as | Required |
|---|---|---|
| Ratings, group models | R² of the model minus R² of the **genre-mean** baseline | at least 0.03 |
| Ratings, single genre | R² of the model minus R² of the mean baseline | at least 0.05 |
| Install tiers | macro-F1 of the model minus the **stronger of chance and genre-majority** | at least 0.05 |

Two more conditions must hold:
1. The 95% bootstrap interval of the gain (resampling the test set 300 times) stays above zero.
2. The gain is positive on at least 80% of 5 **repeated random splits**, so one lucky split cannot decide it.

Results are labeled **Useful** (all conditions met), **Borderline** (size met but the interval includes zero or it is not stable), or **Below threshold**. Importance and direction are computed only for **Useful** models.

### Step 7: Importance and direction

- **Permutation importance on held-out data:** shuffle one feature and see how much the score drops. It is more reliable than the forest's built-in importance, which favors continuous features.
- Reported as a **share** of the total (so groups with different overall accuracy can be compared), with its variation across the repeated splits.
- **Direction:** the average change in prediction when a yes/no feature is switched from no to yes, or when price goes from free to the median paid price.

## 4. Results

### 4.1 Group models (the main results)

**Ratings**

| | Games | Non-games |
|---|---|---|
| Test R²: genre-mean baseline | 0.055 | 0.074 |
| Test R²: Ridge | 0.102 | 0.094 |
| Test R²: **Random Forest** | **0.132** | **0.135** |
| Average error (MAE), stars | 0.414 (genre baseline 0.444) | 0.522 (genre baseline 0.547) |
| **Gain over strong baseline** | **+0.078** [0.040, 0.113] | **+0.061** [0.045, 0.079] |
| Gain on 5 repeated splits | mean +0.107, positive 5 of 5 | mean +0.058, positive 5 of 5 |
| Forest minus Ridge | +0.030 | +0.041 |
| Status | **Useful** | **Useful** |

**Install tiers (6 tiers)**

| | Games | Non-games |
|---|---|---|
| Macro-F1: strongest baseline | 0.175 (genre-majority) | 0.167 (chance) |
| Macro-F1: logistic regression | 0.255 | 0.225 |
| Macro-F1: **Random Forest** | **0.286** | **0.264** |
| Balanced accuracy, forest (chance = 0.167) | 0.315 | 0.304 |
| Exact-tier accuracy, forest | 0.307 | 0.291 |
| **Gain over strong baseline** | **+0.111** [0.081, 0.137] | **+0.097** [0.084, 0.111] |
| Gain on 5 repeated splits | mean +0.117, positive 5 of 5 | mean +0.098, positive 5 of 5 |
| Forest minus logistic | +0.031 | +0.039 |
| Status | **Useful** | **Useful** |

Within-one-tier accuracy (forest vs always guessing the most common tier): Games 0.640 vs 0.456, Non-games 0.614 vs 0.541. The forest is ahead, but this is a lenient measure with six tiers, so macro-F1 stays the headline metric.

In plain words: with six tiers the exact install tier is hard to hit (about 3 in 10 correct, against 1 in 6 by guessing), but the model is clearly better than guessing and usually lands within one or two tiers.

### 4.2 Individual genres

| | Useful | Borderline | Below threshold |
|---|---|---|---|
| Ratings (34 genres) | 6 | 7 | 21 |
| Install tiers (34 genres) | 22 | 8 | 4 |

**Ratings, Useful:** Games: Arcade, Puzzle, Strategy. Non-games: Music & Audio, Personalization, Shopping.
**Ratings, Borderline** (not interpreted): Games: Action, Adventure, Card, Educational, Role Playing. Non-games: Health & Fitness, Sports.
**Ratings, Below threshold:** the other 21 genres, including Tools, Finance, Productivity, Education and Entertainment. For these, the recorded characteristics do not explain ratings beyond the genre average.

**Installs, Useful:** Games: Action, Adventure, Casual, Educational, Puzzle, Role Playing, Simulation, Strategy. Non-games: Books & Reference, Communication, Education, Entertainment, Finance, Food & Drink, Health & Fitness, Lifestyle, Music & Audio, Personalization, Photography, Shopping, Tools, Travel & Local.
**Installs, Borderline:** Games: Arcade, Board, Card. Non-games: Medical, News & Magazines, Social, Sports, Video Players & Editors.
**Installs, Below threshold:** Art & Design, Business, Maps & Navigation, Productivity.

For single-genre ratings the Random Forest does **not** beat Ridge (median difference -0.005, and it wins in only 44% of genres). For installs it beats logistic regression in 85% of genres (median +0.036).

**Caution:** 34 of the 72 genre and group models have fewer than 100 test apps, and about 70 models were tested, so a few genre "Useful" results are expected by chance. Treat genre-level results as exploratory.

### 4.3 What drives the predictions (group models, share of importance)

| Rank | Games ratings | Non-games ratings | Games installs | Non-games installs |
|---|---|---|---|---|
| 1 | genre 0.39 | genre 0.49 | app age 0.29 | days since update 0.25 |
| 2 | in-app purchases 0.24 | ads 0.19 | days since update 0.19 | app age 0.22 |
| 3 | days since update 0.12 | days since update 0.12 | ads 0.16 | genre 0.22 |
| 4 | app age 0.11 | app age 0.11 | genre 0.14 | ads 0.14 |
| 5 | content rating 0.06 | in-app purchases 0.05 | price 0.12 | in-app purchases 0.09 |
| 6 | ads 0.04 | content rating 0.03 | in-app purchases 0.09 | content rating 0.05 |
| 7 | price 0.04 | price 0.01 | content rating 0.02 | price 0.03 |

**Direction** (average change in the prediction; ratings in stars, installs in tiers on the 0 to 5 scale):

| | Ads (yes vs no) | In-app purchases (yes vs no) | Paid vs free |
|---|---|---|---|
| Games ratings | +0.01 | +0.18 | +0.09 |
| Non-games ratings | +0.19 | +0.03 | +0.07 |
| Games installs | +0.60 | +0.20 | -1.40 |
| Non-games installs | +0.47 | +0.42 | -1.01 |

These are associations. They do not show that adding ads or purchases causes higher ratings or installs
(popular apps may simply be the ones that monetize). Direction for app age and update recency is **not
included** (see section 7).

### 4.4 Answers to the research hypotheses

| Hypothesis | What the evidence shows |
|---|---|
| **H1** genre-specific relationships | Importance tables per genre exist (`genre_importance_matrix_*.csv`) for the 6 rating genres and 22 install genres that passed. Only those genres can be compared; the rest are "not reliably assessed". |
| **H2** ratings vs installs use different features | **Supported.** Ratings depend mostly on genre and monetization (in-app purchases, ads). Installs depend mostly on app age and update recency. The gaps exceed the split-to-split noise. |
| **H3** games vs non-games differ | **Supported for ratings:** in-app purchases matter far more in games (0.24 vs 0.05), ads matter more in non-games (0.19 vs 0.04). **For installs:** price matters more in games (0.12 vs 0.03), and app age vs update recency swap order. |
| **H4** useful beyond a simple baseline | **Installs: supported** (about +0.10 macro-F1 over the strongest baseline, all repeated splits positive). **Ratings: supported but modest**, about 6 to 8 points of R² beyond genre. |

## 5. Plain-language conclusion

- Install popularity can be predicted clearly better than guessing from app age, update recency, genre and ads, though the exact tier is hit only about 3 times in 10 because there are six tiers.
- Ratings are only modestly predictable. Genre explains part of the rating, and app characteristics add a small but real and stable amount on top.
- The Random Forest earns its place over the simple model in the group models and for install tiers, but not for single-genre ratings.

## 6. Limitations and corrections

1. **Selection:** only apps with at least 100 ratings are modeled (24% of the data). Results do not apply to new or little-used apps.
2. **Association, not cause:** importance and direction describe prediction patterns only.
3. **Small genres:** wide uncertainty; exploratory only. The top install tiers are small inside single genres, and tiers with under 10 apps are dropped there.
4. **Rating noise:** apps with about 100 ratings have noisy average scores, which limits how well any model can do.
5. **Genre dominates ratings** in the group models. Always mention that app characteristics add to it.
6. **Choices made after looking at data** (disclosed for transparency): the rating baseline was changed from "best of mean and median" to the plan's mean and then to the stronger genre-mean baseline, and the pass thresholds were revised after the first real run. The final pass rules in Step 6 were fixed before the final run but are still **pending group approval**.
7. **Earlier drafts are superseded.** Before the team's six-tier config was merged, a four-tier draft reported larger install gains (about +0.15 and +0.14), and an early draft judged ratings against the weak overall-mean baseline ("+9.8% MAE"). Use only the numbers in this document.

## 7. Changes from the original plan

| Original plan | Now | Why |
|---|---|---|
| Random Forest only | Random Forest plus a linear model | the course guideline requires comparing at least two models |
| Mean baseline for ratings, most-common tier for installs | baseline ladder with genre-mean, chance and genre-majority | the simple baselines were too easy to beat |
| Tuning "where sufficient data" | random search with 5-fold CV on all units | made explicit |
| Improvement threshold undefined | defined (Step 6) | the rule decides what gets interpreted |
| Single train/test split | plus 5 repeated splits and bootstrap intervals | one split can be lucky |
| Importance by permutation, with partial dependence plots | permutation importance plus direction for ads, purchases and price | partial dependence for app age and update recency is **not done yet** |
| `free` and `price` both predictors | `price` only | they carry the same information |

## 8. Reproducing this

Follow `HOW_TO_RUN.md`. The random seed is fixed at 42, so the same data, code and `data-prep/config.py` give the same results.