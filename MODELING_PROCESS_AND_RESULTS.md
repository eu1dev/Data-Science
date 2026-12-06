# Modeling process and results: from baseline to trained model

**Project:** App characteristics associated with user ratings and install popularity across Google Play genres
**Role:** Modeling and Pipeline
**Data:** Google Play Apps 2026 sample (100,013 records) | **Random seed:** 42

All numbers below come from one full run of `models/run_pipeline.py` on the real dataset. They describe
**predictive patterns**, not causes, and they apply to apps with at least 100 ratings.

---

## 1. What the models try to do

| Question | Outcome | Model type |
|---|---|---|
| Can app characteristics predict an app's **rating**? | `score` (1 to 5) | regression |
| Can app characteristics predict an app's **install popularity**? | install tier (4 levels) | classification |

Predictors: `contains_ads`, `offers_iap`, `price`, `content_rating`, `app_age`, `days_since_update`,
and `genre` (only in the Games and Non-games models). Identifiers, `ratings` and `reviews` are not used.
`free` is not used because it is the same information as `price == 0`.

We are not predicting scores we don't know. The scores already exist, so the prediction is a **test of
whether the characteristics carry real information** about the outcome.

## 2. Data preparation (done by the data-prep role, summarized)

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
- Snapshot date: 2026-06-08. `app_age` and `days_since_update` are measured from it.

**Games: 5,657 apps. Non-games: 16,507 apps.**

### Install tiers

The dataset gives install brackets (for example "10,000+"). They were grouped into four tiers, using each bracket's lower bound:

| Tier | Brackets | Share of games | Share of non-games |
|---|---|---|---|
| 0: 1K to 10K | 1,000+ to 10,000+ | 19.7% | 26.1% |
| 1: 50K to 100K | 50,000+ to 100,000+ | 35.8% | 45.0% |
| 2: 500K to 1M | 500,000+ to 1,000,000+ | 29.9% | 22.2% |
| 3: 5M+ | 5,000,000+ and above | 14.7% | 6.6% |

Four tiers were chosen after looking at the filtered data, because a six-tier version left the top tier with
only 18 apps in total. **This cutoff choice needs group approval** (`config.py`, marked PENDING).

## 3. Step by step

### Step 1: Separate games and non-games, then build units

The work is split first, using the `is_game` column. For each of the two categories we fit:

- one **group model** (all eligible genres of that category, with `genre` as a predictor), and
- one **genre model** for each eligible genre (11 game genres, 23 non-game genres).

That is 36 units, each modeled for ratings and for install tiers: 72 model sets in total.

### Step 2: Train/test split (before anything is learned)

Each unit is split 80:20 at random. The install split is stratified, so every tier appears in both parts.
Install tiers with fewer than 10 apps in a unit are excluded from that unit and reported.

| | Training | Test (hidden until the end) |
|---|---|---|
| Games | 4,525 | 1,132 |
| Non-games | 13,205 | 3,302 |

Encoders, tuning and baselines use **training data only**. The test set is touched once, for scoring.
The data does not need to be balanced across genres. Large genres naturally count more in the group models,
which is why every genre also has its own model.

### Step 3: Baselines (the "guesser" the model must beat)

A model is only useful if it beats the strongest simple guess that applies. We use a ladder:

| Rung | Ratings | Install tiers |
|---|---|---|
| Floor | predict the overall mean | predict the most common tier |
| Reference only | predict the median | |
| **Strong baseline** | **predict each genre's mean** (group models) | **guess tiers at chance level, or the genre's most common tier**, whichever scores higher |
| Competitor | Ridge regression | logistic regression |
| Main model | **Random Forest** | **Random Forest** |

Baseline scores on the test set:

| | Games | Non-games |
|---|---|---|
| Ratings R², overall mean | -0.000 | -0.001 |
| Ratings R², **genre mean** | **0.055** | **0.074** |
| Install macro-F1, always the common tier | 0.132 | 0.155 |
| Install macro-F1, chance | 0.250 | 0.250 |
| Install macro-F1, **genre-majority tier** | **0.292** | 0.155 |

Notes for readers:
- **R²** is the share of the variation in ratings a model explains (0 = no better than the average).
- **Macro-F1** scores every install tier equally, so predicting only the common tier cannot score well.
- In non-games the genre-majority guess equals the global majority (the same tier is common everywhere), so chance (0.25) is the strongest baseline.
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
  models, 5 for genre models. Rating tuning is scored on R², install tuning on macro-F1.
- The best settings are refit on all training data and scored once on the test set.

Chosen settings (group models):

| | Ratings | Installs |
|---|---|---|
| Games forest | leaf 5, max_features 0.3, no depth limit | leaf 10, sqrt features, no depth limit |
| Non-games forest | leaf 5, max_features 0.3, no depth limit | leaf 10, sqrt features, no depth limit |

Cross-validation scores agree with test scores (for example Games ratings R² 0.134 in CV vs 0.132 on the test set), so there is no sign of overfitting.

### Step 6: What counts as "passing"

Fixed before the final run (marked PENDING for group approval):

| Outcome | Gain measured as | Required |
|---|---|---|
| Ratings, group models | R² of the model minus R² of the **genre-mean** baseline | at least 0.03 |
| Ratings, single genre | R² of the model minus R² of the mean baseline | at least 0.05 |
| Install tiers | macro-F1 of the model minus the **stronger of chance and genre-majority** | at least 0.05 |

Two more conditions must hold:
1. The 95% bootstrap interval of the gain (resampling the test set 300 times) stays above zero.
2. The gain is positive on at least 80% of 5 **repeated random splits**, so one lucky split cannot decide it.

Results are labeled **Useful** (all conditions met), **Borderline** (met the size but the interval includes zero or it is not stable), or **Below threshold**. Importance and direction are computed only for **Useful** models.

### Step 7: Importance and direction

- **Permutation importance on held-out data:** shuffle one feature and see how much the score drops.
  It is more reliable than the forest's built-in importance, which favors continuous features.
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
| Average error (MAE), stars | 0.414 (baseline 0.444) | 0.522 (baseline 0.547) |
| **Gain over strong baseline** | **+0.078** [0.040, 0.113] | **+0.061** [0.045, 0.079] |
| Gain on 5 repeated splits | mean +0.107, positive 5 of 5 | mean +0.058, positive 5 of 5 |
| Forest minus Ridge | +0.03 | +0.04 |
| Status | **Useful** | **Useful** |

**Install tiers**

| | Games | Non-games |
|---|---|---|
| Macro-F1: strongest baseline | 0.292 (genre-majority) | 0.250 (chance) |
| Macro-F1: logistic regression | 0.411 | 0.325 |
| Macro-F1: **Random Forest** | **0.442** | **0.389** |
| Balanced accuracy, forest (guessing = 0.25) | 0.467 | 0.459 |
| **Gain over strong baseline** | **+0.150** [0.117, 0.180] | **+0.139** [0.123, 0.155] |
| Gain on 5 repeated splits | mean +0.171, positive 5 of 5 | mean +0.138, positive 5 of 5 |
| Forest minus logistic | +0.03 | +0.06 |
| Status | **Useful** | **Useful** |

**Warning about within-one-tier accuracy.** The forest gets 85% (games) and 83% (non-games) of apps within one tier of the right one. Always guessing the middle tier gets 85% and 93%, so this metric flatters the model. **Do not present it as a strength.**

### 4.2 Individual genres

| | Useful | Borderline | Below threshold |
|---|---|---|---|
| Ratings (34 genres) | 6 | 7 | 21 |
| Install tiers (34 genres) | 26 | 7 | 1 |

**Ratings, Useful:** Games: Arcade, Puzzle, Strategy. Non-games: Music & Audio, Personalization, Shopping.
**Ratings, Borderline** (not interpreted): Games: Action, Adventure, Card, Educational, Role Playing. Non-games: Health & Fitness, Sports.
**Ratings, Below threshold:** 21 genres, including Tools, Finance, Productivity, Education and Entertainment. For these, the recorded characteristics do not explain ratings beyond the genre average.

**Installs, Useful:** every genre except these. **Borderline:** Games: Arcade, Card. Non-games: Art & Design, Communication, Maps & Navigation, Medical, Sports. **Below threshold:** Business.

For single genres, the Random Forest does **not** beat Ridge on ratings (median difference -0.005), but it beats logistic regression on installs in about three of four genres.

**Caution:** most genre test sets have under 100 apps, and about 70 models were tested, so a few genre "Useful" results are expected by chance. Treat genre-level results as exploratory.

### 4.3 What drives the predictions (group models, share of importance)

| Rank | Games ratings | Non-games ratings | Games installs | Non-games installs |
|---|---|---|---|---|
| 1 | genre 0.39 | genre 0.49 | app age 0.27 | days since update 0.25 |
| 2 | in-app purchases 0.24 | ads 0.19 | genre 0.21 | app age 0.23 |
| 3 | days since update 0.12 | days since update 0.12 | days since update 0.20 | genre 0.21 |
| 4 | app age 0.11 | app age 0.11 | ads 0.11 | ads 0.16 |
| 5 | content rating 0.06 | in-app purchases 0.05 | in-app purchases 0.09 | in-app purchases 0.09 |
| 6 | ads 0.04 | content rating 0.03 | price 0.08 | content rating 0.04 |
| 7 | price 0.04 | price 0.01 | content rating 0.04 | price 0.03 |

**Direction** (average change in the prediction; ratings in stars, installs in tiers of 0 to 3):

| | Ads (yes vs no) | In-app purchases (yes vs no) | Paid vs free |
|---|---|---|---|
| Games ratings | +0.01 | +0.18 | +0.09 |
| Non-games ratings | +0.19 | +0.03 | +0.07 |
| Games installs | +0.43 | +0.18 | -0.70 |
| Non-games installs | +0.29 | +0.32 | -0.64 |

These are associations. They do not show that adding ads or purchases causes higher ratings or installs
(popular apps may simply be the ones that monetize).

### 4.4 Answers to the research hypotheses

| Hypothesis | What the evidence shows |
|---|---|
| **H1** genre-specific relationships | Importance tables per genre exist (`genre_importance_matrix_*.csv`) for the 6 rating and 26 install genres that passed. Only those genres can be compared; the rest are "not reliably assessed". |
| **H2** ratings vs installs use different features | **Supported.** Ratings depend mostly on genre and monetization (in-app purchases, ads). Installs depend mostly on app age and update recency. Gaps exceed the split-to-split noise. |
| **H3** games vs non-games differ | **Supported for ratings:** in-app purchases matter far more in games (0.24 vs 0.05), ads matter more in non-games (0.19 vs 0.04). **Smaller for installs:** app age, update recency and price differ somewhat. |
| **H4** useful beyond a simple baseline | **Installs: strongly supported.** **Ratings: supported but modest**, about 6 to 8 points of R² beyond genre. |

## 5. Plain-language conclusion

- Install popularity can be predicted well above chance from app age, update recency, genre and ads.
- Ratings are only modestly predictable. Genre explains part of the rating, and app characteristics add a small but real and stable amount on top.
- The Random Forest earns its place over simple models in the group models, but not for single-genre ratings.

## 6. Limitations and corrections

1. **Selection:** only apps with at least 100 ratings are modeled (24% of the data). Results do not apply to new or little-used apps.
2. **Association, not cause:** importance and direction describe prediction patterns only.
3. **Small genres:** wide uncertainty; exploratory only.
4. **Rating noise:** apps with about 100 ratings have noisy average scores, which limits how well any model can do.
5. **Genre dominates ratings** in the group models. Always mention that app characteristics add to it.
6. **Choices made after looking at data** (disclosed for transparency): the install tier cutoffs were set from the filtered data's distribution; the rating baseline was changed from "best of mean and median" to the plan's mean and then to the stronger genre-mean baseline; and the pass thresholds were revised after the first real run. The final thresholds in Step 6 were fixed before the final run, but they are still **pending group approval**.
7. **Early drafts overstated results** (for example "+9.8% MAE" against the weak overall-mean baseline). The numbers in this document use the stronger baselines and supersede them.

## 7. Changes from the original plan

| Original plan | Now | Why |
|---|---|---|
| Random Forest only | Random Forest plus a linear model | the course guideline requires comparing at least two models |
| Mean baseline for ratings, most-common tier for installs | baseline ladder with genre-mean, chance and genre-majority | the simple baselines were too easy to beat |
| Tuning "where sufficient data" | random search with 5-fold CV on all units | made explicit |
| Improvement threshold undefined | defined (see Step 6) | the rule decides what gets interpreted |
| Importance by permutation, with plots | permutation importance plus direction for ads, purchases and price | partial dependence for app age and update recency is **not done yet** |
| `free` and `price` both predictors | `price` only | they carry the same information |

## 8. Reproducing this

Follow `HOW_TO_RUN.md`. The random seed is fixed at 42, so the same data, code and `config.py` give the same results.
