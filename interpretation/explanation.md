# Interpretation and Visualization

Builds the result tables, the status table and the figures from the model run. It only **reads** the
CSVs in `results/` and **writes** to `results_interpretation/`. It trains nothing and changes none of
the other roles' files.

Predictive patterns only. No causal claims.

## Files

| File | What it does |
|---|---|
| `build_interpretation.py` | Runner. Calls the three files below and saves everything |
| `interpret.py` | Loads the CSVs and applies the rules (importance rank, Higher/Lower label, status) |
| `tables.py` | Builds `rating_table`, `install_table` and `status_table` |
| `plots.py` | Draws the importance heatmaps and the group comparison chart |

## Before you start

1. `models/run_pipeline.py` has finished, so `results/` contains at least `model_results.csv`,
   `importance_stability.csv`, `direction_of_effects.csv`, `eligibility.csv` and `group_comparisons.csv`.
2. Python packages (one time, from the repo root):

```powershell
pip install -r requirements.txt
```

If `pandas`, `matplotlib` or `tabulate` are still missing:

```powershell
pip install pandas matplotlib tabulate
```

## Run it

From the **repo root** (the folder that contains `config.py`, `models/`, `results/` and `interpretation/`).
Check with `dir`. If you only see one more `Data-Science-model` folder, `cd` into it first.

```powershell
python interpretation/build_interpretation.py
```

Options:

| Flag | Default | Use |
|---|---|---|
| `--results` | `results` | folder written by `models/run_pipeline.py` |
| `--out` | `results_interpretation` | where the tables and figures are saved |

Example, using a test run so the official `results/` is untouched:

```powershell
python models/run_pipeline.py --synthetic --fast --out results_test
python interpretation/build_interpretation.py --results results_test --out results_interpretation_test
```

Numbers from `--synthetic` or `--fast` runs only test the code. Never report them.

## What you should see

With the `results/` folder currently in the repo, the terminal prints something like:

```
rating_table: 51 rows (28 units Limited)
install_table: 51 rows (8 units Limited)
status_table overall:
Inconclusive                            125
Important (direction not tested)         60
Positive Association (installs only)     23
...
importance_rating.png: ok
importance_install.png: ok
group_comparison.png: ok

Saved to ...\results_interpretation
```

The counts change if Role 2 reruns the pipeline.

## Outputs (`results_interpretation/`)

| File | Contents |
|---|---|
| `rating_table.csv` / `.md` | genre x characteristic for ratings: direction, average change in stars, importance rank |
| `install_table.csv` / `.md` | same for install tiers (change in install-tier steps) |
| `status_table.csv` / `.md` | Positive / Negative / Important / Inconclusive per outcome, plus overall |
| `importance_rating.png`, `importance_install.png` | importance share (%) heatmaps for models that passed |
| `group_comparison.png` | Games vs Nongames, and ratings vs installs |

How to read a table cell, for example `Higher (+0.18) [#2]`:
switching the characteristic from no to yes (paid vs free for price) raises the model's estimate by
0.18 on average, and it is the 2nd most important characteristic in that model.

| Cell | Meaning |
|---|---|
| `Higher` / `Lower` / `No clear link` | direction of the average change |
| `direction not tested [#n]` | importance only (content rating, app age, update recency) |
| `Limited` | the Random Forest did not pass Role 2's baseline rules, so nothing is interpreted |
| `Untestable (price not modelled)` | the genre had too few paid or free apps for `price` |
| `Insufficient data` | the genre had too few apps to be modelled |

## Quick check that it works

Open `results_interpretation/install_table.csv`. For the row `Nongames / All genres`, the **Ads** cell
should read `Higher (+0.47) [#4]` (when run on the current `results/`). In `results/direction_of_effects.csv`
the matching row (`Nongames`, `All genres`, `install`, `contains_ads`) has `mean_change` 0.471.

Also open the three PNGs: labels should be readable and the heatmap cells should show numbers.

## Assumptions (set at the top of `interpret.py`)

These are not in the proposal. The group should approve them and state them in the report.

| Setting | Value | Meaning |
|---|---|---|
| `MIN_IMPORTANCE_SHARE` | 10 % | importance share needed to call a characteristic meaningful |
| `MIN_EFFECT` | 0.03 stars / 0.10 tier steps | smallest average change that gets a Higher or Lower label |

To change one, edit the number and run the script again. No model rerun is needed.

## Limitations

- Direction is tested only for ads, in-app purchases and price. Content rating, app age and update
  recency show importance only, because `direction_of_effects.csv` does not cover them.
- The direction has no confidence interval, only the minimum-change rule above.
- Many genre-level models have small test sets. Treat genre rows as exploratory.

## Troubleshooting

| Message | Fix |
|---|---|
| `No model_results.csv in results` | run `models/run_pipeline.py` first, or point `--results` to the right folder |
| `No module named 'pandas'` (or `matplotlib`) | run the `pip install` line above |
| `No module named 'interpret'` | run from the repo root, and keep all four files together in `interpretation/` |
| `can't open file ... interpretation/build_interpretation.py` | you are in the wrong folder; `cd` into the one that contains `interpretation/` |
