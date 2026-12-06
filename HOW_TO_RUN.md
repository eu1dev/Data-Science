# How to run the modeling pipeline (branch `role/modeling`)

This guide takes you from "files downloaded" to "results committed on my own branch".
Nothing here touches `main` or `role/data-prepa`.

---

## 0. What you need

- Git and VS Code installed, and the repo cloned (`Data-Science`).
- Python 3.10 or newer (check with `python --version`).
- The dataset file `google_play_apps_2026_sample.csv`.
- The modeling files you downloaded:

```
Data-Science/                      <- repo root
├── config.py                      <- NEW (root)
├── requirements.txt               <- NEW (root)
├── data/
│   └── google_play_apps_2026_sample.csv   <- the dataset (put it here)
├── data-prep/                     <- already on role/data-prepa (do not edit)
│   ├── data_prep.py
│   └── tables.py
├── models/                        <- NEW folder
│   ├── modeling.py
│   ├── analysis.py
│   ├── run_pipeline.py
│   ├── make_synthetic_data.py
│   └── plots.py
└── results/                       <- created by the run
```

---

## 1. Create your branch (VS Code terminal: Ctrl + `)

```bash
git fetch origin
git switch role/data-prepa
git pull
git switch -c role/modeling          # if it already exists: git switch role/modeling
git branch --show-current            # MUST print: role/modeling
```

Why branch from `role/data-prepa`: the modeling code imports `data_prep.py` and `tables.py`, which are
not on `main` yet.

In VS Code you can also see the branch name at the bottom-left of the window.

## 2. Copy the files in

1. Put `config.py` and `requirements.txt` in the **repo root**.
2. Create a folder named `models` in the root and put the five `.py` files in it.
3. Put the dataset at `data/google_play_apps_2026_sample.csv` (create the `data` folder if needed).

> **If `config.py` already exists** (your data-prep teammate may have added one): do not overwrite it
> blindly. Compare the two and merge. The modeling code needs these names: `MIN_RATINGS`,
> `MIN_GENRE_APPS`, `MIN_PAID`, `TIER_BOUNDS`, `TIER_LABELS`, `SEED`, `TEST_SIZE`, `CV_FOLDS`,
> `N_ITER_GROUP`, `N_ITER_GENRE`, `N_BOOT`, `PERM_REPEATS`, `STABILITY_SEEDS`, `MIN_CLASS_N`,
> `MIN_R2_GAIN_GROUP`, `MIN_R2_GAIN_GENRE`, `MIN_F1_GAIN`, `MIN_SPLIT_AGREEMENT`, `TUNE_MAX_ROWS`, `N_TREES`.

## 3. Set up Python (one time)

```bash
python -m venv .venv
# Windows (PowerShell):   .venv\Scripts\Activate.ps1
# Windows (cmd):          .venv\Scripts\activate.bat
# Mac / Linux:            source .venv/bin/activate

pip install -r requirements.txt
```

In VS Code: press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, and pick the one inside `.venv`.

PowerShell says "running scripts is disabled"? Run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.

## 4. Quick test (about 3 to 5 minutes, no real data needed)

```bash
python models/run_pipeline.py --synthetic --fast --out results_test
```

This uses made-up data just to prove the code works. **Never report numbers from this run.**
Delete the `results_test` folder afterwards.

## 5. The real run

Always run from the **repo root** (the folder that contains `config.py`):

```bash
python models/run_pipeline.py --data data/google_play_apps_2026_sample.csv
```

- It prints one line per model, e.g. `Games Puzzle rating ... Useful - interpret`.
- It saves each finished model in `results/cache/`. **If it stops or you close the window, run the same
  command again and it continues where it left off.**
- Total time: about 15 minutes on a single CPU, usually less on a laptop with several cores.
- Start completely over (after changing `config.py` or code): add `--fresh`.

| Option | Meaning |
|---|---|
| `--data PATH` | dataset file (.csv or .xlsx) |
| `--out DIR` | output folder (default `results`) |
| `--fresh` | ignore cached results and recompute |
| `--max-seconds N` | stop after N seconds of new work; rerun to continue |
| `--synthetic`, `--fast` | testing only |

## 6. What you get in `results/`

Open **`run_report.md`** first, then **`performance_chart.png`**.

| File | What it holds |
|---|---|
| `run_report.md` | plain-language summary, how models were judged, weaknesses |
| `model_summary.csv` | one row per group/genre and outcome: gain over baseline, interval, status |
| `model_results.csv` | every model and baseline with all metrics and chosen settings |
| `repeated_split_gains.csv` | the gain on 5 different random splits |
| `importance_heldout.csv`, `importance_stability.csv` | which features matter (only for models that passed) |
| `direction_of_effects.csv` | which way ads / in-app purchases / price move the prediction |
| `group_comparisons.csv` | games vs non-games and ratings vs installs, with a noise check |
| `genre_importance_matrix_*.csv` | genre-by-feature importance tables |
| `data_funnel.csv`, `eligibility.csv` | how many apps survived each filter, which genres qualified |
| `performance_chart.png` | the main chart for the presentation |

## 7. Commit and push (own branch only)

Create or update `.gitignore` in the repo root and add:

```
results/cache/
results_test/
.venv/
__pycache__/
```

Then:

```bash
git status                           # check that only YOUR files are listed
git add config.py requirements.txt models/ results/ .gitignore
git commit -m "Add modeling pipeline, config and results"
git push -u origin role/modeling
```

Or in VS Code: **Source Control** panel (Ctrl+Shift+G) -> hover "Changes" -> click **+** to stage ->
type the message -> **Commit** -> **Sync Changes / Publish Branch**.

Do **not** open a pull request into `main` yet. It should go in after `role/data-prepa` is merged.

Check before pushing:
- `git branch --show-current` prints `role/modeling`.
- You are not committing the dataset if the group keeps it out of Git (large file).
- You are not committing `results/cache/`.

## 8. Before the final results go in the report

The following values in `config.py` are **proposals marked PENDING** and need group approval:

1. Install tier cutoffs (`TIER_BOUNDS`, `TIER_LABELS`): chosen so every tier has enough apps.
2. `MIN_PAID = 30` (minimum paid and free apps before `price` is used in a genre).
3. Pass rules: `MIN_R2_GAIN_GROUP = 0.03`, `MIN_R2_GAIN_GENRE = 0.05`, `MIN_F1_GAIN = 0.05`,
   `MIN_SPLIT_AGREEMENT = 0.8`.

If any value changes, re-run with `--fresh` and use the new results everywhere (visuals, documentation,
presentation) so all numbers match.

Also tell the data-prep teammate: the tier cutoffs changed, so their install-tier table must be regenerated.

## 9. Troubleshooting

| Message | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'config'` | run from the repo root: `python models/run_pipeline.py` (not from inside `models/`) |
| `ModuleNotFoundError: sklearn / pandas ...` | activate `.venv`, then `pip install -r requirements.txt` |
| `FileNotFoundError ... data/google_play_apps_2026_sample.csv` | put the file there or pass `--data path/to/file.csv` |
| `AssertionError: Data checks failed: ...` | the data-prep check found a problem; read the listed items and tell the data-prep teammate |
| `ValueError: Dataset is missing required columns` | the file lacks a column that `data_prep.py` needs |
| Run is very slow | normal for the first run; keep the window open or rerun to resume. Close other programs |
| Numbers differ slightly from the report | different library versions or a changed `config.py`; the random seed is fixed (`SEED = 42`) so the same setup reproduces the same numbers |

One honest note: I tested the pipeline with `data_prep.py` as shown in your messages, but with a shortened
copy of its `check_prepared` function. If the full version stops the run with a message, send it to me.
