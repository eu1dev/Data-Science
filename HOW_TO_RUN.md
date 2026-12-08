# How to run the modeling pipeline (branch `model`)

This guide takes you from "files in the repo" to "results committed". Commands are for the VS Code
terminal (PowerShell on Windows), run from the **repo root** (the folder that contains `data-prep/`).

---

## 0. Folder layout

```
Data-Science/                      <- repo root: run everything from here
├── requirements.txt
├── HOW_TO_RUN.md
├── MODELING_PROCESS_AND_RESULTS.md
├── data/
│   └── google_play_apps_2026_sample.csv   <- the dataset (not committed)
├── data-prep/                     <- owned by the Data role
│   ├── config.py                  <- the ONE shared config (see section 2)
│   ├── data_prep.py
│   └── tables.py
├── models/                        <- owned by the Modeling role
│   ├── modeling.py
│   ├── analysis.py
│   ├── run_pipeline.py
│   ├── make_synthetic_data.py
│   └── plots.py
└── results/                       <- created by the run
```

There must be exactly **one** `config.py`, the one in `data-prep/`. A second copy in the repo root
makes the pipeline pick the wrong settings.

## 1. Branch

```powershell
git branch --show-current          # should print: model
```

The `model` branch was created from `role/data-prepa`, so it already contains the data-prep code.

## 2. The shared config (`data-prep/config.py`)

It holds two kinds of settings.

**Data-prep settings (team-owned, do not change alone):** `MIN_RATINGS = 100`, `MIN_GENRE_APPS = 200`,
`MIN_PAID = 20`, and the six install tiers `TIER_BOUNDS` / `TIER_LABELS`
(<=10K, 50K, 100K, 500K, 1M, 5M+).

**Modeling settings (added by the Modeling role at the end of the file):**

| Setting | Value | Meaning |
|---|---|---|
| `SEED` | 42 | makes every run reproducible |
| `TEST_SIZE`, `CV_FOLDS` | 0.20, 5 | 80:20 split, 5-fold cross-validation |
| `N_ITER_GROUP`, `N_ITER_GENRE` | 8, 5 | random-search candidates per model |
| `N_BOOT`, `PERM_REPEATS`, `STABILITY_SEEDS` | 300, 10, 5 | confidence intervals, importance repeats, repeated splits |
| `MIN_CLASS_N` | 10 | an install tier needs at least this many apps in a unit |
| `TUNE_MAX_ROWS`, `N_TREES` | 8,000, 200 | tuning subsample size, forest size |
| `MIN_R2_GAIN_GROUP`, `MIN_R2_GAIN_GENRE` | 0.03, 0.05 | required rating gain (approved 2026-12-07) |
| `MIN_F1_GAIN`, `MIN_SPLIT_AGREEMENT` | 0.05, 0.8 | required install gain, share of repeated splits that must be positive (approved 2026-12-07) |

If any value changes, rerun with `--fresh` (section 5) and update every document that quotes numbers.

## 3. Set up Python (one time)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

In VS Code: `Ctrl+Shift+P` -> **Python: Select Interpreter** -> the one inside `.venv`.
If PowerShell blocks the activation script: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`.

## 4. Quick test (3 to 5 minutes, fake data)

```powershell
python models/run_pipeline.py --synthetic --fast --out results_test
```

This proves the code works. **Never report numbers from this run.** Delete `results_test` afterwards.

## 5. The real run

```powershell
python models/run_pipeline.py --data data/google_play_apps_2026_sample.csv
```

- Prints one line per model, for example `Games Puzzle rating ... Useful - interpret`.
- Saves each finished model in `results/cache/`. **If it stops or you close the window, run the same
  command again and it continues where it left off.**
- Takes roughly 10 to 20 minutes depending on the computer.
- To start over (after changing `config.py` or any code), add `--fresh`.

| Option | Meaning |
|---|---|
| `--data PATH` | dataset file (.csv or .xlsx) |
| `--out DIR` | output folder (default `results`) |
| `--fresh` | ignore cached results and recompute |
| `--max-seconds N` | stop after N seconds of new work; rerun to continue |
| `--synthetic`, `--fast` | testing only |

## 6. What you get in `results/`

Open **`run_report.md`** first (a short auto-written summary of the run), then **`performance_chart.png`**.

| File | What it holds |
|---|---|
| `run_report.md` | plain-language summary, how models were judged, weaknesses |
| `model_summary.csv` | one row per group/genre and outcome: gain over baseline, interval, status |
| `model_results.csv` | every model and baseline with all metrics and chosen settings |
| `repeated_split_gains.csv` | the gain on 5 different random splits |
| `importance_heldout.csv`, `importance_stability.csv` | which features matter (only for models marked Useful) |
| `direction_of_effects.csv` | which way ads / in-app purchases / price move the prediction |
| `group_comparisons.csv` | games vs non-games and ratings vs installs, with a noise check |
| `genre_importance_matrix_*.csv` | genre-by-feature importance tables |
| `data_funnel.csv`, `eligibility.csv` | how many apps survived each filter, which genres qualified |
| `performance_chart.png` | the main chart for the presentation |
| `confusion_matrix.csv`, `confusion_matrix.png` | actual vs predicted install tier, group models |
| `sensitivity_min_samples_leaf.csv` | cross-validated score as one forest setting changes, group models |
| `split_scores.csv` | mean and SD of each baseline's and model's scores over the repeated splits, group models |
| `rating_error_by_score.csv` | rating error by the app's actual score, group models |

If you ran the pipeline before these report outputs were added, run it once with `--fresh`.

The full explanation of the steps and results is in `MODELING_PROCESS_AND_RESULTS.md`.
Your numbers should match its tables exactly (same seed, same data, same config).

## 7. Commit and push (own branch only)

`.gitignore` should contain:

```
results/cache/
results_test/
.venv/
__pycache__/
```

```powershell
git branch --show-current            # model
git status                           # only your files should be listed
git add data-prep/config.py models/ results/ requirements.txt .gitignore HOW_TO_RUN.md MODELING_PROCESS_AND_RESULTS.md
git commit -m "Describe your change here"
git push
```

The dataset in `data/` is not added unless the group decides to keep it in Git.

## 8. Merging into `main`

1. Make sure `git ls-files | Select-String "config.py"` shows only `data-prep/config.py`.
2. Merge with **pull requests** and a **merge commit** (not squash), in this order:
   `role/data-prepa` (PR #1), then `model`, then `Interpretation-and-Visualizations`.
3. After merging, run the quick test (section 4) on `main` to confirm the combined code works.

## 9. Troubleshooting

| Message | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'config'` | run from the repo root: `python models/run_pipeline.py` (not from inside `models/`), and check `data-prep/config.py` exists |
| `AttributeError: module 'config' has no attribute 'SEED'` | the modeling block is missing from `data-prep/config.py`, or a second `config.py` exists in the root |
| `ModuleNotFoundError: sklearn / pandas ...` | activate `.venv`, then `pip install -r requirements.txt` |
| `FileNotFoundError ... data/google_play_apps_2026_sample.csv` | put the file there or pass `--data path/to/file.csv` |
| `AssertionError: Data checks failed: ...` | the data-prep check found a problem; read the listed items and tell the Data role |
| `ValueError: Dataset is missing required columns` | the file lacks a column that `data_prep.py` needs |
| Run is very slow | normal for the first run; keep the window open, or rerun the same command to resume |
| Numbers differ from the document | check `SEED`, `data-prep/config.py` and the dataset; rerun with `--fresh` |