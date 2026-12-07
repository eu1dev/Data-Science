"""runner: builds the result tables, status table and figures.

Run from the repo root, after models/run_pipeline.py has finished:

    python interpretation/build_interpretation.py
    python interpretation/build_interpretation.py --results results --out results_interpretation

Files in this folder: interpret.py (rules), tables.py (tables), plots.py (figures).
Outputs: rating_table, install_table, status_table (.csv/.md), importance_rating.png,
importance_install.png, group_comparison.png.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # use THIS folder's tables.py / plots.py

import interpret as itp
import plots
import tables

LEGEND = (
    "Each cell: direction label with the average change in the model's estimate "
    "({unit}) when the characteristic is switched yes vs no (paid vs free for price), "
    "then [#rank] by importance share. Content rating, app age and update recency show "
    "importance only, because the pipeline does not test their direction. "
    "Limited = the Random Forest did not pass the baseline rules, so nothing is interpreted. "
    "Insufficient data = the genre had too few apps. Predictive patterns only, not causes."
)



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="folder written by models/run_pipeline.py")
    ap.add_argument("--out", default="results_interpretation", help="output folder")
    a = ap.parse_args()

    data = itp.load(a.results)
    units, status, stab, shares, changes = itp.prepare(data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for task, title in itp.TASKS.items():
        t = tables.wide_table(units, status, shares, changes, data["elig"], task)
        t.to_csv(out / f"{task}_table.csv", index=False)
        unit = "stars" if task == "rating" else "install-tier steps"
        tables.write_md(t, out / f"{task}_table.md", f"{title}: direction and importance rank",
                        LEGEND.format(unit=unit))
        n_limited = int((t.iloc[:, 2:] == "Limited").all(axis=1).sum())
        print(f"{task}_table: {len(t)} rows ({n_limited} units Limited)")

    s = tables.status_table(units, status, shares, changes)
    s.to_csv(out / "status_table.csv", index=False)
    tables.write_md(s, out / "status_table.md", "Status per genre and characteristic",
                    f"Positive / Negative = clear direction AND importance share >= {itp.MIN_IMPORTANCE_SHARE:.0f}%. "
                    "Important (direction not tested) = share above the cut-off but no direction available. "
                    "Inconclusive = model did not pass, no clear direction, or small share.")
    print("status_table overall:\n" + s["overall_status"].value_counts().to_string())

    for task in itp.TASKS:
        print(f"importance_{task}.png:", "ok" if plots.importance_heatmap(stab, task, out) else "skipped (no data)")
    print("group_comparison.png:", "ok" if plots.group_comparison_figure(data["comps"], out) else "skipped (no data)")
    print(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()
