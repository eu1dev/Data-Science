"""Tables for the Results role: rating / install tables and the status table."""
from pathlib import Path

import pandas as pd

from interpret import (DIRECTED, FEATURES, LABELS, _outcome_status,
                       _overall, direction_label)

def write_md(df, path, title, note=""):
    try:
        body = df.to_markdown(index=False)
    except ImportError:          # tabulate not installed
        body = df.to_string(index=False)
    Path(path).write_text(f"# {title}\n\n{note}\n\n{body}\n", encoding="utf-8")


def wide_table(units, status, shares, changes, elig, task):
    rows = []
    for u in units.itertuples():
        rec = {"category": u.category, "genre": u.genre}
        useful = status.get((u.category, u.genre, task), "").startswith("Useful")
        for feat in FEATURES:
            col = LABELS[feat]
            if not useful:
                rec[col] = "Limited"
                continue
            k = (u.category, u.genre, task, feat)
            if k not in shares:
                rec[col] = "Untestable (price not modelled)" if feat == "price" else "n/a"
                continue
            rank = shares[k][1]
            if feat in DIRECTED and k in changes:
                ch = changes[k]
                rec[col] = f"{direction_label(ch, task)} ({ch:+.2f}) [#{rank}]"
            else:
                rec[col] = f"direction not tested [#{rank}]"
        rows.append(rec)
    if len(elig):
        for e in elig[elig["status"] == "Insufficient data"].sort_values(["category", "genre"]).itertuples():
            rec = {"category": e.category, "genre": e.genre}
            rec.update({LABELS[f]: "Insufficient data" for f in FEATURES})
            rows.append(rec)
    return pd.DataFrame(rows)


def status_table(units, status, shares, changes):
    rows = []
    for u in units.itertuples():
        for feat in FEATURES:
            out = {"category": u.category, "genre": u.genre, "characteristic": LABELS[feat]}
            for task, name in [("rating", "rating_status"), ("install", "install_status")]:
                k = (u.category, u.genre, task, feat)
                useful = status.get((u.category, u.genre, task), "").startswith("Useful")
                share = shares[k][0] if k in shares else None
                out[name] = _outcome_status(feat, useful, changes.get(k), share, task)
                out[f"{task}_importance_share_%"] = None if share is None else round(share, 1)
            out["overall_status"] = _overall(out["rating_status"], out["install_status"])
            rows.append(out)
    return pd.DataFrame(rows)
