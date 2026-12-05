"""Compare a from-scratch rerun with the committed (reported) results.

Reads each key table twice: the committed version from git (default ref HEAD, i.e. the numbers in the
report) and the freshly written file in the working tree. Prints them side by side with a pattern check:
  p-values  -> same side of 0.05?          t-stats, coefficients, Sharpe, bps -> same sign?
  AUC, accuracy, log loss -> |diff| <= 0.01 (all models sit near 0.5 / 0.693, so this is the pattern)
Small numeric differences are expected: yfinance prices are re-downloaded, the S&P 500 membership file
is pinned, and cuDNN LSTM training is not bit-deterministic.

Usage: python compare_to_committed.py [--ref HEAD] [--all]   (--all prints every row, not only flagged ones)
"""
import argparse
import io
import subprocess

import pandas as pd

MAIN = ["M0", "M1", "M2", "M3", "PLACEBO", "LGBM", "LSTM", "M4"]
TESTS = ["H1: + sentiment", "H2 (OOS): + interactions", "placebo vs M1", "real vs shuffled sentiment",
         "+ regime", "LGBM vs M3", "LSTM vs M3", "M4 vs M3: + 8-K"]

# (file, key columns, value columns, row filter)
TABLES = []
for g in ["full", "li7"]:
    TABLES += [
        (f"results/metrics_{g}.csv", ["fold", "model"], ["accuracy", "auc", "logloss"], "fold == 'pooled' and model in @MAIN"),
        (f"results/paired_tests_{g}.csv", ["test"], ["nw_t", "p_value"], "test in @TESTS"),
        (f"results/portfolio_{g}.csv", ["model", "returns"], ["mean_daily_bps", "nw_t", "p_value", "ann_sharpe"], "model in @MAIN"),
    ]
TABLES += [
    ("results/h2_interactions.csv", ["fold", "term"], ["coef", "p"], None),
    ("results/h3_regime_coef_M1_vs_M2.csv", ["fold"], ["coef_M1", "coef_M2", "p_M1", "p_M2"], None),
]
for g in ["full", "li7"]:
    TABLES += [
        (f"results/final_2023/metrics_{g}.csv", ["fold", "model"], ["accuracy", "auc", "logloss"], "model in @MAIN"),
        (f"results/final_2023/paired_tests_{g}.csv", ["test"], ["nw_t", "p_value"], "test in @TESTS"),
        (f"results/final_2023/portfolio_{g}.csv", ["model", "returns"], ["mean_daily_bps", "nw_t", "p_value", "ann_sharpe"], "model in @MAIN"),
    ]
TABLES += [
    ("results/final_2023/h2_interactions.csv", ["fold", "term"], ["coef", "p"], "fold == 2023"),
    ("results/final_2023/h3_regime_coef_M1_vs_M2.csv", ["fold"], ["coef_M1", "coef_M2", "p_M1", "p_M2"], "fold == 2023"),
    ("results/baselines/baselines_table.csv", ["period", "group", "family", "model"], ["accuracy", "auc", "sharpe"], None),
]

LEVEL = {"accuracy", "auc", "logloss"}


def committed(ref, path):
    out = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, text=True)
    return pd.read_csv(io.StringIO(out.stdout)) if out.returncode == 0 else None


def pattern(col, a, b):
    if pd.isna(a) and pd.isna(b):
        return "same"
    if pd.isna(a) or pd.isna(b):
        return "DIFFERENT"
    if col.startswith("p"):                      # p, p_value, p_M1, p_M2
        return "same" if (a < 0.05) == (b < 0.05) else "DIFFERENT"
    if col in LEVEL:
        return "same" if abs(a - b) <= 0.01 else "DIFFERENT"
    if col == "nw_t" and abs(a) < 1.96 and abs(b) < 1.96:
        return "same"                            # insignificant both times: the sign carries no pattern
    return "same" if (a > 0) == (b > 0) or a == b else "DIFFERENT"   # sign


def compare(ref, path, keys, cols, query):
    old, new = committed(ref, path), None
    try:
        new = pd.read_csv(path)
    except FileNotFoundError:
        pass
    if old is None or new is None:
        return None, f"{path}: {'not in git' if old is None else 'not produced by the rerun'}"
    if query:
        old, new = old.query(query), new.query(query)
    m = old[keys + cols].merge(new[keys + cols], on=keys, how="outer", suffixes=("_committed", "_fresh"))
    rows = []
    for _, r in m.iterrows():
        for c in cols:
            a, b = r[f"{c}_committed"], r[f"{c}_fresh"]
            rows.append({**{k: r[k] for k in keys}, "stat": c, "committed": a, "fresh": b,
                         "diff": b - a, "pattern": pattern(c, a, b)})
    return pd.DataFrame(rows), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    total = flagged = 0
    auc_diff = 0.0
    for path, keys, cols, query in TABLES:
        df, err = compare(a.ref, path, keys, cols, query)
        if err:
            print(f"\n## {err}")
            continue
        bad = df[df["pattern"] != "same"]
        total, flagged = total + len(df), flagged + len(bad)
        auc_diff = max(auc_diff, df.loc[df["stat"] == "auc", "diff"].abs().max(skipna=True) if (df["stat"] == "auc").any() else 0)
        print(f"\n## {path}: {len(df) - len(bad)}/{len(df)} values show the same pattern")
        show = df if a.all else bad
        if len(show):
            print(show.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\nOVERALL: {total - flagged}/{total} values show the same pattern as the committed results "
          f"({flagged} flagged). Max |AUC diff| = {auc_diff:.4f}. Use --all to print every row.")


if __name__ == "__main__":
    main()
