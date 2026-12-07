"""Compare a from-scratch rerun with the committed (reported) results, table by table, in the order of the
final presentation's slides.

Reads each table twice: the committed version from git (default ref HEAD, the numbers in the report and the
slides) and the freshly written file in the working tree. Prints them side by side with a pattern check:
  p-values                         -> same side of 0.05?
  t-stats                          -> same sign, unless insignificant (|t| < 1.96) both times
  coefficients, Sharpe, bps, R²    -> same sign?
  AUC, accuracy, log loss, ...     -> within a tolerance (TOL below); everything sits near 0.5 / 0.693
Small numeric differences are expected: yfinance prices are re-downloaded, and GPU training (LSTM, Dong's
networks) is not bit-deterministic.

Usage: python compare_to_committed.py [--ref HEAD] [--all]   (--all prints every row, not only flagged ones)
"""
import argparse
import io
import subprocess

import pandas as pd

MAIN = ["M0", "M1", "M2", "M3", "PLACEBO", "LGBM", "LSTM", "M4"]
TESTS = ["H1: + sentiment", "H2 (OOS): + interactions", "placebo vs M1", "real vs shuffled sentiment",
         "+ regime", "LGBM vs M3", "LSTM vs M3", "M4 vs M3: + 8-K"]
PAIR = ["nw_t", "p_value"]
PORT = ["mean_daily_bps", "nw_t", "p_value", "ann_sharpe"]
TOL = {"accuracy": 0.01, "auc": 0.01, "logloss": 0.01, "precision": 0.01, "recall": 0.03, "f1": 0.03,
       "share_relevant": 0.02, "max_drawdown": 0.10}

# (slide, file, key columns, value columns, row filter); "{g}" = full and li7, "{y}" = 2018-22 and 2023 folders
SPEC = [
    ("Accuracy, AUC, log loss", "{y}metrics_{g}.csv", ["fold", "model"], ["accuracy", "auc", "logloss"],
     "model in @MAIN and fold in ['pooled', '2023']"),
    ("Precision, recall, F1", "classification_{g}.csv", ["period", "model"], ["precision", "recall", "f1"], None),
    ("Significance (H1-H3)", "{y}paired_tests_{g}.csv", ["test"], PAIR, "test in @TESTS"),
    ("Significance: H1 news days", "{y}robust_newsonly_paired_{g}.csv", ["test"], PAIR, None),
    ("Significance: H2 training fits", "{y}h2_interactions.csv", ["fold", "term"], ["coef", "p"], None),
    ("Significance: H3", "{y}h3_regime_coef_M1_vs_M2.csv", ["fold"], ["coef_M1", "coef_M2", "p_M1", "p_M2"], None),
    ("Audit: relevant headlines", "{y}rel_newsonly_paired_{g}.csv", ["test"], PAIR, None),
    ("Audit: rejected headlines", "{y}irr_newsonly_paired_{g}.csv", ["test"], PAIR, None),
    ("Audit: share of headlines kept", "relevance_survival.csv", ["year"], ["share_relevant"], None),
    ("Trading: daily rebalancing", "{y}portfolio_{g}.csv", ["model", "returns"], PORT, "model in @MAIN"),
    ("Trading: 5-day long-short", "{y}robust_portfolio_hold5_{g}.csv", ["model", "returns"], PORT, None),
    ("Trading: Sharpe, drawdown, SPY", "baselines/profit_{g}.csv", ["period", "group", "strategy", "model", "returns"],
     ["sharpe", "max_drawdown", "mean_daily_bps", "nw_t"], None),
    ("Li (2025) baseline", "baselines/li_metrics.csv", ["period", "group", "model"], ["accuracy", "auc", "logloss"], None),
    ("Li (2025) baseline", "baselines/li_paired.csv", ["period", "group", "test"], PAIR, None),
    ("Li (2025) baseline", "baselines/li_profit.csv", ["period", "group", "strategy", "model", "returns"], ["sharpe", "mean_daily_bps"], None),
    ("Dong (2024) baseline", "baselines/dong_metrics.csv", ["period", "group", "model"], ["accuracy", "auc", "logloss"], None),
    ("Dong (2024) baseline", "baselines/dong_paired.csv", ["period", "group", "test"], PAIR, None),
    ("Price-level baselines", "baselines/regression_metrics.csv", ["period", "group", "model"], ["r2_ret", "dm_ret_p", "dm_close_p"], None),
    ("All baselines (summary table)", "baselines/baselines_table.csv", ["period", "group", "family", "model"], ["accuracy", "auc", "sharpe"], None),
]


def expand():
    for slide, f, keys, cols, q in SPEC:
        for y in (["", "final_2023/"] if "{y}" in f else [""]):
            for g in (["full", "li7"] if "{g}" in f else [""]):
                yield slide, "results/" + f.format(y=y, g=g), keys, cols, q


def committed(ref, path):
    out = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, text=True)
    return pd.read_csv(io.StringIO(out.stdout)) if out.returncode == 0 else None


def fresh(path):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return None


def is_p(col):
    return col in ("p", "p_value") or col.startswith("p_") or col.endswith("_p")


def pattern(col, a, b):
    if pd.isna(a) and pd.isna(b):
        return "same"
    if pd.isna(a) or pd.isna(b):
        return "DIFFERENT"
    if is_p(col):
        return "same" if (a < 0.05) == (b < 0.05) else "DIFFERENT"
    if col in TOL:
        return "same" if abs(a - b) <= TOL[col] else "DIFFERENT"
    if col in ("nw_t", "z") and abs(a) < 1.96 and abs(b) < 1.96:
        return "same"
    return "same" if (a > 0) == (b > 0) or a == b else "DIFFERENT"


def compare(old, new, keys, cols, query):
    if query:
        old, new = old.query(query), new.query(query)
    m = old[keys + cols].merge(new[keys + cols], on=keys, how="outer", suffixes=("_committed", "_fresh"))
    rows = []
    for _, r in m.iterrows():
        for c in cols:
            a, b = r[f"{c}_committed"], r[f"{c}_fresh"]
            rows.append({**{k: r[k] for k in keys}, "stat": c, "committed": a, "fresh": b,
                         "diff": b - a, "pattern": pattern(c, a, b)})
    return pd.DataFrame(rows)


def persistence_check(df):
    """Price-level slide: how many of Dong's 10 networks beat 'tomorrow = today' (lower MSE)."""
    rows = []
    for (s, p), g in df.groupby(["sample", "period"], sort=False):
        pers = g.loc[g["model"] == "PERSIST", "mse_scaled"].iloc[0]
        nets = g.loc[g["model"] != "PERSIST"]
        rows.append({"sample": s, "period": p, "stat": "networks beating persistence",
                     "value": int((nets["mse_scaled"] < pers).sum())})
    return pd.DataFrame(rows)


def kappa(labels, key):
    from sklearn.metrics import cohen_kappa_score
    a = labels.merge(key, on="id").dropna(subset=["finbert_label"])
    lab = a["llm_label"].str.strip().str.lower()
    return pd.DataFrame([{"stat": "agreement", "value": (lab == a["finbert_label"]).mean()},
                         {"stat": "kappa", "value": cohen_kappa_score(lab, a["finbert_label"])}])


def special(ref):
    """Checks that are not a plain table: (slide, path, committed df, fresh df, keys, tolerance per stat)."""
    out = []
    p = "results/baselines/dong_replication.csv"
    old, new = committed(ref, p), fresh(p)
    if old is not None and new is not None:
        out.append(("Price-level baselines", p, persistence_check(old), persistence_check(new),
                    ["sample", "period", "stat"], {"networks beating persistence": 0}))
    labels, key_old, key_new = (committed(ref, "results/hand_check_llm_A.csv"),
                                committed(ref, "results/hand_check_key.csv"), fresh("results/hand_check_key_fresh.csv"))
    if labels is not None and key_old is not None and key_new is not None:
        out.append(("Audit: FinBERT vs annotator A", "results/hand_check_key_fresh.csv",
                    kappa(labels, key_old), kappa(labels, key_new), ["stat"], {"agreement": 0.03, "kappa": 0.05}))
    else:
        out.append(("Audit: FinBERT vs annotator A", "results/hand_check_key_fresh.csv", None, None, None, None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    total = flagged = 0
    auc_diff = 0.0
    fmt = lambda x: f"{x:.4g}"
    last = None

    def report(slide, path, df):
        nonlocal total, flagged, last
        if slide != last:
            print(f"\n=== {slide} ===")
            last = slide
        bad = df[df["pattern"] != "same"]
        total, flagged = total + len(df), flagged + len(bad)
        print(f"{path}: {len(df) - len(bad)}/{len(df)} same pattern")
        show = df if a.all else bad
        if len(show):
            print(show.to_string(index=False, float_format=fmt))

    for slide, path, keys, cols, q in expand():
        old, new = committed(a.ref, path), fresh(path)
        if old is None or new is None:
            print(f"\n{path}: {'not in git at ' + a.ref if old is None else 'MISSING from the rerun'}")
            continue
        df = compare(old, new, keys, cols, q)
        if (df["stat"] == "auc").any():
            auc_diff = max(auc_diff, df.loc[df["stat"] == "auc", "diff"].abs().max(skipna=True))
        report(slide, path, df)

    for slide, path, old, new, keys, tol in special(a.ref):
        if old is None:
            print(f"\n{path}: MISSING from the rerun (run python src/hand_check_rescore.py)")
            continue
        m = old.merge(new, on=keys, how="outer", suffixes=("_committed", "_fresh"))
        df = pd.DataFrame({**{k: m[k] for k in keys}, "committed": m["value_committed"], "fresh": m["value_fresh"]})
        df["diff"] = df["fresh"] - df["committed"]
        df["pattern"] = ["same" if abs(d) <= tol[s] else "DIFFERENT" for d, s in zip(df["diff"], df["stat"])]
        report(slide, path, df)

    print(f"\nOVERALL: {total - flagged}/{total} values show the same pattern as the committed results "
          f"({flagged} flagged). Max |AUC diff| = {auc_diff:.4f}. Use --all to print every row.")
    print("Not recomputed by any script: the manual reading of the 94 FinBERT/annotator disagreements "
          "(34 about another company).")


if __name__ == "__main__":
    main()
