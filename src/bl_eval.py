"""Post-holdout baselines: evaluation of new classifiers next to the existing models (same functions).

Metrics (accuracy, AUC, log loss: evaluate.metrics) per period and group, paired daily log-loss tests with
Newey-West t (evaluate's formula), and profit (bl_profit.strategy_table). Paired tests use the stock-days both
models predict.
"""
import pandas as pd

import bl_common as bc
import bl_profit
from evaluate import logloss_rows, metrics, nw_mean


def merged(new):
    """Our reported predictions + new columns, aligned on (date, ticker)."""
    p = bc.our_preds()
    cols = ["date", "ticker"] + [c for c in new.columns if c.startswith("p_")]
    return p.merge(new[cols], on=["date", "ticker"], how="left")


def period_metrics(p, models):
    rows = []
    for period, d in p.groupby("period"):
        for g in bc.GROUPS:
            m = metrics(bc.group(d, g), models)
            m = m.loc[m["fold"] == "pooled"].drop(columns="fold")
            rows.append(m.assign(period=period, group=g))
    return pd.concat(rows, ignore_index=True)[["period", "group", "model", "n", "accuracy", "auc", "logloss"]]


def paired(p, pairs):
    """pairs: (base, model, label); gain > 0 means `model` has lower log loss than `base`."""
    rows = []
    for period, d in p.groupby("period"):
        for g in bc.GROUPS:
            sub = bc.group(d, g)
            for a, b, label in pairs:
                q = sub.dropna(subset=["p_" + a, "p_" + b])
                diff = logloss_rows(q["y"], q["p_" + a]) - logloss_rows(q["y"], q["p_" + b])
                daily = diff.groupby(q["date"]).mean()
                m, t, pv = nw_mean(daily)
                rows.append({"period": period, "group": g, "test": label, "base": a, "model": b, "days": len(daily),
                             "stock_days": len(q), "mean_daily_logloss_gain": m, "nw_t": t, "p_value": pv})
    return pd.DataFrame(rows)


def profit(p, models, groups=bc.GROUPS):
    tab, _ = bl_profit.strategy_table(p, models, groups=groups)
    return tab
