"""Post-holdout baseline item 5: next-day return / close regressions.

R_M0..R_M3 = OLS of ret_next on the M0..M3 inputs (same folds, features, models.prep); R_LSTM = the LSTM
protocol with MSE loss on ret_next (bl_seq). Predicted close = close_t * (1 + predicted return).
Baseline PERSIST: predicted close = close_t, which is the same forecast as a zero predicted return.
Metrics per period (2018-22, 2023) and group (Full, Li-7): MAE, RMSE, R2 on close and on return, directional
accuracy (pred > 0 vs actual > 0), Diebold-Mariano vs persistence (daily cross-sectional mean loss
differential, Newey-West 5 lags) on squared close error and squared return error.
Usage: FINAL=1 python bl_regression.py [fit|eval]
"""
import sys

import numpy as np
import pandas as pd

import bl_common as bc
import bl_eval
import bl_seq
from evaluate import nw_mean
from folds import split
from models import SETS, prep

OUT = bc.PROC / "baselines"
PREDS = OUT / "preds_reg.parquet"
LOGIT_SETS = ["M0", "M1", "M2", "M3"]


def ols(tr, te, cols):
    cols = [c for c in cols if tr[c].std() > 0]
    X = np.column_stack([np.ones(len(tr)), tr[cols].to_numpy(float)])
    b = np.linalg.lstsq(X, tr["ret_next"].to_numpy(float), rcond=None)[0]
    return np.column_stack([np.ones(len(te)), te[cols].to_numpy(float)]) @ b


def fit():
    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    for year in bc.YEARS:
        panel, reg = bc.fold_panel(year)
        tr, te = split(panel, year)
        tr, te = tr.merge(reg, on="date", how="left"), te.merge(reg, on="date", how="left")
        assert tr["p_high"].notna().all() and te["p_high"].notna().all()
        tr, te = prep(tr, te)
        o = te[["date", "ticker", "y", "ret_next", "excess_next"]].copy()
        o["fold"] = year
        for m in LOGIT_SETS:
            o["p_R_" + m] = ols(tr, te, SETS[m])
        lstm = bl_seq.panel_fold(year, SETS["M3"], "reg", "LSTM").rename(columns={"pred": "p_R_LSTM"})
        o = o.merge(lstm[["date", "ticker", "p_R_LSTM"]], on=["date", "ticker"], how="left")
        close = bc.prices(year)
        o = o.merge(close, on=["date", "ticker"], how="left")
        assert o["close"].notna().all()
        out.append(o)
        print(year, "done", len(o), flush=True)
    bc.atomic_parquet(pd.concat(out, ignore_index=True), PREDS)


def load():
    p = pd.read_parquet(PREDS)
    p["period"] = np.where(p["fold"] <= 2022, "2018-22", "2023")
    p["p_PERSIST"] = 0.0
    return p


def r2(a, f):
    return 1 - ((a - f) ** 2).sum() / ((a - a.mean()) ** 2).sum()


def reg_metrics(p, models):
    rows = []
    for period, d0 in p.groupby("period"):
        for g in bc.GROUPS:
            d = bc.group(d0, g)
            a_ret, a_close = d["ret_next"], d["close"] * (1 + d["ret_next"])
            pers_se_c = (a_close - d["close"]) ** 2
            pers_se_r = a_ret ** 2
            for m in models:
                q = d["p_" + m]
                ok = q.notna()
                f_close = d["close"] * (1 + q)
                row = {"period": period, "group": g, "model": m, "n": int(ok.sum()),
                       "mae_close": (a_close - f_close)[ok].abs().mean(),
                       "rmse_close": np.sqrt(((a_close - f_close)[ok] ** 2).mean()),
                       "r2_close": r2(a_close[ok], f_close[ok]),
                       "mae_ret": (a_ret - q)[ok].abs().mean(), "rmse_ret": np.sqrt(((a_ret - q)[ok] ** 2).mean()),
                       "r2_ret": r2(a_ret[ok], q[ok]),
                       "dir_acc": ((q > 0) == (a_ret > 0))[ok].mean()}
                if m != "PERSIST":
                    for kind, pers, se in [("close", pers_se_c, (a_close - f_close) ** 2),
                                           ("ret", pers_se_r, (a_ret - q) ** 2)]:
                        dd = (pers - se)[ok].groupby(d.loc[ok, "date"]).mean()     # > 0: model beats persistence
                        mean, t, pv = nw_mean(dd)
                        row |= {f"dm_{kind}_mean_gain": mean, f"dm_{kind}_t": t, f"dm_{kind}_p": pv}
                rows.append(row)
    return pd.DataFrame(rows)


def evaluate():
    p = load()
    models = [c[2:] for c in p.columns if c.startswith("p_")]
    met = reg_metrics(p, models)
    bc.save(met, "regression_metrics")
    # portfolios ranked on predicted return (same rules as the classifiers); PERSIST is constant, so excluded
    bc.save(bl_eval.profit(p, [m for m in models if m != "PERSIST"]), "regression_profit")
    print(met[["period", "group", "model", "mae_close", "rmse_close", "r2_close", "r2_ret", "dir_acc", "dm_close_t",
               "dm_ret_t"]].round(5).to_string(), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] in ([], ["fit"]):
        fit()
    evaluate()
