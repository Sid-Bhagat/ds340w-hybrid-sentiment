"""Post-holdout baseline item 4: Li (2025) PCA-HMM, walk-forward and forward-filtered.

Spec from li2025-pca-hmm-replication (lirep): weekly bars; the 12 Table-1 series (rates differenced, others %
returns) -> standardise -> PCA, 5 PCs; per stock a 4-state diagonal Gaussian HMM (n_iter 1000, seed 42) on
[weekly return, volume, (High-Low)/Close, PC1..PC5], standardised. Momentum = lag-1 autocovariance of weekly
returns over weeks t-4..t-1. Beta = rolling 52-week OLS beta on ^GSPC (min 26 weeks, weeks <= t).
Changes for prediction (no look-ahead): scaler, PCA and HMM are fit on the fold's training weeks only (week end
before Jan 1 of the test year; from 2010); state probabilities are forward-filtered with regimes.forward_filter
(not hmmlearn's smoothed predict_proba); states are ordered by their filtered mean training-week return (0 = low).
Weekly bars: Monday-Friday weeks on SPY trading days; a week is known at its last trading day's close.
LI_W: per-stock logit, next-week stock return > next-week SPY return, inputs beta, momentum, z(log volume), and
P(state 1..3). Inputs clipped at train 1/99 pct and z-scored with train stats (as models.prep). Li-7 only.
LI_D (daily): M0 inputs + the latest completed week's P(state 1..3), pooled logit on Li-7 daily rows (our panel,
folds, target and prep). Usage: FINAL=1 python bl_li.py
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from hmmlearn.hmm import GaussianHMM
from sklearn.decomposition import PCA

import bl_common as bc
import bl_eval
import bl_profit
from bl_download import MACRO, RAW
from config import LI_STOCKS
from evaluate import COST, logloss_rows
from features import PRICE_FEATS
from folds import split
from models import fit_logit, prep
from regimes import forward_filter

N_STATES, N_PCS, HMM_SEED = 4, 5, 42
RATES = {"RATE_13W", "RATE_5Y", "RATE_10Y", "RATE_30Y"}
STATES = ["li_s1", "li_s2", "li_s3"]           # state 0 (lowest return) is the omitted category


def weekly():
    px = pd.read_parquet(RAW / "ohlcv.parquet")
    px["date"] = px["date"].astype("datetime64[ns]")
    days = px.loc[px["ticker"] == "SPY", "date"]
    px = px.loc[px["date"].isin(days)].copy()
    px["week"] = px["date"].dt.to_period("W-FRI")
    w = px.sort_values("date").groupby(["ticker", "week"]).agg(
        week_end=("date", "last"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        volume=("volume", "sum")).reset_index().sort_values(["ticker", "week"])
    w["ret"] = w.groupby("ticker")["close"].pct_change(fill_method=None)
    macro = w.loc[w["ticker"].isin(MACRO.values())].pivot(index="week", columns="ticker", values="close")
    macro = macro.rename(columns={v: k for k, v in MACRO.items()}).sort_index()
    mret = pd.DataFrame({c: macro[c].diff() if c in RATES else macro[c].pct_change(fill_method=None)
                         for c in macro.columns}).dropna()
    week_end = w.loc[w["ticker"] == "SPY"].set_index("week")["week_end"]
    spy = w.loc[w["ticker"] == "SPY"].set_index("week")["ret"]
    gspc = w.loc[w["ticker"] == "^GSPC"].set_index("week")["ret"]
    s = w.loc[w["ticker"].isin(LI_STOCKS)].copy()
    s["price_range"] = (s["high"] - s["low"]) / s["close"]
    s["log_volume"] = np.log(s["volume"])
    g = s.groupby("ticker")

    def autocov(x):
        x = x - x.mean()
        return np.mean(x[1:] * x[:-1])
    s["momentum"] = g["ret"].transform(lambda r: r.rolling(4).apply(autocov, raw=True).shift(1))
    s["mkt"] = s["week"].map(gspc)
    cov = g[["ret", "mkt"]].apply(lambda d: d["ret"].rolling(52, min_periods=26).cov(d["mkt"])).reset_index(level=0, drop=True)
    var = g["mkt"].transform(lambda m: m.rolling(52, min_periods=26).var())
    s["beta"] = cov / var
    s["ret_next"] = g["ret"].shift(-1)
    s["spy_next"] = s["week"].map(spy.shift(-1))
    s["next_end"] = s["week"].map(week_end.shift(-1))
    s["y"] = (s["ret_next"] > s["spy_next"]).astype(float).where(s["ret_next"].notna() & s["spy_next"].notna())
    return s.reset_index(drop=True), mret


def li_states(s, mret, year):
    """Forward-filtered P(state) per stock-week for weeks ending before the end of `year`; fit on training weeks."""
    start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
    ends = s.drop_duplicates("week").set_index("week")["week_end"]
    m = mret.loc[mret.index.map(lambda wk: ends.get(wk, pd.NaT)) < end]
    m_end = m.index.map(ends)
    mtr = m.loc[m_end < start]
    mu, sd = mtr.mean(), mtr.std(ddof=0)
    pca = PCA(n_components=N_PCS).fit((mtr - mu) / sd)
    pcs = pd.DataFrame(pca.transform((m - mu) / sd), index=m.index, columns=[f"PC{i + 1}" for i in range(N_PCS)])
    out = []
    for t, d in s.groupby("ticker"):
        d = d.loc[d["week_end"] < end].set_index("week").join(pcs, how="inner").dropna(subset=["ret", "price_range"])
        cols = ["ret", "volume", "price_range"] + list(pcs.columns)
        tr = (d["week_end"] < start).to_numpy()
        X = d[cols].to_numpy(float)
        X = (X - X[tr].mean(0)) / X[tr].std(0)
        hmm = GaussianHMM(N_STATES, covariance_type="diag", n_iter=1000, random_state=HMM_SEED).fit(X[tr])
        P = forward_filter(X, hmm.startprob_, hmm.transmat_, hmm.means_, hmm.covars_)
        order = np.argsort((P[tr] * d["ret"].to_numpy()[tr, None]).sum(0) / P[tr].sum(0), kind="stable")
        P = P[:, order]
        r = pd.DataFrame(P[:, 1:], columns=STATES, index=d.index).reset_index()
        r["ticker"], r["week_end"] = t, d["week_end"].to_numpy()
        out.append(r)
    return pd.concat(out, ignore_index=True)


def zfit(tr, te, cols):
    tr, te = tr.copy(), te.copy()
    for c in cols:
        lo, hi = tr[c].quantile([0.01, 0.99])
        mu, sd = tr[c].clip(lo, hi).mean(), tr[c].clip(lo, hi).std()
        for d in (tr, te):
            d[c] = (d[c].clip(lo, hi) - mu) / (sd if sd > 0 else 1.0)
    return tr, te


def run():
    bc.require_final()
    s, mret = weekly()
    wk_rows, d_rows, coefs = [], [], []
    for year in bc.YEARS:
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
        st = li_states(s, mret, year)
        # weekly model
        w = s.merge(st, on=["week", "ticker", "week_end"], how="inner").dropna(subset=["beta", "momentum", "y"])
        trw = w.loc[(w["week_end"] < start) & (w["next_end"] < start)]
        tew = w.loc[(w["week_end"] >= start) & (w["week_end"] < end)]
        trw, tew = zfit(trw, tew, ["beta", "momentum"])
        for t in LI_STOCKS:
            a, b = trw.loc[trw["ticker"] == t].copy(), tew.loc[tew["ticker"] == t].copy()
            a, b = zfit(a, b, ["log_volume"])
            cols = ["beta", "momentum", "log_volume"] + STATES
            X = sm.add_constant(a[cols].to_numpy(float))
            res = sm.Logit(a["y"].to_numpy(), X).fit(disp=0, maxiter=200)
            b["p_LI_W"] = res.predict(sm.add_constant(b[cols].to_numpy(float), has_constant="add"))
            b["fold"] = year
            wk_rows.append(b[["week", "week_end", "ticker", "fold", "y", "ret_next", "spy_next", "p_LI_W"]])
        # daily model: latest completed week's state probabilities, as of day t's close
        panel, reg = bc.fold_panel(year)
        panel = panel.merge(reg, on="date", how="inner")          # prep() expects p_high (not an LI_D input)
        panel = panel.loc[panel["ticker"].isin(LI_STOCKS) & (panel["date"] < end)].sort_values("date")
        panel["date"] = panel["date"].astype("datetime64[ns]")
        stp = st.sort_values("week_end")[["ticker", "week_end"] + STATES]
        panel = pd.merge_asof(panel, stp, left_on="date", right_on="week_end", by="ticker", direction="backward")
        panel = panel.dropna(subset=STATES)
        assert (panel["week_end"] <= panel["date"]).all()
        tr, te = split(panel, year)
        tr, te = prep(tr, te)
        o = te[["date", "ticker"]].copy()
        o["p_LI_D"] = fit_logit(tr, te, PRICE_FEATS + STATES, "LI_D", year, coefs)
        d_rows.append(o)
        print(year, "weekly test", len(tew), "daily train", len(tr), "test", len(te), flush=True)
    return pd.concat(wk_rows, ignore_index=True), pd.concat(d_rows, ignore_index=True), pd.DataFrame(coefs)


def weekly_eval(wk):
    wk = wk.assign(period=np.where(wk["fold"] <= 2022, "2018-22", "2023"))
    met, prof = [], []
    for period, d in wk.groupby("period"):
        from sklearn.metrics import roc_auc_score
        met.append({"period": period, "group": "li7", "model": "LI_W", "n": len(d),
                    "accuracy": ((d["p_LI_W"] > 0.5) == d["y"]).mean(), "auc": roc_auc_score(d["y"], d["p_LI_W"]),
                    "logloss": logloss_rows(d["y"], d["p_LI_W"]).mean()})
        # weekly long top-1 / short bottom-1 (decile rule with 7 stocks: k = 1) and long-only top-1
        rk_hi = d.groupby("week")["p_LI_W"].rank(ascending=False, method="first")
        rk_lo = d.groupby("week")["p_LI_W"].rank(ascending=True, method="first")
        for strat, w in [("decile_ls_weekly", (rk_hi == 1).astype(float) - (rk_lo == 1).astype(float)),
                         ("li7_top1_long_weekly", (rk_hi == 1).astype(float))]:
            W = d.assign(w=w).pivot_table(index="week", columns="ticker", values="w", fill_value=0.0).sort_index()
            R = d.pivot_table(index="week", columns="ticker", values="ret_next").reindex_like(W).fillna(0.0)
            gross = (W * R).sum(axis=1)
            to = W.diff().abs().sum(axis=1)
            to.iloc[0] = W.iloc[0].abs().sum()
            for kind, r in [("gross", gross), ("net_10bps", gross - COST * to)]:
                st = bl_profit.stats(r, ppy=52)
                prof.append({"period": period, "group": "li7", "strategy": strat, "model": "LI_W", "returns": kind,
                             **st, "mean_turnover": to.mean()})
    return pd.DataFrame(met), pd.DataFrame(prof)


def main():
    wk, daily, coefs = run()
    bc.atomic_parquet(wk, bc.PROC / "baselines" / "preds_li_weekly.parquet")
    bc.atomic_parquet(daily, bc.PROC / "baselines" / "preds_li_daily.parquet")
    bc.save(coefs[["fold", "model", "term", "coef", "se", "z", "p"]], "li_daily_coefs")
    wm, wp = weekly_eval(wk)
    p = bl_eval.merged(daily)
    li = p.loc[p["ticker"].isin(LI_STOCKS)]
    dm = bl_eval.period_metrics(li, ["M0", "M1", "M3", "LI_D"])
    dm = dm.loc[dm["group"] == "li7"]
    bc.save(pd.concat([wm, dm], ignore_index=True), "li_metrics")
    pt = bl_eval.paired(li, [("M1", "LI_D", "LI_D vs M1"), ("M3", "LI_D", "LI_D vs M3"), ("M0", "LI_D", "LI_D vs M0")])
    bc.save(pt.loc[pt["group"] == "li7"], "li_paired")
    dp = bl_eval.profit(li, ["LI_D"], groups=["li7"])
    bc.save(pd.concat([wp, dp], ignore_index=True), "li_profit")
    print(pd.concat([wm, dm]).round(4).to_string(), "\n", pt.loc[pt["group"] == "li7"].round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
