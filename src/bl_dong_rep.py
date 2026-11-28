"""Post-holdout baseline item 3b: Dong-style price-level replication.

Input: 50-day window of open, close, volume ("Non") + daily FinBERT sentiment ("Sen": mean score that trading
day, 0 without news, from our panel's timing rule). Target: close 3 trading days ahead. Per stock, every input and
the target are min-max scaled with that stock's min/max over training rows only (dated before the test year).
Samples: Li-7 and a 50-stock random sample (bl_download), each trained separately (one pooled model per sample).
Architectures RNN, GRU, LSTM, CNN, TRANSFORMER (bl_seq) with the LSTM protocol (purged last-20% validation, early
stopping, seed 340 + year). Exception: batch 256 instead of 4096 (Li-7 has ~15k training windows). Same
walk-forward folds 2018-2023. Baseline PERSIST: predicted close(t+3) = close(t).
Metrics on scaled close (Dong's convention): MAE, MSE, R2, plus MAE in dollars.
Usage: FINAL=1 python bl_dong_rep.py [fit|eval]
"""
import sys

import numpy as np
import pandas as pd

import bl_common as bc
import bl_seq
from bl_download import RAW
from config import LI_STOCKS, SEED

WIN, H = 50, 3
ARCHS = ["RNN", "GRU", "LSTM", "CNN", "TRANSFORMER"]
CKPT = bc.PROC / "baselines" / "dongrep_ckpt"


def data():
    bc.require_final()
    px = pd.read_parquet(RAW / "ohlcv.parquet")
    sample = pd.read_csv(bc.BL / "dong_sample_tickers.csv")["ticker"].tolist()
    px = px.loc[px["ticker"].isin(LI_STOCKS + sample)]
    # trading days = SPY days (drops the odd 2010-01-01 row some feeds carry)
    spy_days = pd.read_parquet(RAW / "ohlcv.parquet").query("ticker == 'SPY'")["date"]
    px = px.loc[px["date"].isin(spy_days)].sort_values(["ticker", "date"]).reset_index(drop=True)
    sent = pd.read_parquet(bc.PROC / "panel.parquet", columns=["date", "ticker", "sent"])
    px = px.merge(sent, on=["date", "ticker"], how="left").fillna({"sent": 0.0})
    g = px.groupby("ticker")
    px["target_close"] = g["close"].shift(-H)
    px["target_date"] = g["date"].shift(-H)
    px["pos"] = g.cumcount()
    return {"li7": px.loc[px["ticker"].isin(LI_STOCKS)].reset_index(drop=True),
            "s50": px.loc[px["ticker"].isin(sample)].reset_index(drop=True)}


def scale(d, year):
    """Per-stock min-max on rows dated before the test year (training data only)."""
    start = pd.Timestamp(f"{year}-01-01")
    d = d.loc[d["date"] < pd.Timestamp(f"{year + 1}-01-01")].copy()
    tr = d.loc[d["date"] < start]
    lo, hi = tr.groupby("ticker")[["open", "close", "volume"]].min(), tr.groupby("ticker")[["open", "close", "volume"]].max()
    for c in ["open", "close", "volume"]:
        a, b = d["ticker"].map(lo[c]), d["ticker"].map(hi[c])
        d[c + "_s"] = (d[c] - a) / (b - a)
    a, b = d["ticker"].map(lo["close"]), d["ticker"].map(hi["close"])
    d["target_s"] = (d["target_close"] - a) / (b - a)
    d["close_lo"], d["close_hi"] = a, b
    return d.reset_index(drop=True), start


def fold(d, year, arch, feats):
    d, start = scale(d, year)
    ok = (d["pos"] >= WIN - 1).to_numpy() & d["target_s"].notna().to_numpy()
    is_tr = ok & (d["date"] < start).to_numpy() & (d["target_date"] < start).to_numpy()
    is_te = ok & (d["date"] >= start).to_numpy()
    tr_dates = np.sort(d.loc[is_tr, "date"].unique())
    cut = tr_dates[int(0.8 * len(tr_dates))]
    fit = is_tr & (d["target_date"] < cut).to_numpy()
    val = is_tr & (d["date"] >= cut).to_numpy()
    pred, _ = bl_seq.fit_predict(arch, d[feats].to_numpy(np.float32), d["target_s"].fillna(0).to_numpy(np.float32),
                                 fit, val, is_te, "reg", SEED + year, seq=WIN, log=f"rep {arch} {year}")
    r = d.loc[is_te, ["date", "ticker", "close", "target_close", "close_lo", "close_hi", "close_s", "target_s"]].copy()
    r["fold"], r["pred_s"] = year, pred
    return r


def fit():
    CKPT.mkdir(parents=True, exist_ok=True)
    old = bl_seq.BATCH
    bl_seq.BATCH = 256
    try:
        for name, d in data().items():
            for year in bc.YEARS:
                for arch in ARCHS:
                    for s, feats in [("Non", ["open_s", "close_s", "volume_s"]),
                                     ("Sen", ["open_s", "close_s", "volume_s", "sent"])]:
                        f = CKPT / f"{name}_{arch}_{s}_{year}.parquet"
                        if not f.exists():
                            bc.atomic_parquet(fold(d, year, arch, feats), f)
    finally:
        bl_seq.BATCH = old


def evaluate():
    rows = []
    for name in ["li7", "s50"]:
        for period, years in bc.PERIODS.items():
            ref = None
            for arch in ARCHS:
                for s in ["Non", "Sen"]:
                    d = pd.concat([pd.read_parquet(CKPT / f"{name}_{arch}_{s}_{y}.parquet") for y in years])
                    if ref is None:
                        ref = d
                        a = d["target_s"]
                        pers = d["close_s"]
                        rows.append(metrics(name, period, "PERSIST", a, pers, d, d["close"]))
                    pred_close = d["close_lo"] + d["pred_s"] * (d["close_hi"] - d["close_lo"])
                    rows.append(metrics(name, period, f"{arch}_{s}", d["target_s"], d["pred_s"], d, pred_close))
    out = pd.DataFrame(rows)
    bc.save(out, "dong_replication")
    print(out.round(5).to_string(), flush=True)


def metrics(sample, period, model, a, f, d, f_close):
    return {"sample": sample, "period": period, "model": model, "n": len(a), "mae_scaled": (a - f).abs().mean(),
            "mse_scaled": ((a - f) ** 2).mean(), "r2_scaled": 1 - ((a - f) ** 2).sum() / ((a - a.mean()) ** 2).sum(),
            "mae_dollars": (d["target_close"] - f_close).abs().mean()}


if __name__ == "__main__":
    if sys.argv[1:] in ([], ["fit"]):
        fit()
    evaluate()
