"""Post-holdout baselines: daily OHLCV (yfinance, auto-adjusted, 2010-01-01..2023-12-29) for
Li-7, SPY, the 12 PCA series of Li (2025) Table 1, and a 50-stock random sample for the Dong-style replication.
Our stored prices only hold close + volume, so the opens (Dong) and highs/lows (Li) need this download.
Sample: seed 340, from panel tickers (not Li-7) present on >= 98% of panel dates in every year 2010-2023.
Outputs: data/raw/baselines/ohlcv.parquet, results/baselines/dong_sample_tickers.csv
"""
import numpy as np
import pandas as pd
import yfinance as yf

import bl_common as bc
from config import LI_STOCKS, SEED

RAW = bc.PROC.parents[0] / "raw" / "baselines"
MACRO = {"NASDAQ": "^IXIC", "SP500": "^GSPC", "RATE_13W": "^IRX", "RATE_5Y": "^FVX", "RATE_10Y": "^TNX",
         "RATE_30Y": "^TYX", "CRUDE_OIL": "CL=F", "GOLD": "GC=F", "NATURAL_GAS": "NG=F", "EUR_USD": "EURUSD=X",
         "JPY_USD": "JPYUSD=X", "AUD_USD": "AUDUSD=X"}


def sample50():
    bc.require_final()
    p = pd.read_parquet(bc.PROC / "panel.parquet", columns=["date", "ticker"])
    p["year"] = p["date"].dt.year
    days = p.groupby("year")["date"].nunique()
    cov = p.groupby(["ticker", "year"]).size().unstack(fill_value=0) / days
    ok = cov.index[(cov >= 0.98).all(axis=1) & ~cov.index.isin(LI_STOCKS)]
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(np.array(sorted(ok)), 50, replace=False))
    print(len(ok), "eligible tickers; sample", pick[:5], "...", flush=True)
    return pick


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    pick = sample50()
    bc.atomic_csv(pd.DataFrame({"ticker": pick}), "dong_sample_tickers", index=False)
    tickers = LI_STOCKS + ["SPY"] + list(MACRO.values()) + pick
    d = yf.download(tickers, start="2010-01-01", end="2024-01-01", auto_adjust=True, progress=False,
                    threads=True, group_by="column")
    df = d.stack(level=1, future_stack=True).reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    df = df.rename(columns={"ticker": "ticker"}).dropna(subset=["close"])
    df = df[["date", "ticker", "open", "high", "low", "close", "volume"]]
    n = df.groupby("ticker").size()
    missing = sorted(set(tickers) - set(n.index))
    assert not missing, f"no data for {missing}"
    assert df["date"].max() < pd.Timestamp("2024-01-01")
    bc.atomic_parquet(df, RAW / "ohlcv.parquet")
    chk = pd.read_parquet(RAW / "ohlcv.parquet")
    print("saved", chk.shape, chk["date"].min().date(), chk["date"].max().date(), chk["ticker"].nunique(), "tickers;",
          "rows/ticker min", n.min(), n.idxmin(), "max", n.max(), flush=True)


if __name__ == "__main__":
    main()
