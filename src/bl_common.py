"""Post-holdout baselines: shared data access (added after 2023 was opened; see DECISIONS.md).

The reported numbers come from two data snapshots: the frozen 2018-22 run (data/processed/pre2023/) and the
one FINAL run for the 2023 fold (data/processed/). Every baseline uses the same snapshot as the number it is
compared with: folds 2018-22 read pre2023/, fold 2023 reads data/processed/ (needs FINAL=1).
"""
import os

import numpy as np
import pandas as pd

from config import LI_STOCKS, PROC, RESULTS, is_final

PRE = PROC / "pre2023"
YEARS = [2018, 2019, 2020, 2021, 2022, 2023]
PERIODS = {"2018-22": [2018, 2019, 2020, 2021, 2022], "2023": [2023]}
GROUPS = ["full", "li7"]
BL = RESULTS / "baselines"          # all new outputs go here (new files only)


def require_final():
    assert is_final(), "post-holdout baselines read the 2023 fold: run with FINAL=1"


def base_dir(year):
    return PRE if year <= 2022 else PROC


def fold_panel(year):
    """Panel and regime probabilities from the snapshot that produced this fold's reported numbers."""
    require_final()
    d = base_dir(year)
    panel = pd.read_parquet(d / "panel.parquet")
    r = pd.read_parquet(d / "regimes.parquet")
    r = r.loc[r["fold"] == year, ["date", "p_high"]]
    r["date"] = r["date"].astype("datetime64[ns]")
    return panel, r


def prices(year):
    """Close prices (date, ticker, close) from the same snapshot."""
    d = base_dir(year)
    p = pd.concat([pd.read_parquet(d / "prices.parquet"), pd.read_parquet(d / "prices_removed.parquet")])
    p = p.rename(columns={"yf_ticker": "ticker"})[["date", "ticker", "close"]]
    p["date"] = p["date"].astype("datetime64[ns]")
    return p.drop_duplicates(["ticker", "date"])


def _load(d):
    p = pd.read_parquet(d / "preds.parquet")
    p = p.merge(pd.read_parquet(d / "preds_lstm.parquet")[["date", "ticker", "p_LSTM"]], on=["date", "ticker"],
                how="left")
    for f, cols in [("preds_m4.parquet", ["has_8k", "p_M4", "p_LGBM_M4"]),
                    ("preds_rel.parquet", ["has_news_rel", "p_M2_rel", "p_M3_rel", "p_PLACEBO_rel"]),
                    ("preds_irr.parquet", ["has_news_irr", "p_M2_irr", "p_M3_irr", "p_PLACEBO_irr"])]:
        p = p.merge(pd.read_parquet(d / f)[["date", "ticker"] + cols], on=["date", "ticker"], how="left")
    return p


def our_preds():
    """Reported predictions of the existing models: frozen 2018-22 + FINAL-run fold 2023."""
    require_final()
    a = _load(PRE)
    b = _load(PROC)
    p = pd.concat([a.loc[a["fold"] <= 2022], b.loc[b["fold"] == 2023]], ignore_index=True)
    p["period"] = np.where(p["fold"] <= 2022, "2018-22", "2023")
    return p


def group(p, g):
    return p.loc[p["ticker"].isin(LI_STOCKS)] if g == "li7" else p


def save(df, name, out=BL):
    """Atomic CSV + LaTeX (default results/baselines/; new files only)."""
    (out / "tables").mkdir(parents=True, exist_ok=True)
    tmp = str(out / f"{name}.csv") + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, out / f"{name}.csv")
    tmp = str(out / "tables" / f"{name}.tex") + ".tmp"
    with open(tmp, "w") as f:
        f.write(df.to_latex(index=False, float_format="%.4f", escape=True))
    os.replace(tmp, out / "tables" / f"{name}.tex")


def atomic_parquet(df, path):
    df.to_parquet(str(path) + ".tmp", index=False)
    os.replace(str(path) + ".tmp", path)


def atomic_csv(df, name, out=BL, index=True):
    out.mkdir(parents=True, exist_ok=True)
    tmp = str(out / f"{name}.csv") + ".tmp"
    df.to_csv(tmp, index=index)
    os.replace(tmp, out / f"{name}.csv")
