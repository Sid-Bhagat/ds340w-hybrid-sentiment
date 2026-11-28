"""Post-holdout baseline item 3a: Dong et al. (2024) architectures on our task.

RNN, GRU, 1D-CNN and a 4-layer vanilla Transformer (bl_seq), each "Non" (price/volume: M0 inputs) and "Sen"
(+ our sentiment block: sent, log_n_news, has_news, sent_surprise, 11 event dummies). Same target (y), folds,
preprocessing, 20-day windows and LSTM training protocol. TimesNet: skipped (see DECISIONS.md).
Per-fold checkpoints in data/processed/baselines/dong_ckpt/ (a finished fold is never refit).
Outputs: results/baselines/dong_metrics.csv, dong_paired.csv, dong_profit.csv
Usage: FINAL=1 python bl_dong.py [fit|eval]
"""
import sys

import pandas as pd

import bl_common as bc
import bl_eval
import bl_seq
from features import PRICE_FEATS
from models import SENT

ARCHS = ["RNN", "GRU", "CNN", "TRANSFORMER"]
SETS = {"Non": PRICE_FEATS, "Sen": PRICE_FEATS + SENT}
CKPT = bc.PROC / "baselines" / "dong_ckpt"
NAMES = [f"{a}_{s}" for a in ARCHS for s in SETS]


def fit():
    CKPT.mkdir(parents=True, exist_ok=True)
    for year in bc.YEARS:
        for a in ARCHS:
            for s, feats in SETS.items():
                f = CKPT / f"{a}_{s}_{year}.parquet"
                if f.exists():
                    continue
                r = bl_seq.panel_fold(year, feats, "clf", a)
                bc.atomic_parquet(r, f)


def load():
    out = None
    for n in NAMES:
        d = pd.concat([pd.read_parquet(CKPT / f"{n}_{y}.parquet") for y in bc.YEARS], ignore_index=True)
        d = d.rename(columns={"pred": "p_" + n})[["date", "ticker", "p_" + n]]
        out = d if out is None else out.merge(d, on=["date", "ticker"], how="outer")
    return out


def main(do_fit=True):
    if do_fit:
        fit()
    p = bl_eval.merged(load())
    models = ["M3", "LSTM"] + NAMES
    met = bl_eval.period_metrics(p, models)
    bc.save(met, "dong_metrics")
    pairs = [("M3", n, f"{n} vs M3") for n in NAMES] + [(f"{a}_Non", f"{a}_Sen", f"{a}: Sen vs Non") for a in ARCHS]
    pt = bl_eval.paired(p, pairs)
    bc.save(pt, "dong_paired")
    bc.save(bl_eval.profit(p, NAMES), "dong_profit")
    print(met.round(4).to_string(), "\n", pt[["period", "group", "test", "mean_daily_logloss_gain", "nw_t", "p_value"]]
          .round(4).to_string(), flush=True)


if __name__ == "__main__":
    main(do_fit=sys.argv[1:] in ([], ["fit"]))
