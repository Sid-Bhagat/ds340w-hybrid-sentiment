"""Hand check on a from-scratch rerun: re-label the same 200 headlines with the fresh FinBERT scores.

The sample (results/hand_check.csv) and the annotator labels (results/hand_check_llm_A.csv) are fixed inputs.
Only FinBERT's side is recomputed: each headline's score is looked up in the fresh news_scored.parquet and
banded as in hand_check.py. Writes results/hand_check_key_fresh.csv and prints agreement and Cohen's kappa
with annotator A (the reported figures: 53% agreement, kappa 0.29).
"""
import os

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from config import PROC, RESULTS
from hand_check import band

OUT = RESULTS / "hand_check_key_fresh.csv"


def main():
    sample = pd.read_csv(RESULTS / "hand_check.csv", usecols=["id", "headline"])
    scores = (pd.read_parquet(PROC / "news_scored.parquet", columns=["headline", "score"])
              .drop_duplicates("headline"))
    key = sample.merge(scores, on="headline", how="left")
    missing = key["score"].isna().sum()
    if missing:
        print(f"WARNING: {missing} of {len(key)} sample headlines not found in the fresh news_scored.parquet")
    key["finbert_label"] = band(key["score"]).astype(str)
    key["score"] = key["score"].round(3)
    key[["id", "score", "finbert_label"]].to_csv(str(OUT) + ".tmp", index=False)
    os.replace(str(OUT) + ".tmp", OUT)

    a = pd.read_csv(RESULTS / "hand_check_llm_A.csv").merge(key, on="id").dropna(subset=["score"])
    lab = a["llm_label"].str.strip().str.lower()
    print(f"n {len(a)}  agreement {(lab == a['finbert_label']).mean():.3f}  "
          f"kappa {cohen_kappa_score(lab, a['finbert_label']):.3f}  -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
