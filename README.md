# DS 340W: News sentiment × market regime for next-day beat-the-market

## Quick start (no data download)

This runs the saved final-fold models (trained on 2010–2021, tested on 2022) on a small sample, on CPU, in
under two minutes. It needs no FNSPID download and no GPU.

```bash
git clone https://github.com/Sid-Bhagat/ds340w-hybrid-sentiment ds340w && cd ds340w
uv venv --python 3.11 .venv-quick && source .venv-quick/bin/activate
uv pip install -r requirements-quickstart.txt
python quickstart.py
```

Platform notes:

- **Linux, and macOS on Apple Silicon:** the commands above work as written. uv downloads Python 3.11 if it is
  not installed.
- **macOS:** LightGBM needs OpenMP from Homebrew, so run `brew install libomp` first. Intel Macs are not
  supported, because PyTorch 2.6 has no Intel macOS build.
- **Windows (PowerShell):** activate with `.venv-quick\Scripts\activate` instead of `source ...`. The other
  commands are the same.

`quickstart.py` prints accuracy, AUC and log loss for M0–M3 (logistic), LightGBM and the LSTM on the
sample's 2022 rows, next to the committed full-panel 2022 numbers. The sample has 27 tickers (the Li-7
stocks plus 20 random S&P 500 members), so its metrics will not exactly match the full-panel results.

- `models/`: logistic coefficients (`logit_coefs.csv`), LightGBM (`lgbm_M3.txt`), LSTM `state_dict`
  (`lstm_M3.pt`), and `meta.json` (features, seeds, train-fold preprocessing). They were written by
  `src/export_models.py`, which refits the 2022 fold with the frozen settings on the frozen pre-2023 data.
  The refit reproduces the committed 2022 fold metrics exactly (`models/refit_check.csv`). Regenerating it
  needs the processed data and CUDA.
- `sample/sample_2022.csv.gz`: every 2022 row of the 27 tickers, plus each ticker's 19 rows before 2022,
  so the LSTM's 20-day windows are complete. It holds only the preprocessed model inputs, the target `y`,
  `ticker` and `date`. No headline text is included.
- Not included: PLACEBO (its test inputs are re-shuffled), M4, and the `_rel`/`_irr` variants.

**Data attribution.** The sentiment and event features in `sample/` are derived from FNSPID (Dong, Fan &
Peng, 2024, "FNSPID: A Comprehensive Financial News Dataset in Time Series", arXiv:2402.06698). FNSPID is
licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Changes: headlines were scored
with FinBERT, tagged for events, and aggregated to daily per-stock features, and no headline text is
included. The derived sample is shared for non-commercial use under the same license. Price and volume
features are derived from Yahoo Finance data obtained with yfinance.

## Question

Does daily news sentiment predict whether an S&P 500 stock beats SPY the next day, and does that
relationship depend on the market regime? Regimes come from a PCA + 2-state Gaussian HMM, filtered
forward in time. Sentiment is FinBERT applied to FNSPID headlines. Seven large tech stocks (AMZN, AAPL,
GOOGL, META, MSFT, NVDA, TSLA) are a comparison group that follows Li (2025).

- **Target:** y = 1 if the stock's next-day return > SPY's next-day return (day t → t+1).
- **Features:** only information available at day t's close.
- **Models:** logistic regressions M0 (price/volume), M1 (+ regime), M2 (+ sentiment and events),
  M3 (+ sentiment × regime), LightGBM on M3's inputs, an LSTM, and a placebo (sentiment shuffled across
  stocks within each date). Extensions and robustness variants are also included (SEC 8-K features,
  relevance-filtered news, rejected-news sentiment).
- **Evaluation:** accuracy, AUC and log loss per fold and pooled. Paired daily log-loss tests with
  Newey-West standard errors (H1–H3). A daily long/short decile portfolio, with and without 10 bps per side.

## Data

| Source | What we use | Where it goes |
|---|---|---|
| FNSPID (Hugging Face, `Zihan1004/FNSPID`) | `Stock_news/All_external.csv` and `Stock_news/nasdaq_exteral_data.csv`: headlines with timestamps | `data/raw/Stock_news/` |
| yfinance | Adjusted daily prices for the universe and SPY, 2010–2023 | `data/processed/prices.parquet` |
| Wikipedia, "List of S&P 500 companies" | Current constituents, saved once as `universe.csv` | `data/processed/universe.csv` |
| github.com/fja05680/sp500 | Historical S&P 500 membership, so each date uses that day's members | `data/raw/sp500_hist/` |
| SEC EDGAR (`data.sec.gov` submissions JSON) | 8-K filing metadata only (item numbers, timestamps), for the M4 extension | `data/raw/edgar/` |
| FinBERT (`ProsusAI/finbert`) | Headline sentiment, score = P(pos) − P(neg) | `data/processed/finbert_ckpt/` |

Raw data, caches and processed parquet files are not in the repository (`data/` is gitignored).

## Method in brief

1. **News:** keep headlines that match S&P 500 tickers (aliases in `src/tickers.py`), from 2010 on. Assign
   each headline to a trading day with the timing rule: after 4:00 pm ET, on a non-trading day, or
   without a time → next trading day.
2. **Sentiment and events:** FinBERT score per unique headline; regex event tags (earnings beat/miss,
   guidance, buyback, dividend, M&A, FDA, investigation/lawsuit, downgrade/upgrade); daily mean score,
   headline count, `has_news`; sentiment surprise = today's score − trailing 60-day mean (past days only).
3. **Price/volume:** 1, 5 and 20-day returns, 20-day volatility, volume z-score.
4. **Regimes:** PCA on market features, then a 2-state Gaussian HMM refit inside each training fold.
   Probabilities come from our own forward pass, not hmmlearn's smoothed `predict_proba`.
5. **Membership:** a stock-day is included only if the stock was an S&P 500 member that day.
6. **Folds:** expanding walk-forward (see Data split below). Every model uses the same folds.

Leakage tests are in `tests/test_leakage.py`: the target shift changes results, no feature correlates with
the target more than its lag does, fold boundaries are strict, and the 2023 seal and timing rules are checked.

## Data split

Each test year is predicted by a model trained only on earlier years. The 2023 validation year is sealed
and was opened once, after `results/FROZEN.md` was written. That frozen file fixed the models, tests and
robustness checks in advance.

| Part (course rubric name) | Years | Rule | Stock-day rows | Share of all rows |
|---|---|---|---:|---:|
| Training | 2010–2017 | Expanding window. The 2018 model is trained on 2010–2017. Later folds train on all earlier years. | 754,833 | 52.08% |
| Test | 2018–2022 | Walk-forward folds. Each year is predicted by a model trained only on earlier years. | 575,301 | 39.69% |
| Validation (unseen; the sealed holdout) | 2023 | Sealed (`FINAL=1` gate) until `FROZEN.md` was written. Opened once; the single holdout run is in `results/final_2023/`. | 119,271 | 8.23% |
| **Total** | 2010–2023 | `data/processed/panel.parquet`, 558 tickers | **1,449,405** | **100%** |

Counts are from `data/processed/panel.parquet` (2010-02-02 to 2023-12-28). Rows per year: 2010 79,869;
2011 87,886; 2012 89,871; 2013 93,275; 2014 95,555; 2015 98,191; 2016 103,172; 2017 107,014; 2018 109,731;
2019 113,282; 2020 116,323; 2021 117,398; 2022 118,567; 2023 119,271.

The pre-2023 run reported 1,329,657 panel rows in `results/SUMMARY.md`. The current file has 1,330,134
rows before 2023, because prices were re-downloaded for the 2023 run (see `DECISIONS.md`, Session 4b).

## AI use

Pipeline code written with Claude Code (Anthropic). FinBERT validation labels produced by Claude Opus 5.5
and Claude Haiku 5.5 as annotators. Annotator A (Opus 5.5) labeled blind to the FinBERT output. Annotator B
(Haiku 5.5) was not blind to A's labels or the FinBERT output. See `results/hand_check_agreement.md`.

## Setup

Requires Python 3.11 and an NVIDIA GPU with CUDA for FinBERT and the LSTM (developed on an RTX 4070 Laptop,
8 GB). The raw FNSPID files are large (`All_external.csv` 5.4 GB, `nasdaq_exteral_data.csv` 22 GB). They are
read in chunks, so 15 GB of RAM is enough.

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt --index-strategy unsafe-best-match
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

`requirements.txt` pins all 102 packages (a full freeze of the venv that produced the results). It includes the
PyTorch CUDA 12.4 index (`torch==2.6.0+cu124`).

The EDGAR fetch needs a contact in the User-Agent, as the SEC asks. Set it in your environment:

```bash
export SEC_USER_AGENT="Your Name your@email.example"
```

## Running the pipeline

Run from the repository root. FinBERT scoring is checkpointed and resumable, so an interrupted run does not
start over.

```bash
# 0. Universe, prices, membership
python -c "import sys; sys.path.insert(0, 'src'); import prices; prices.get_universe()"   # writes universe.csv
python src/prices.py                       # yfinance prices + SPY (2010 to 2022 unless FINAL=1)
python src/download_membership.py          # fja05680/sp500 membership file, pinned commit (size + sha256 check)
python src/membership.py                   # historical membership mask + prices of removed members

# 1. News
python src/download_fnspid.py                                    # All_external.csv (size + sha256 check)
python src/download_fnspid.py Stock_news/nasdaq_exteral_data.csv
python src/news_filter.py                  # S&P 500 tickers, 2010+, trading-day timing rule
python src/finbert_score.py                # FinBERT on unique headlines (checkpointed, resumable)
python src/finbert_score.py --build        # join scores + event tags onto the filtered news

# 2. SEC 8-K metadata (needs SEC_USER_AGENT)
python src/edgar.py fetch
python src/edgar.py build

# 3. Daily panel and regimes
python src/features.py                     # panel.parquet (leakage-tested features)
python src/regimes.py                      # PCA-HMM regimes, refit per fold, forward-filtered

# 4. Models and evaluation
python src/models.py                       # M0-M3, placebo, logit + LightGBM -> results/*.csv
python src/models_m4.py                    # M4 (adds 8-K features)
python src/lstm.py                         # LSTM on CUDA (fixed seed, early stopping on last 20% of each train fold)
python src/relevance.py                    # relevance-filtered news -> panel_rel.parquet
python src/models_rel.py                   # M2_rel / M3_rel / PLACEBO_rel
python src/models_irr.py                   # rejected-headline sentiment -> panel_irr.parquet
python src/evaluate.py                     # all tables (Full and Li-7), H1-H3, portfolios
python src/figures.py                      # PNG figures, 300 dpi
python src/export_models.py                # optional: quick-start models/ + sample/ (2022 fold, CUDA)

# 5. Tests and hand check
pytest tests/
python src/hand_check.py --agree --input results/hand_check_llm_A.csv --col llm_label

# 6. Post-holdout baselines (added after the 2023 holdout was opened; all read the 2023 fold, so FINAL=1)
FINAL=1 python src/bl_diagnostics.py       # ROC curves + precision/recall/F1/confusion from existing preds (CPU, ~1 min)
FINAL=1 python src/bl_profit.py            # profit stats, SPY/equal-weight benchmarks, Li-7 top-1, cumulative plot (CPU, ~2 min)
FINAL=1 python src/bl_regression.py        # OLS M0-M3 + LSTM regressions of ret_next vs persistence, DM tests (CUDA, ~10 min)
FINAL=1 python src/bl_download.py          # OHLCV for Li-7, SPY, Li's 12 series, 50-stock sample (yfinance, ~1 min)
FINAL=1 python src/bl_dong.py              # Dong (2024) RNN/GRU/CNN/Transformer, Non + Sen (CUDA, ~80 min; resumable)
FINAL=1 python src/bl_dong_rep.py          # Dong-style 50-day price-level replication (CUDA, ~45 min; resumable)
FINAL=1 python src/bl_li.py                # Li (2025) PCA-HMM, walk-forward + forward-filtered, weekly + daily (CPU, ~5 min)
FINAL=1 python src/bl_table.py             # comparison table for results/BASELINES.md (CPU, seconds)
```

Step 6 was run in the background with `nohup` and logs in `logs/bl_*.log`; `bl_dong.py` and `bl_dong_rep.py` were
chained in one job, and `bl_li.py` ran on CPU alongside it. `bl_seq.py`, `bl_eval.py` and `bl_common.py` are
shared modules, not run directly.

Do not re-run `python src/hand_check.py` without `--agree`. That draws the 200-headline sample again and
overwrites the blind sample that annotators labelled.

**Known test status:** with the 2023 data now on disk, three tests that assert the pre-2023 boundary fail by
design: `test_2023_sealed`, one case of `test_8k_timing_rule`, and the max-date check in
`test_8k_files_respect_timing_and_seal`. The other tests pass (see `DECISIONS.md`, Session 4b).

**Sealed 2023 run:** `FINAL=1` opens 2023. It has already been run once, following `results/FROZEN.md`, and
its outputs are in `results/final_2023/`. You do not need `FINAL=1` to reproduce the 2018–2022 results.

### Reproducing everything from scratch (one script)

The step list above does not show three things the committed results depend on: the frozen S&P 500 list,
the `data/processed/pre2023/` snapshot that the baselines read, and the `FINAL=1` rerun for 2023.
`reproduce_from_scratch.sh` runs the whole sequence in the original order (DECISIONS.md, Sessions 3–5):
the pre-2023 run → snapshot → the 2023 holdout run → the post-holdout baselines. Then
`compare_to_committed.py` prints the fresh numbers next to the committed ones.

```bash
git clone https://github.com/Sid-Bhagat/ds340w-hybrid-sentiment ds340w-repro && cd ds340w-repro
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt --index-strategy unsafe-best-match
export SEC_USER_AGENT="Your Name your@email.com"
nohup ./reproduce_from_scratch.sh > logs_repro.txt 2>&1 &
tail -f logs_repro.txt                     # Ctrl+C stops watching; the run continues
python compare_to_committed.py             # when it prints "All steps done"
```

- It needs an NVIDIA GPU and about 35 GB of free disk, because the two FNSPID files are 5.7 GB and 23.2 GB.
  On an RTX 4070 Laptop GPU the steps after the downloads took about 1.5 hours (the Dong baselines take
  about 35 minutes of that). Add the time to download about 29 GB of FNSPID on a machine that has not
  downloaded it before. Each step logs to `logs/repro/<step>.log`, and the main log prints how long each step took. The main
  log only prints when a step finishes, so a long step can look paused; follow its own log instead.
- Keep the machine awake and plugged in. On WSL, keep at least one WSL window open, because closing every
  window can shut WSL down and stop the run even under `nohup`.
- Every new terminal needs `source .venv/bin/activate` (run from the repo folder) before any `python`
  command. Without it, `python` is not found.
- It is resumable. If a step fails (for example a Yahoo or SEC rate limit), rerun the same `nohup` line: it
  skips the finished steps and continues from the failed one. An interrupted FinBERT run continues from its
  checkpoint. Delete `logs/repro/` to start over.
- The universe is the S&P 500 list saved on 2026-11-07 (`frozen/universe.csv`), not today's list.
- **Expect small differences.** Prices are re-downloaded from yfinance, which revises history, and cuDNN
  LSTM training is not bit-deterministic. On the earlier rerun this moved pooled AUC by at most 0.0043
  (DECISIONS.md, Session 4b). `compare_to_committed.py` checks the pattern: whether each p-value is on the
  same side of 0.05, whether each t-stat (when significant), coefficient and Sharpe ratio has the same sign,
  and whether AUC, accuracy and log loss are within 0.01.
- **Stocks that leave Yahoo drop out.** A stock that is acquired or delisted after 2026-11-07 loses its price
  history on Yahoo, so a fresh run has no prices for it. In the 2026-12-07 rerun, AES and Bio-Techne (TECH)
  had both been taken private on 2026-12-02: the panel had 543 of 545 stocks and 3,588 fewer stock-days
  (0.27%). Later reruns may lose more.
- **What moved in the 2026-12-07 rerun.** Every conclusion held: sentiment does not help (2018-22 p = 0.22;
  2023 p = 0.012, worse), the regime effect reverses in 2023, every AUC is within about 0.01 of 0.5, no
  strategy beats SPY after costs, and no network beats "tomorrow = today". The logistic models (M0-M4,
  placebo) matched to about 0.0002 AUC. The retrained LSTM, LightGBM and Dong networks moved more, and a few
  of their tests crossed 0.05: in 2023 the LSTM now beats M3 (p = 0.004, because M3 is below chance that
  year) and LightGBM is significantly worse than M3 (p = 0.026). Sentiment significantly hurt Dong's
  Transformer in 2018-22 (p = 0.009) and CNN in 2023 (p = 0.019). The best net Sharpe tied SPY (0.516 vs 0.516).
- `compare_to_committed.py` covers every table behind the final presentation, grouped by slide. That
  includes precision/recall/F1, the news-day and relevance-filter tests, the 5-day long-short portfolios,
  drawdowns, the Li and Dong baselines, and the price-level baselines (how many networks beat "tomorrow =
  today"). It also covers the hand check: the same 200 headlines and annotator labels, re-labelled by the
  fresh FinBERT run (`src/hand_check_rescore.py`).
- The quick-start export (`export_models.py`) is not rerun, because it is not part of the results.

**Li (2025) replication:** the from-scratch replication of Li (2025) is a separate assignment, in its own repository: [Sid-Bhagat/li2025-pca-hmm-replication](https://github.com/Sid-Bhagat/li2025-pca-hmm-replication).

## Results

- **Summary of every reported number:** [`results/SUMMARY.md`](results/SUMMARY.md) (includes the 2023 holdout
  section and all deviations from the plan).
- **Figures (300 dpi):** [`results/figures/`](results/figures/): cumulative long-short returns, accuracy by fold,
  regime timeline, sentiment coefficient by regime.
- **Tables:** CSV in `results/`, LaTeX in `results/tables/`.
- **Li replication:** [Sid-Bhagat/li2025-pca-hmm-replication](https://github.com/Sid-Bhagat/li2025-pca-hmm-replication).
- **Hand check of FinBERT labels:** `results/hand_check_agreement.md`.
- **Baselines (added after the 2023 holdout was opened; post-holdout, not confirmatory):**
  [`results/BASELINES.md`](results/BASELINES.md) (comparison table and summary), CSV/LaTeX in
  [`results/baselines/`](results/baselines/), ROC curves in `results/figures/roc_*.png`
  ([Full 2018-22](results/figures/roc_full_2018_2022.png), [Full 2023](results/figures/roc_full_2023.png),
  [Li-7 2018-22](results/figures/roc_li7_2018_2022.png), [Li-7 2023](results/figures/roc_li7_2023.png)), and
  cumulative returns vs benchmarks in
  [`results/figures/cumulative_benchmarks.png`](results/figures/cumulative_benchmarks.png).

## Known limitations

- Survivorship bias is reduced by historical membership, not removed. 203 delisted names have no price data.
- FNSPID coverage is thin in 2021 (about 62k headlines, against 109k in 2022).
- FinBERT validation uses two LLM annotators (Claude Opus 5.5 and Claude Haiku 5.5); no human labels were collected.
- The 2023 holdout was run once. Rerunning it with `FINAL=1` would not be a new test.
