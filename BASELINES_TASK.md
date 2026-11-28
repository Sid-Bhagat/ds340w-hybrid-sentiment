Read CLAUDE.md, PROGRESS.md, DECISIONS.md and results/FROZEN.md first. Everything below is added
AFTER the 2023 holdout was opened: label it "post-holdout baseline" in DECISIONS.md and SUMMARY.md,
and do not change any existing model, CSV or results/final_2023 file. Same folds (2018-22 walk-forward
+ 2023), same Full and Li-7 groups, same seeds, no tuning on 2023. Write new outputs to new files only.

1. Diagnostics from existing preds (no refit): ROC curves for all models, pooled 2018-22 and 2023,
   Full and Li-7 -> results/figures/roc_*.png. Precision, recall, F1, confusion matrix at 0.5 ->
   results/classification_*.csv.
2. Profit: for the decile long-short (daily and 5-day, gross and net 10 bps/side) report annualized
   return, vol, Sharpe, max drawdown, hit rate, cumulative return. Benchmarks: SPY buy-and-hold,
   equal-weight universe (Full), equal-weight Li-7. Add a Li-7 long-only top-1 strategy. One
   cumulative plot 2018-2023 with benchmarks and a vertical line at 2023-01-01.
3. Dong et al. (2024) baselines: RNN, GRU, 1D-CNN, 4-layer vanilla Transformer (TimesNet only if a
   maintained implementation installs cleanly), each "Non" (price/volume only) and "Sen" (+ our
   sentiment features). Same target, LSTM training protocol (last 20% of training dates as purged
   validation, early stopping), metrics, paired NW tests (vs M3, Sen vs Non) and portfolios as M0-M3.
   Also a Dong-style replication: 50-day window of open/close/volume (+sentiment), predict close 3
   trading days ahead, min-max scaled per stock on training data only; MAE, MSE, R2 on Li-7 and a
   50-stock sample, next to a naive persistence baseline (predicted close = today's close).
4. Li (2025) baseline: reuse the li2025-pca-hmm-replication spec (12 series -> 5 PCs, 4-state
   Gaussian HMM per stock, beta, momentum t-4..t-1, volume) but fit the HMM on training weeks only
   per fold and forward-filter it. Predict next-week outperformance vs SPY on Li-7, plus a daily
   version that adds Li's state probabilities to M0. Same metrics, paired tests vs M1 and M3.
5. Next-day close: add regression versions of M0-M3 and the LSTM predicting ret_next (same folds,
   features, preprocessing). Predicted close = close_t * (1 + predicted return). Report MAE, RMSE,
   R2 on close and on return, plus directional accuracy, next to a persistence baseline
   (predicted close = close_t) and a zero-return baseline, for 2018-22 and 2023, Full and Li-7.
   Diebold-Mariano test vs persistence.
6. Write results/BASELINES.md: one table, rows = all models (ours + Dong + Li + regression), columns =
   accuracy, AUC, log loss, 5-day net Sharpe, max drawdown (and MAE/RMSE/R2 for regression rows),
   for 2018-22 and 2023, Full and Li-7. Add 3-5 plain-language bullets on what it shows.

Do items 1, 2 and 5 first (quick), then 3, then 4. Long jobs: run in the background with nohup,
log to logs/, and record them in PROGRESS.md's background-jobs table. Run pytest at the end; all
existing tests must still pass. Commit each item separately. Do not push.
