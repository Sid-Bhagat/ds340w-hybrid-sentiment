# Baselines (POST-HOLDOUT BASELINE)

**Label: post-holdout baseline.** Everything here was added on 2026-11-28, after the 2023 holdout had been opened and seen (BASELINES_TASK.md). It is descriptive and comparative, not confirmatory, and does not change any pre-registered result in FROZEN.md / SUMMARY.md. Same folds (2018-22 walk-forward + 2023), Full and Li-7 groups, seeds, preprocessing, and no tuning on 2023. Our models' numbers are the reported ones (frozen 2018-22 run; the FINAL run for 2023). Every new model uses the same data snapshot per fold. Details and every deviation are in DECISIONS.md (Session 5). Code: `src/bl_*.py` (run from `src/` with `FINAL=1`). CSVs/LaTeX: `results/baselines/`.

## Main table

Pooled per period. **Acc/AUC/LogL**: next-day beat-SPY classification. For regression rows, Acc = directional accuracy of the predicted return (pred > 0 vs actual > 0), so it is not comparable with the classifiers' Acc. **Sh5n / MDD**: annualised Sharpe and max drawdown of the 5-day rebalanced decile long-short, net of 10 bps per side (Li-7: decile rule with 7 stocks = long top-1 / short bottom-1; LI_W: weekly rebalanced, annualised with 52). Regression portfolios rank on predicted return. Coin-flip log loss = 0.6931. Benchmarks (no costs): SPY buy-and-hold Sharpe 0.52 (2018-22) / 1.90 (2023); equal-weight Full 0.52 / 1.12; equal-weight Li-7 0.60 / 3.05.

| Model | Family | Acc 2018-22 Full | AUC 2018-22 Full | LogL 2018-22 Full | Sh5n 2018-22 Full | MDD 2018-22 Full | Acc 2018-22 Li7 | AUC 2018-22 Li7 | LogL 2018-22 Li7 | Sh5n 2018-22 Li7 | MDD 2018-22 Li7 | Acc 2023 Full | AUC 2023 Full | LogL 2023 Full | Sh5n 2023 Full | MDD 2023 Full | Acc 2023 Li7 | AUC 2023 Li7 | LogL 2023 Li7 | Sh5n 2023 Li7 | MDD 2023 Li7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | ours | 0.5020 | 0.5045 | 0.6932 | 0.51 | -39% | 0.5177 | 0.5249 | 0.6925 | -0.20 | -76% | 0.4989 | 0.4994 | 0.6932 | -2.46 | -35% | 0.5043 | 0.5334 | 0.6934 | -1.08 | -52% |
| M1 | ours | 0.5056 | 0.5091 | 0.6931 | 0.48 | -41% | 0.5154 | 0.5218 | 0.6925 | -0.28 | -74% | 0.4941 | 0.4915 | 0.6935 | -2.59 | -37% | 0.5055 | 0.5519 | 0.6930 | -1.15 | -44% |
| M2 | ours | 0.5056 | 0.5096 | 0.6930 | 0.43 | -41% | 0.5177 | 0.5255 | 0.6924 | 0.35 | -55% | 0.4932 | 0.4907 | 0.6936 | -2.71 | -36% | 0.4871 | 0.5389 | 0.6941 | -1.92 | -58% |
| M3 | ours | 0.5051 | 0.5093 | 0.6930 | 0.43 | -33% | 0.5202 | 0.5260 | 0.6924 | 0.34 | -57% | 0.4936 | 0.4907 | 0.6936 | -2.66 | -35% | 0.4882 | 0.5395 | 0.6940 | -2.23 | -63% |
| PLACEBO | ours | 0.5055 | 0.5091 | 0.6931 | 0.34 | -42% | 0.5179 | 0.5223 | 0.6925 | 0.16 | -61% | 0.4940 | 0.4913 | 0.6935 | -2.52 | -36% | 0.5077 | 0.5520 | 0.6930 | -0.48 | -42% |
| LGBM | ours | 0.5028 | 0.5042 | 0.6944 | -0.64 | -54% | 0.5163 | 0.5157 | 0.6936 | 0.31 | -71% | 0.5018 | 0.5005 | 0.6941 | -3.23 | -30% | 0.5003 | 0.5345 | 0.6950 | 0.08 | -26% |
| LSTM | ours | 0.5063 | 0.5107 | 0.6930 | 0.06 | -44% | 0.5093 | 0.5167 | 0.6927 | -0.38 | -67% | 0.4951 | 0.4942 | 0.6933 | -2.82 | -32% | 0.5198 | 0.5550 | 0.6930 | -1.43 | -52% |
| M2_rel | ours | 0.5054 | 0.5092 | 0.6931 | 0.47 | -38% | 0.5171 | 0.5265 | 0.6924 | -0.34 | -72% | 0.4943 | 0.4911 | 0.6935 | -2.71 | -37% | 0.4859 | 0.5433 | 0.6942 | -0.91 | -49% |
| M3_rel | ours | 0.5051 | 0.5089 | 0.6931 | 0.46 | -36% | 0.5181 | 0.5268 | 0.6924 | -0.19 | -71% | 0.4943 | 0.4913 | 0.6935 | -2.59 | -36% | 0.4836 | 0.5433 | 0.6942 | -1.02 | -51% |
| PLACEBO_rel | ours | 0.5055 | 0.5090 | 0.6931 | 0.29 | -45% | 0.5168 | 0.5239 | 0.6924 | -0.28 | -69% | 0.4933 | 0.4913 | 0.6935 | -2.49 | -35% | 0.5066 | 0.5547 | 0.6929 | -0.67 | -42% |
| M2_irr | ours | 0.5058 | 0.5096 | 0.6930 | 0.33 | -43% | 0.5170 | 0.5254 | 0.6924 | -0.25 | -79% | 0.4936 | 0.4911 | 0.6936 | -2.65 | -35% | 0.4905 | 0.5488 | 0.6939 | -0.83 | -42% |
| M3_irr | ours | 0.5057 | 0.5094 | 0.6930 | 0.42 | -38% | 0.5182 | 0.5252 | 0.6924 | -0.19 | -78% | 0.4934 | 0.4910 | 0.6936 | -2.60 | -34% | 0.4900 | 0.5494 | 0.6938 | -0.80 | -42% |
| PLACEBO_irr | ours | 0.5056 | 0.5090 | 0.6931 | 0.30 | -39% | 0.5137 | 0.5204 | 0.6926 | -0.44 | -84% | 0.4939 | 0.4913 | 0.6935 | -2.68 | -37% | 0.5072 | 0.5494 | 0.6930 | -0.78 | -43% |
| M4 | ours | 0.5048 | 0.5091 | 0.6931 | 0.35 | -35% | 0.5185 | 0.5260 | 0.6924 | 0.40 | -49% | 0.4938 | 0.4909 | 0.6936 | -2.79 | -36% | 0.4859 | 0.5393 | 0.6939 | -2.08 | -62% |
| LGBM_M4 | ours | 0.5020 | 0.5037 | 0.6943 | -0.52 | -50% | 0.5105 | 0.5126 | 0.6936 | -0.48 | -81% | 0.5012 | 0.5006 | 0.6941 | -2.93 | -28% | 0.5060 | 0.5319 | 0.6952 | 1.04 | -23% |
| RNN_Non | Dong (2024) | 0.5035 | 0.5072 | 0.6931 | 0.46 | -35% | 0.5147 | 0.5188 | 0.6927 | -0.95 | -90% | 0.4991 | 0.4977 | 0.6933 | -1.49 | -22% | 0.5215 | 0.5297 | 0.6935 | -1.27 | -58% |
| RNN_Sen | Dong (2024) | 0.5041 | 0.5069 | 0.6932 | 0.44 | -42% | 0.5162 | 0.5234 | 0.6925 | 0.01 | -56% | 0.5044 | 0.5043 | 0.6931 | -2.07 | -23% | 0.4722 | 0.5009 | 0.6955 | -0.97 | -46% |
| GRU_Non | Dong (2024) | 0.5030 | 0.5067 | 0.6932 | -0.02 | -43% | 0.5075 | 0.5147 | 0.6929 | -0.77 | -89% | 0.4989 | 0.5003 | 0.6932 | -1.99 | -24% | 0.5290 | 0.5441 | 0.6929 | -1.86 | -70% |
| GRU_Sen | Dong (2024) | 0.5039 | 0.5070 | 0.6932 | 0.04 | -41% | 0.5121 | 0.5187 | 0.6927 | -0.04 | -53% | 0.4982 | 0.4994 | 0.6933 | -2.15 | -25% | 0.5129 | 0.5402 | 0.6928 | -0.81 | -49% |
| CNN_Non | Dong (2024) | 0.5021 | 0.5040 | 0.6932 | 0.48 | -39% | 0.5146 | 0.5164 | 0.6928 | -0.58 | -85% | 0.5025 | 0.4958 | 0.6932 | -1.88 | -26% | 0.4986 | 0.5226 | 0.6947 | -0.84 | -52% |
| CNN_Sen | Dong (2024) | 0.5021 | 0.5043 | 0.6932 | 0.41 | -31% | 0.5045 | 0.5113 | 0.6929 | -0.71 | -92% | 0.4992 | 0.4927 | 0.6933 | -1.52 | -20% | 0.4854 | 0.5146 | 0.6949 | -0.36 | -44% |
| TRANSFORMER_Non | Dong (2024) | 0.5058 | 0.5094 | 0.6930 | -0.07 | -38% | 0.5132 | 0.5158 | 0.6929 | -0.16 | -75% | 0.4978 | 0.5048 | 0.6933 | -1.77 | -23% | 0.5416 | 0.5360 | 0.6928 | -1.36 | -56% |
| TRANSFORMER_Sen | Dong (2024) | 0.5052 | 0.5090 | 0.6930 | 0.02 | -44% | 0.5152 | 0.5210 | 0.6927 | -0.55 | -78% | 0.4935 | 0.5029 | 0.6935 | -0.95 | -18% | 0.5221 | 0.5361 | 0.6927 | -0.76 | -51% |
| R_M0 | regression | 0.5191 |  |  | 0.16 | -43% | 0.5176 |  |  | -0.86 | -91% | 0.5141 |  |  | -1.07 | -23% | 0.5387 |  |  | 0.01 | -46% |
| R_M1 | regression | 0.5185 |  |  | 0.16 | -44% | 0.5145 |  |  | -0.74 | -88% | 0.5147 |  |  | -1.28 | -25% | 0.5399 |  |  | -0.17 | -44% |
| R_M2 | regression | 0.5182 |  |  | 0.29 | -43% | 0.5164 |  |  | -0.54 | -88% | 0.5145 |  |  | -1.09 | -22% | 0.5353 |  |  | -1.21 | -57% |
| R_M3 | regression | 0.5177 |  |  | 0.19 | -45% | 0.5154 |  |  | -0.53 | -87% | 0.5138 |  |  | -1.06 | -21% | 0.5341 |  |  | -0.92 | -51% |
| R_LSTM | regression | 0.5104 |  |  | -0.77 | -52% | 0.5105 |  |  | -0.36 | -91% | 0.5056 |  |  | -3.51 | -26% | 0.4951 |  |  | -1.30 | -59% |
| PERSIST | regression | 0.4791 |  |  |  |  | 0.4729 |  |  |  |  | 0.4796 |  |  |  |  | 0.4487 |  |  |  |  |
| LI_W | Li (2025) |  |  |  |  |  | 0.5047 | 0.4937 | 0.7093 | -0.52 | -74% |  |  |  |  |  | 0.5070 | 0.4563 | 0.7036 | -0.19 | -26% |
| LI_D | Li (2025) |  |  |  |  |  | 0.4991 | 0.4948 | 0.6940 | -1.20 | -95% |  |  |  |  |  | 0.4894 | 0.5023 | 0.6937 | -1.60 | -55% |

**Regression rows, continued** (next-day close forecasts; predicted close = close_t x (1 + predicted return)). PERSIST = predicted close = close_t, which is the same forecast as a zero return. R2 on close is ~0.999 for every row because price levels differ across stocks (see regression_metrics.csv), so R2 is shown on returns. Diebold-Mariano tests vs persistence: results/baselines/regression_metrics.csv.

| Model | MAE $ 2018-22 Full | RMSE $ 2018-22 Full | R2 ret 2018-22 Full | DirAcc 2018-22 Full | MAE $ 2018-22 Li7 | RMSE $ 2018-22 Li7 | R2 ret 2018-22 Li7 | DirAcc 2018-22 Li7 | MAE $ 2023 Full | RMSE $ 2023 Full | R2 ret 2023 Full | DirAcc 2023 Full | MAE $ 2023 Li7 | RMSE $ 2023 Li7 | R2 ret 2023 Li7 | DirAcc 2023 Li7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R_M0 | 1.6730 | 5.0978 | -0.00016 | 0.5191 | 2.1962 | 4.0664 | -0.00061 | 0.5176 | 1.8314 | 5.3471 | -0.00126 | 0.5141 | 2.6716 | 4.1238 | -0.01241 | 0.5387 |
| R_M1 | 1.6732 | 5.0993 | -0.00037 | 0.5185 | 2.1962 | 4.0669 | -0.00075 | 0.5145 | 1.8313 | 5.3465 | -0.00129 | 0.5147 | 2.6706 | 4.1234 | -0.01239 | 0.5399 |
| R_M2 | 1.6732 | 5.0991 | -0.00033 | 0.5182 | 2.1957 | 4.0659 | -0.00031 | 0.5164 | 1.8314 | 5.3442 | -0.00141 | 0.5145 | 2.6708 | 4.1236 | -0.01330 | 0.5353 |
| R_M3 | 1.6735 | 5.0990 | -0.00049 | 0.5177 | 2.1960 | 4.0662 | -0.00048 | 0.5154 | 1.8318 | 5.3450 | -0.00151 | 0.5138 | 2.6713 | 4.1243 | -0.01348 | 0.5341 |
| R_LSTM | 1.6771 | 5.0867 | -0.00587 | 0.5104 | 2.1961 | 4.0619 | -0.00948 | 0.5105 | 1.8507 | 5.3855 | -0.02284 | 0.5056 | 2.7420 | 4.2315 | -0.08236 | 0.4951 |
| PERSIST | 1.6737 | 5.0958 | -0.00043 | 0.4791 | 2.1968 | 4.0602 | -0.00081 | 0.4729 | 1.8342 | 5.3542 | -0.00123 | 0.4796 | 2.6788 | 4.1299 | -0.01811 | 0.4487 |

**Dong-style price-level replication** (50-day open/close/volume (+sentiment) window, close 3 days ahead, per-stock min-max on training data, scaled-close metrics; RNN/GRU/LSTM/CNN/Transformer x Non/Sen; full table in dong_replication.csv):

| Sample | Period | Persistence MAE / MSE / R2 | Best net (by MSE) | Its MAE / MSE / R2 | Nets beating persistence on MSE |
|---|---|---|---|---|---|
| Li-7 | 2018-22 | 0.0371 / 0.00514 / 0.9874 | CNN_Non | 0.1386 / 0.05085 / 0.8752 | 0 of 10 |
| Li-7 | 2023 | 0.0226 / 0.00100 / 0.9839 | GRU_Sen | 0.0391 / 0.00310 / 0.9502 | 0 of 10 |
| 50-stock | 2018-22 | 0.0258 / 0.00133 / 0.9779 | LSTM_Non | 0.0285 / 0.00153 / 0.9746 | 0 of 10 |
| 50-stock | 2023 | 0.0187 / 0.00065 / 0.9876 | GRU_Sen | 0.0193 / 0.00069 / 0.9869 | 0 of 10 |

## What it shows

- **No baseline beats our models, and none of them beats chance by much.** Every classifier has AUC 0.49-0.53 on the Full universe and log loss within 0.002 of a coin flip. The four Dong architectures never beat M3 in 2018-22 (all |t| < 1.8, Full and Li-7), and adding our sentiment ("Sen" vs "Non") never helps significantly there. In 2023, RNN_Sen and GRU_Non edge out M3 on the Full universe (p 0.02, 0.04), but that year M3 itself is below chance (AUC 0.491), so this is "less bad", not skill.
- **Li (2025)'s PCA-HMM does not predict once it is fit without look-ahead.** Fit on training weeks only and forward-filtered, the weekly model has AUC 0.494 (2018-22) and 0.456 (2023), with log loss worse than a coin flip. Adding Li's state probabilities to M0 (LI_D) is significantly worse than M0, M1 and M3 in 2018-22 (t ~ -2.8) and level in 2023. Caveat: LI_D is trained on Li-7 rows only.
- **Next-day close forecasts are persistence in disguise.** The OLS models' MAE and RMSE are within 0.3% of "tomorrow = today", and the LSTM regressor's are up to 2.5% worse. Out-of-sample R2 on returns is <= 0, and no Diebold-Mariano test beats persistence (best: Li-7 2023, t 1.9, p 0.06). The LSTM regressor is significantly worse in 2023 (t -5.0). The ~52% directional accuracy is roughly the share of up days. In the Dong-style replication, persistence has the lowest MSE in every sample and period.
- **The trading results come from the market, not from the signal.** In 2018-22 the 5-day net decile long-short Sharpe of M0-M3 (0.43-0.51) is below simply holding SPY (0.52), and in 2023 every long-short strategy on the Full universe loses (Sharpe -0.95 to -3.5) while SPY gained 27%. On Li-7 the long-short is one stock vs one stock, and its Sharpes swing from -2.2 to +1.0. The Li-7 long-only top-1 strategy looks strong (M2: 29.7%/yr net in 2018-22 vs 15.4% for equal-weight Li-7), but it holds one mega-cap tech stock at a time, so it is mostly a concentrated bet on the tech rally. In 2023 the main models' top-1 trails equal-weight Li-7 (M0-M3 and LSTM: 48-88% vs 114%), while a few others beat it (LGBM_M4 148%, the best Dong model 156%). With one position per day for one year, these differences are very noisy.
- **Bottom line for the paper:** the negative main result holds up against the comparison models: sentiment, regimes, deeper sequence models (RNN/GRU/CNN/Transformer/LSTM) and Li's HMM regimes add no reliable next-day predictability for S&P 500 stocks, and price-level "accuracy" (R2 ~ 0.99) is an artefact of predicting persistence.

## Files
- Item 1: results/figures/roc_{full,li7}_{2018_2022,2023}.png; results/classification_{full,li7}.csv (precision, recall, F1, confusion matrix at 0.5).
- Item 2: results/baselines/profit_{full,li7}.csv (+ profit_daily_*.csv); results/figures/cumulative_benchmarks.png.
- Item 3: dong_metrics.csv, dong_paired.csv, dong_profit.csv, dong_replication.csv, dong_sample_tickers.csv. TimesNet skipped (it would replace torch 2.6 + CUDA 12.4).
- Item 4: li_metrics.csv, li_paired.csv, li_profit.csv, li_daily_coefs.csv.
- Item 5: regression_metrics.csv (MAE/RMSE/R2 on close and return, directional accuracy, DM tests), regression_profit.csv.
- Item 6: baselines_table.csv (long format of the tables above).
