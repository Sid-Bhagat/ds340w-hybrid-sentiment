"""Post-holdout baseline item 6: one comparison table of every model -> results/baselines/baselines_table.csv
and the table body for results/BASELINES.md (printed as Markdown; the bullets are written by hand).

Classification metrics are pooled per period. Ours: results/metrics_*.csv (2018-22) and results/final_2023/ (2023).
Sharpe / max drawdown: 5-day rebalanced decile long-short, net of 10 bps/side (LI_W: weekly rebalanced).
Regression rows: MAE and RMSE of the predicted close ($), R2 of the predicted return, directional accuracy.
"""
import pandas as pd

import bl_common as bc
from config import RESULTS

OURS = ["M0", "M1", "M2", "M3", "PLACEBO", "LGBM", "LSTM", "M4", "LGBM_M4", "M2_rel", "M3_rel", "PLACEBO_rel",
        "M2_irr", "M3_irr", "PLACEBO_irr"]


def ours_metrics():
    rows = []
    for period, base in [("2018-22", RESULTS), ("2023", RESULTS / "final_2023")]:
        for g in bc.GROUPS:
            m = pd.read_csv(base / f"metrics_{g}.csv")
            m = m.loc[m["fold"].astype(str) == "pooled"]
            rows.append(m.assign(period=period, group=g)[["period", "group", "model", "accuracy", "auc", "logloss"]])
    return pd.concat(rows)


def build():
    cls = pd.concat([ours_metrics().assign(family="ours"),
                     pd.read_csv(bc.BL / "dong_metrics.csv").assign(family="Dong (2024)"),
                     pd.read_csv(bc.BL / "li_metrics.csv").assign(family="Li (2025)")])
    cls = cls.loc[~((cls["family"] != "ours") & cls["model"].isin(OURS))]      # ours appear once
    prof = pd.concat([pd.read_csv(bc.BL / f) for f in ["profit_full.csv", "profit_li7.csv", "dong_profit.csv",
                                                      "li_profit.csv", "regression_profit.csv"]])
    prof = prof.loc[prof["strategy"].isin(["decile_ls_hold5", "decile_ls_weekly"]) & (prof["returns"] == "net_10bps")]
    prof = prof.drop_duplicates(["period", "group", "model"])[["period", "group", "model", "sharpe", "max_drawdown"]]
    reg = pd.read_csv(bc.BL / "regression_metrics.csv").assign(family="regression")
    reg = reg.rename(columns={"dir_acc": "accuracy"})[["period", "group", "model", "family", "accuracy", "mae_close",
                                                        "rmse_close", "r2_ret"]]
    t = pd.concat([cls, reg]).merge(prof, on=["period", "group", "model"], how="left")
    order = {m: i for i, m in enumerate(t["model"].drop_duplicates())}
    t = t.sort_values(["period", "group", "family"], key=lambda s: s.map(order) if s.name == "model" else s)
    t = t.assign(o=t["model"].map(order)).sort_values(["period", "group", "o"]).drop(columns="o")
    return t[["period", "group", "family", "model", "accuracy", "auc", "logloss", "sharpe", "max_drawdown", "mae_close",
              "rmse_close", "r2_ret"]].reset_index(drop=True)


def markdown(t):
    """One table: rows = model, column blocks = (period, group)."""
    cols = ["accuracy", "auc", "logloss", "sharpe", "max_drawdown"]
    short = {"accuracy": "Acc", "auc": "AUC", "logloss": "LogL", "sharpe": "Sh5n", "max_drawdown": "MDD"}
    w = t.pivot_table(index=["family", "model"], columns=["period", "group"], values=cols + ["mae_close", "rmse_close",
                                                                                          "r2_ret"], aggfunc="first")
    models = t.drop_duplicates("model")[["family", "model"]].values.tolist()
    blocks = [(p, g) for p in ["2018-22", "2023"] for g in ["full", "li7"]]
    head = ["Model", "Family"] + [f"{short[c]} {p} {'Full' if g == 'full' else 'Li7'}" for p, g in blocks for c in cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    fmt = {"accuracy": "{:.4f}", "auc": "{:.4f}", "logloss": "{:.4f}", "sharpe": "{:.2f}", "max_drawdown": "{:.0%}"}
    for fam, m in models:
        cells = [m, fam]
        for p, g in blocks:
            for c in cols:
                v = w.loc[(fam, m), (c, p, g)] if (c, p, g) in w.columns else float("nan")
                cells.append("" if pd.isna(v) else fmt[c].format(v))
        lines.append("| " + " | ".join(cells) + " |")
    reg_lines = ["| Model | " + " | ".join(f"{x} {p} {'Full' if g == 'full' else 'Li7'}" for p, g in blocks
                                          for x in ["MAE $", "RMSE $", "R2 ret", "DirAcc"]) + " |",
                 "|" + "---|" * 17]
    for fam, m in models:
        if fam != "regression":
            continue
        cells = [m]
        for p, g in blocks:
            for c, f in [("mae_close", "{:.4f}"), ("rmse_close", "{:.4f}"), ("r2_ret", "{:.5f}"), ("accuracy", "{:.4f}")]:
                v = w.loc[(fam, m), (c, p, g)]
                cells.append("" if pd.isna(v) else f.format(v))
        reg_lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines), "\n".join(reg_lines)


def main():
    t = build()
    bc.save(t, "baselines_table")
    a, b = markdown(t)
    print(a, "\n\n", b)


if __name__ == "__main__":
    main()
