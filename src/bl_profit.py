"""Post-holdout baseline item 2: profit statistics for the existing predictions, plus benchmarks.

Strategies (each model; daily and 5-day rebalanced; gross and net of 10 bps per side on turnover):
  decile long-short (evaluate.portfolio, unchanged) on Full and Li-7, and Li-7 long-only top-1.
Benchmarks (no costs): SPY buy-and-hold, equal-weight universe (Full), equal-weight Li-7.
Stats per period (2018-22, 2023): annualised return (geometric), vol, Sharpe (no risk-free, as before),
max drawdown, hit rate, cumulative return, mean daily bps + NW t.
Portfolios are formed within each period, as in the reported results (5-day schedule starts on the
period's first test day).
Outputs: results/baselines/profit_<group>.csv, profit_daily_<group>.csv, figures/cumulative_benchmarks.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import bl_common as bc  # noqa: E402
from config import LI_STOCKS  # noqa: E402
from evaluate import COST, nw_mean, portfolio  # noqa: E402
from figures import COLORS, INK, MUTED, save as save_fig  # noqa: E402

CORE = ["M0", "M1", "M2", "M3", "PLACEBO", "LGBM", "LSTM", "M4"]


def stats(r, ppy=252):
    """ppy = periods per year (252 daily; 52 for the weekly Li model, where "days" counts weeks)."""
    r = r.dropna()
    wealth = (1 + r).cumprod()
    mean, t, _ = nw_mean(r)
    return {"days": len(r), "ann_return": wealth.iloc[-1] ** (ppy / len(r)) - 1, "ann_vol": r.std() * np.sqrt(ppy),
            "sharpe": mean / r.std() * np.sqrt(ppy) if r.std() > 0 else np.nan,
            "max_drawdown": (wealth / wealth.cummax() - 1).min(), "hit_rate": (r > 0).mean(),
            "cum_return": wealth.iloc[-1] - 1, "mean_daily_bps": 1e4 * mean, "nw_t": t}


def top1_long(p, m, hold=1):
    """Li-7 long-only: all capital in the Li-7 stock with the highest predicted score; same hold/cost rules."""
    q = p.loc[p["ticker"].isin(LI_STOCKS)].dropna(subset=["p_" + m])[["date", "ticker", "ret_next", "p_" + m]]
    q = q.assign(w=(q.groupby("date")["p_" + m].rank(ascending=False, method="first") == 1).astype(float))
    W = q.pivot_table(index="date", columns="ticker", values="w", fill_value=0.0).sort_index()
    if hold > 1:
        reb = np.arange(len(W)) % hold == 0
        W = W.where(pd.Series(reb, index=W.index), axis=0).ffill()
    R = q.pivot_table(index="date", columns="ticker", values="ret_next").reindex_like(W).fillna(0.0)
    gross = (W * R).sum(axis=1)
    to = W.diff().abs().sum(axis=1)
    to.iloc[0] = W.iloc[0].abs().sum()
    return gross, gross - COST * to, to


def benchmarks(p):
    """Daily returns (date t -> t+1) on the test dates of p."""
    mkt = (p["ret_next"] - p["excess_next"]).groupby(p["date"]).first()
    return {"SPY buy-and-hold": mkt, "EW Full": p.groupby("date")["ret_next"].mean(),
            "EW Li-7": p.loc[p["ticker"].isin(LI_STOCKS)].groupby("date")["ret_next"].mean()}


def strategy_table(p, models, groups=bc.GROUPS, top1=True):
    """Rows of stats + dict of daily return series {(period, group, strategy, model, kind): Series}."""
    rows, series = [], {}
    for period, d in p.groupby("period"):
        for g in groups:
            sub = bc.group(d, g)
            for m in models:
                if sub["p_" + m].notna().sum() == 0:
                    continue
                for hold in (1, 5):
                    gross, net, to = portfolio(sub, m, hold=hold)
                    for kind, s in [("gross", gross), ("net_10bps", net)]:
                        series[(period, g, f"decile_ls_hold{hold}", m, kind)] = s
                        rows.append({"period": period, "group": g, "strategy": f"decile_ls_hold{hold}",
                                     "model": m, "returns": kind, **stats(s), "mean_turnover": to.mean()})
                    if top1 and g == "li7":
                        gross, net, to = top1_long(sub, m, hold=hold)
                        for kind, s in [("gross", gross), ("net_10bps", net)]:
                            series[(period, g, f"li7_top1_long_hold{hold}", m, kind)] = s
                            rows.append({"period": period, "group": g, "strategy": f"li7_top1_long_hold{hold}",
                                         "model": m, "returns": kind, **stats(s), "mean_turnover": to.mean()})
    return pd.DataFrame(rows), series


def benchmark_table(p):
    rows, series = [], {}
    for period, d in p.groupby("period"):
        for name, s in benchmarks(d).items():
            series[(period, name)] = s
            rows.append({"period": period, "group": "li7" if "Li-7" in name else "full", "strategy": name,
                         "model": "benchmark", "returns": "gross", **stats(s), "mean_turnover": np.nan})
    return pd.DataFrame(rows), series


def chain(series, key_fn):
    return pd.concat([series[key_fn(per)] for per in bc.PERIODS]).sort_index()


def plot(series, bser, models):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    panels = [("full", "decile_ls_hold5", "Full: decile long-short, 5-day, net", "EW Full"),
              ("li7", "li7_top1_long_hold5", "Li-7: long-only top-1, 5-day, net", "EW Li-7")]
    for ax, (g, strat, title, ew) in zip(axes, panels):
        for m in models:
            s = chain(series, lambda per: (per, g, strat, m, "net_10bps"))
            ax.plot((1 + s).cumprod(), color=COLORS[m], lw=1.0, label=m)
        for name, style in [("SPY buy-and-hold", "-"), (ew, "--")]:
            s = chain(bser, lambda per: (per, name))
            ax.plot((1 + s).cumprod(), color=INK if style == "-" else MUTED, lw=1.4, ls=style,
                    label=name if style == "-" else "Equal-weight (panel's universe)")
        ax.axvline(pd.Timestamp("2023-01-01"), color=MUTED, lw=0.8, ls=":")
        ax.text(pd.Timestamp("2022-12-15"), 0.02, "2023 holdout \u2192", transform=ax.get_xaxis_transform(),
                fontsize=6, color=MUTED, ha="right")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=8)
        fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.25, 0.35, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10]))
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_ylabel("Growth of $1 (log scale)")
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6, loc="lower center", ncol=len(lab), bbox_to_anchor=(0.5, -0.06))
    fig.autofmt_xdate()
    save_fig(fig, "cumulative_benchmarks")


def main():
    p = bc.our_preds()
    models = [m for m in [c[2:] for c in p.columns if c.startswith("p_") and c != "p_high"]]
    tab, series = strategy_table(p, models)
    btab, bser = benchmark_table(p)
    out = pd.concat([tab, btab], ignore_index=True)
    for g in bc.GROUPS:
        bc.save(out.loc[out["group"] == g], f"profit_{g}")
        keys = sorted({k[2:] for k in series if k[1] == g})
        daily = pd.DataFrame({"|".join(k): chain(series, lambda per: (per, g) + k) for k in keys})
        for name in ["SPY buy-and-hold", "EW Full", "EW Li-7"]:
            daily[name] = chain(bser, lambda per: (per, name))
        bc.atomic_csv(daily, f"profit_daily_{g}")
    plot(series, bser, ["M0", "M2", "M3", "LGBM", "LSTM"])
    show = out.loc[(out["model"].isin(["M2", "M3", "LSTM", "benchmark"])) &
                   out["strategy"].isin(["decile_ls_hold5", "li7_top1_long_hold5", "SPY buy-and-hold", "EW Full",
                                         "EW Li-7"]) & out["returns"].isin(["net_10bps", "gross"])]
    print(show[["period", "group", "strategy", "model", "returns", "ann_return", "sharpe", "max_drawdown",
                "cum_return"]].round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
