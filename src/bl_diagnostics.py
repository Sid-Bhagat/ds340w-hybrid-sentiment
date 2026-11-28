"""Post-holdout baseline item 1: diagnostics from the existing predictions (no refit).

ROC curves (pooled 2018-22 and 2023; Full and Li-7) -> results/figures/roc_<group>_<period>.png
Precision, recall, F1 and confusion matrix at 0.5 -> results/classification_<group>.csv
Run with FINAL=1 (reads the 2023 fold).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve  # noqa: E402

import bl_common as bc  # noqa: E402
from config import RESULTS  # noqa: E402
from figures import COLORS, MUTED, save as save_fig  # noqa: E402


def models_in(p):
    return [c[2:] for c in p.columns if c.startswith("p_") and c != "p_high"]


def classification(p):
    rows = []
    for period, d in p.groupby("period"):
        for m in models_in(p):
            q = d.dropna(subset=["p_" + m])
            if q.empty:
                continue
            yhat = (q["p_" + m] > 0.5).astype(int)
            pr, rc, f1, _ = precision_recall_fscore_support(q["y"], yhat, average="binary", zero_division=0)
            tn, fp, fn, tp = confusion_matrix(q["y"], yhat, labels=[0, 1]).ravel()
            rows.append({"period": period, "model": m, "n": len(q), "precision": pr, "recall": rc, "f1": f1,
                         "tn": tn, "fp": fp, "fn": fn, "tp": tp, "share_pred_1": yhat.mean(),
                         "accuracy": (yhat == q["y"]).mean(), "auc": roc_auc_score(q["y"], q["p_" + m])})
    return pd.DataFrame(rows)


def roc_figure(d, title, name):
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--", label="chance")
    for m, col in COLORS.items():          # main models in their fixed palette slots; variants: tables only
        q = d.dropna(subset=["p_" + m])
        fpr, tpr, _ = roc_curve(q["y"], q["p_" + m])
        ax.plot(fpr, tpr, color=col, lw=1.2, label=f"{m} (AUC {roc_auc_score(q['y'], q['p_' + m]):.3f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title, fontsize=8)
    ax.set_aspect("equal")
    ax.legend(fontsize=6, loc="lower right")
    save_fig(fig, name)


def main():
    p = bc.our_preds()
    for g in bc.GROUPS:
        sub = bc.group(p, g)
        cl = classification(sub)
        bc.save(cl, f"classification_{g}", out=RESULTS)
        for period, d in sub.groupby("period"):
            label = {"full": "Full universe", "li7": "Li-7"}[g]
            roc_figure(d, f"ROC, {label}, {period} test days", f"roc_{g}_{period.replace('-', '_20')}")
        print(g, "\n", cl[["period", "model", "precision", "recall", "f1", "accuracy", "auc"]].round(4).to_string(),
              flush=True)


if __name__ == "__main__":
    main()
