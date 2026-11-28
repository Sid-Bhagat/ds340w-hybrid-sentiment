"""Post-holdout baselines: sequence nets with the LSTM training protocol of lstm.py (unchanged there).

Protocol (as lstm.py): per fold, models.prep fit on the training fold and applied to all rows dated before
the end of the test year; windows of SEQ rows of the same ticker ending at day t; fit = training rows whose
target date is before the cut, cut = date at 80% of the training dates; validation = training rows dated on or
after the cut; AdamW lr 1e-3 wd 1e-4, batch 4096, max 15 epochs, patience 3 (min delta 1e-5), best-val
weights; seed SEED + year. Tasks: "clf" (BCE on y, output probability) or "reg" (MSE on ret_next).
Architectures (Dong et al. 2024 baselines + our LSTM): RNN, GRU, LSTM, CNN (1D), TRANSFORMER (4 layers).
"""
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import bl_common as bc
from config import SEED
from folds import split
from models import prep

SEQ = 20
BATCH = 4096
MAX_EPOCHS = 15
PATIENCE = 3
HIDDEN = 32


class Recurrent(nn.Module):
    def __init__(self, n_in, cell):
        super().__init__()
        self.rnn = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM}[cell](n_in, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.head(h[:, -1]).squeeze(-1)


class CNN(nn.Module):
    """Two 1D conv layers (kernel 3, 32 channels) + global average pooling over the window."""
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(n_in, HIDDEN, 3, padding=1), nn.ReLU(),
                                 nn.Conv1d(HIDDEN, HIDDEN, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        return self.head(self.net(x.transpose(1, 2)).squeeze(-1)).squeeze(-1)


class Transformer(nn.Module):
    """Vanilla encoder: linear embedding + learned positions, 4 layers, 4 heads, ff 64, dropout 0.1, last token."""
    def __init__(self, n_in, seq):
        super().__init__()
        self.emb = nn.Linear(n_in, HIDDEN)
        self.pos = nn.Parameter(torch.zeros(1, seq, HIDDEN))
        layer = nn.TransformerEncoderLayer(HIDDEN, 4, dim_feedforward=64, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=4, enable_nested_tensor=False)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        return self.head(self.enc(self.emb(x) + self.pos)[:, -1]).squeeze(-1)


def make_net(arch, n_in, seq):
    if arch in ("RNN", "GRU", "LSTM"):
        return Recurrent(n_in, arch)
    return CNN(n_in) if arch == "CNN" else Transformer(n_in, seq)


def windows(X, ends, seq):
    idx = ends[:, None] - torch.arange(seq - 1, -1, -1, device=X.device)[None, :]
    return X[idx]


def run_epoch(net, X, y, ends, lossf, seq, opt=None):
    total, n = 0.0, 0
    order = ends[torch.randperm(len(ends), device=ends.device)] if opt else ends
    for i in range(0, len(order), BATCH):
        e = order[i:i + BATCH]
        with torch.set_grad_enabled(opt is not None):
            loss = lossf(net(windows(X, e, seq)), y[e])
        if opt:
            opt.zero_grad()
            loss.backward()
            opt.step()
        total += loss.item()
        n += len(e)
    return total / n


@torch.no_grad()
def predict(net, X, ends, seq, task):
    net.eval()
    out = torch.cat([net(windows(X, ends[i:i + BATCH], seq)) for i in range(0, len(ends), BATCH)])
    return (torch.sigmoid(out) if task == "clf" else out).cpu().numpy()


def fit_predict(arch, X, y, fit, val, test, task, seed, seq=SEQ, log=""):
    """X (N,F) float32, y (N,), boolean masks of window-end rows. Returns test predictions."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"
    X = torch.tensor(X, device=dev)
    y = torch.tensor(y, device=dev)
    e_fit, e_val, e_te = (torch.tensor(np.flatnonzero(m), device=dev) for m in (fit, val, test))
    lossf = nn.BCEWithLogitsLoss(reduction="sum") if task == "clf" else nn.MSELoss(reduction="sum")
    net = make_net(arch, X.shape[1], seq).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, bad, t0 = np.inf, None, 0, time.time()
    for ep in range(MAX_EPOCHS):
        net.train()
        tl = run_epoch(net, X, y, e_fit, lossf, seq, opt)
        net.eval()
        vl = run_epoch(net, X, y, e_val, lossf, seq)
        if vl < best - 1e-5 * (1 if task == "clf" else 1e-3):   # reg: MSE of daily returns is ~4e-4
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        print(f"{log} ep{ep} train {tl:.6g} val {vl:.6g} ({time.time() - t0:.0f}s)", flush=True)
        if bad >= PATIENCE:
            break
    net.load_state_dict(best_state)
    return predict(net, X, e_te, seq, task), best


def panel_fold(year, feats, task, arch):
    """Our panel, one fold: same data/prep/masks as lstm.py. Returns DataFrame (date, ticker, fold, pred)."""
    panel, reg = bc.fold_panel(year)
    tr, _ = split(panel, year)
    hist = panel.loc[panel["date"] < pd.Timestamp(f"{year + 1}-01-01")]
    tr, hist = tr.merge(reg, on="date"), hist.merge(reg, on="date")
    _, hist = prep(tr, hist)
    hist = hist.sort_values(["ticker", "date"]).reset_index(drop=True)
    ok = hist.groupby("ticker").cumcount().to_numpy() >= SEQ - 1
    start = pd.Timestamp(f"{year}-01-01")
    is_tr = ok & (hist["date"] < start).to_numpy() & (hist["next_date"] < start).to_numpy()
    is_te = ok & (hist["date"] >= start).to_numpy()
    tr_dates = np.sort(hist.loc[is_tr, "date"].unique())
    cut = tr_dates[int(0.8 * len(tr_dates))]
    fit = is_tr & (hist["next_date"] < cut).to_numpy()
    val = is_tr & (hist["date"] >= cut).to_numpy()
    target = "y" if task == "clf" else "ret_next"
    p, best = fit_predict(arch, hist[feats].to_numpy(np.float32), hist[target].to_numpy(np.float32), fit, val, is_te,
                          task, SEED + year, log=f"{arch}-{task} {year}")
    r = hist.loc[is_te, ["date", "ticker"]].copy()
    r["fold"], r["pred"] = year, p
    print(f"{arch}-{task} {year}: fit {fit.sum()} val {val.sum()} test {is_te.sum()} best val {best:.6g}", flush=True)
    return r
