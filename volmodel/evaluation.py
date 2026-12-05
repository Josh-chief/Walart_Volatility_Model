"""Forecast evaluation: loss functions, Diebold-Mariano, MCS and VaR backtests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy


def mse(proxy: np.ndarray, h: np.ndarray) -> np.ndarray:
    return (proxy - h) ** 2


def qlike(proxy: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Patton (2011) QLIKE, normalised to zero at a perfect forecast."""
    ratio = proxy / h
    return ratio - np.log(ratio) - 1


def diebold_mariano(loss_bench: np.ndarray, loss_model: np.ndarray, h: int = 1) -> dict:
    """DM test with Newey-West variance and the Harvey et al. (1997) correction.

    d = loss_bench - loss_model, so a positive statistic means the model beats
    the benchmark. Two-sided p-value from Student-t with T-1 df.
    """
    d = np.asarray(loss_bench) - np.asarray(loss_model)
    T = len(d)
    lag = int(np.floor(4 * (T / 100) ** (2 / 9)))
    dc = d - d.mean()
    lrv = dc @ dc / T
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / T
    if lrv <= 0:  # identical or constant loss differences: test undefined
        return {"stat": float("nan"), "p": float("nan")}
    dm = d.mean() / np.sqrt(lrv / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = dm * hln
    return {"stat": float(stat), "p": float(2 * stats.t.sf(abs(stat), T - 1))}


def model_confidence_set(losses: pd.DataFrame, size: float = 0.10, reps: int = 10000,
                         block: int = 5, seed: int = 20260210) -> pd.Series:
    """MCS p-values (Hansen, Lunde and Nason, 2011), range statistic."""
    from arch.bootstrap import MCS

    mcs = MCS(losses, size=size, reps=reps, block_size=block, method="R",
              bootstrap="stationary", seed=seed)
    mcs.compute()
    return mcs.pvalues["Pvalue"].reindex(losses.columns)


def kupiec(hits: np.ndarray, p: float) -> tuple[float, float]:
    """Unconditional coverage LR test (Kupiec, 1995); chi2(1)."""
    hits = np.asarray(hits, dtype=int)
    T, x = len(hits), int(hits.sum())
    pi = x / T
    ll0 = xlogy(T - x, 1 - p) + xlogy(x, p)
    ll1 = xlogy(T - x, 1 - pi) + xlogy(x, pi)
    lr = -2 * (ll0 - ll1)
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen(hits: np.ndarray, p: float) -> dict:
    """Independence and conditional coverage LR tests (Christoffersen, 1998)."""
    hits = np.asarray(hits, dtype=int)
    prev, curr = hits[:-1], hits[1:]
    n00 = int(((prev == 0) & (curr == 0)).sum()); n01 = int(((prev == 0) & (curr == 1)).sum())
    n10 = int(((prev == 1) & (curr == 0)).sum()); n11 = int(((prev == 1) & (curr == 1)).sum())
    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll_r = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll_u = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    lr_ind = float(-2 * (ll_r - ll_u))
    lr_uc, _ = kupiec(hits, p)
    lr_cc = lr_uc + lr_ind
    return {"lr_ind": lr_ind, "p_ind": float(stats.chi2.sf(lr_ind, 1)),
            "lr_cc": lr_cc, "p_cc": float(stats.chi2.sf(lr_cc, 2))}


def var_backtest(r: np.ndarray, var: np.ndarray, p: float) -> dict:
    hits = (np.asarray(r) < np.asarray(var)).astype(int)
    lr_uc, p_uc = kupiec(hits, p)
    ch = christoffersen(hits, p)
    return {"hits": int(hits.sum()), "T": len(hits), "rate": float(hits.mean()),
            "p_uc": p_uc, "p_ind": ch["p_ind"], "p_cc": ch["p_cc"]}
