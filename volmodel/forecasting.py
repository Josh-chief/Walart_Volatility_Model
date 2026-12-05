"""One-day-ahead variance and Value-at-Risk forecasts.

Every forecast for day t uses information up to the close of day t-1 only.
Variances are in squared percent; VaR is a (negative) percent return quantile.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .models import fit

VAR_LEVELS = (0.01, 0.05)


def _std_t_ppf(q: float, nu: float) -> float:
    """Quantile of a Student-t rescaled to unit variance."""
    return float(stats.t.ppf(q, nu) * np.sqrt((nu - 2) / nu))


def ewma(r: pd.Series, dates: pd.DatetimeIndex, lam: float = 0.94,
         init: int = 30) -> pd.DataFrame:
    """RiskMetrics EWMA variance with normal VaR (J.P. Morgan/Reuters, 1996)."""
    x = r.values
    s2 = np.empty(len(x))
    s2[0] = x[:init].var()
    for t in range(1, len(x)):
        s2[t] = lam * s2[t - 1] + (1 - lam) * x[t - 1] ** 2
    var = pd.Series(s2, index=r.index).reindex(dates)
    out = pd.DataFrame({"var": var})
    for q in VAR_LEVELS:
        out[f"VaR{q}"] = stats.norm.ppf(q) * np.sqrt(var)
    return out


def garch(r: pd.Series, dates: pd.DatetimeIndex, spec: str) -> pd.DataFrame:
    """Expanding-window GARCH-family forecasts, re-estimated every day."""
    rows, start = [], None
    for d in dates:
        res = fit(r[r.index < d], spec, mean="Zero", starting_values=start)
        start = res.params.values
        v = float(res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
        row = {"date": d, "var": v}
        for q in VAR_LEVELS:
            zq = _std_t_ppf(q, res.params["nu"]) if "nu" in res.params else stats.norm.ppf(q)
            row[f"VaR{q}"] = zq * np.sqrt(v)
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def har_design(rv: pd.Series, log: bool) -> pd.DataFrame:
    """Corsi (2009) regressors: lagged daily, weekly (5) and monthly (22) RV."""
    d = rv.shift(1)
    w = rv.rolling(5).mean().shift(1)
    m = rv.rolling(22).mean().shift(1)
    X = pd.concat({"d": d, "w": w, "m": m}, axis=1)
    y = rv.copy()
    if log:
        X, y = np.log(X), np.log(y)
    X.insert(0, "const", 1.0)
    return pd.concat([y.rename("y"), X], axis=1)


def har(rv: pd.Series, r: pd.Series, dates: pd.DatetimeIndex, log: bool) -> pd.DataFrame:
    """Expanding-window HAR-RV (levels) or log-HAR-RV forecasts.

    VaR uses filtered historical simulation: the empirical quantile of in-sample
    returns standardised by the model's fitted volatility.
    """
    D = har_design(rv, log).dropna()
    cols = ["const", "d", "w", "m"]
    rows = []
    for d in dates:
        train = D[D.index < d]
        beta, *_ = np.linalg.lstsq(train[cols].values, train["y"].values, rcond=None)
        fitted = train[cols].values @ beta
        resid = train["y"].values - fitted
        f = float(D.loc[d, cols].values @ beta)
        if log:
            s2 = resid.var(ddof=len(cols))
            v, fitted_var = np.exp(f + s2 / 2), np.exp(fitted + s2 / 2)
        else:
            floor = train["y"].min()  # level HAR can predict negative variance
            v, fitted_var = max(f, floor), np.maximum(fitted, floor)
        z = r.reindex(train.index).values / np.sqrt(fitted_var)
        row = {"date": d, "var": v}
        for q in VAR_LEVELS:
            row[f"VaR{q}"] = float(np.quantile(z, q)) * np.sqrt(v)
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")
