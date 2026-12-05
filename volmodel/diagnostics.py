"""Descriptive statistics and specification tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller


def ljung_box(x: pd.Series, lag: int, model_df: int = 0) -> tuple[float, float]:
    """Ljung-Box Q(lag) and p-value; ``model_df`` reduces the chi-square df.

    For squared standardised residuals of a GARCH model, set ``model_df`` to the
    number of estimated dynamic parameters (Li and Mak, 1994).
    """
    res = acorr_ljungbox(np.asarray(x, dtype=float), lags=[lag], model_df=model_df)
    return float(res["lb_stat"].iloc[0]), float(res["lb_pvalue"].iloc[0])


def describe(x: pd.Series, lb_lag: int = 10, arch_lag: int = 12) -> dict:
    """Summary statistics plus the standard pre-estimation tests."""
    x = pd.Series(x, dtype=float).dropna()
    jb = stats.jarque_bera(x)
    lb_r = ljung_box(x, lb_lag)
    lb_r2 = ljung_box(x ** 2, lb_lag)
    lm = het_arch(x, nlags=arch_lag)
    adf = adfuller(x, autolag="AIC")
    return {
        "N": len(x), "Mean": x.mean(), "SD": x.std(), "Min": x.min(), "Max": x.max(),
        "Skewness": stats.skew(x), "Excess kurtosis": stats.kurtosis(x),
        "JB": jb.statistic, "JB p": jb.pvalue,
        "LB r": lb_r[0], "LB r p": lb_r[1],
        "LB r2": lb_r2[0], "LB r2 p": lb_r2[1],
        "ARCH-LM": lm[0], "ARCH-LM p": lm[1],
        "ADF": adf[0], "ADF p": adf[1],
    }


def sign_bias_test(z: pd.Series) -> dict:
    """Engle and Ng (1993) sign- and size-bias tests on standardised residuals.

    Regress z_t^2 on a constant, S-_{t-1}, S-_{t-1} z_{t-1} and S+_{t-1} z_{t-1},
    where S- (S+) indicates a negative (non-negative) lagged residual. The joint
    test is T R^2 ~ chi2(3); individual t-statistics use HC0 errors.
    """
    z = np.asarray(pd.Series(z).dropna(), dtype=float)
    y = z[1:] ** 2
    zl = z[:-1]
    neg = (zl < 0).astype(float)
    X = sm.add_constant(np.column_stack([neg, neg * zl, (1 - neg) * zl]))
    ols = sm.OLS(y, X).fit()
    robust = ols.get_robustcov_results(cov_type="HC0")
    joint = len(y) * ols.rsquared
    return {
        "sign_t": float(robust.tvalues[1]),
        "neg_size_t": float(robust.tvalues[2]),
        "pos_size_t": float(robust.tvalues[3]),
        "joint": float(joint),
        "joint_p": float(stats.chi2.sf(joint, 3)),
    }


def acf(x: pd.Series, nlags: int) -> np.ndarray:
    """Sample autocorrelations 1..nlags."""
    from statsmodels.tsa.stattools import acf as _acf

    return _acf(np.asarray(x, dtype=float), nlags=nlags, fft=True)[1:]
