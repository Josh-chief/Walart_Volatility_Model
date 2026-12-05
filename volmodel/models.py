"""GARCH-family estimation with explicit convergence checks."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from arch.utility.exceptions import ConvergenceWarning

from .diagnostics import ljung_box, sign_bias_test

SPECS: dict[str, dict] = {
    "GARCH-N": dict(vol="GARCH", p=1, o=0, q=1, dist="normal"),
    "GARCH-t": dict(vol="GARCH", p=1, o=0, q=1, dist="t"),
    "GJR-N": dict(vol="GARCH", p=1, o=1, q=1, dist="normal"),
    "GJR-t": dict(vol="GARCH", p=1, o=1, q=1, dist="t"),
}


class EstimationError(RuntimeError):
    """Raised when the optimiser fails or the data are badly scaled."""


VARIANCE_RANGE = (1e-2, 1e4)


def fit(y: pd.Series, spec: str, mean: str = "Zero", starting_values=None):
    """Fit one specification and refuse to return a suspect result.

    Two failure modes are ruled out. (i) Bad scaling: on decimal returns
    (variance ~1e-5) the optimiser stops at its starting values yet reports
    success, which is what happened in the original version of this project;
    the data are therefore required to be in percent. (ii) Non-convergence:
    convergence warnings are errors and the optimiser's exit flag is checked.
    """
    v = float(np.var(y))
    if not VARIANCE_RANGE[0] <= v <= VARIANCE_RANGE[1]:
        raise EstimationError(f"{spec}: sample variance {v:.3g} outside {VARIANCE_RANGE};"
                              " express returns in percent")
    am = arch_model(y, mean=mean, rescale=False, **SPECS[spec])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            res = am.fit(disp="off", starting_values=starting_values,
                         options={"maxiter": 2000})
        except ConvergenceWarning as exc:
            raise EstimationError(f"{spec}: {exc}") from exc
    if res.convergence_flag != 0:
        raise EstimationError(f"{spec}: {res.optimization_result.message}")
    return res


def multistart_gap(y: pd.Series, spec: str, res, seed: int = 0, n: int = 5) -> float:
    """Largest log-likelihood improvement found by refitting from random starts.

    A value near zero (or negative) indicates that ``res`` is the global maximum
    among the starts tried.
    """
    rng = np.random.default_rng(seed)
    best = -np.inf
    for _ in range(n):
        sv = res.params.values.copy()
        names = list(res.params.index)
        for i, k in enumerate(names):
            if k == "omega":
                sv[i] = np.var(y) * rng.uniform(0.01, 0.2)
            elif k == "alpha[1]":
                sv[i] = rng.uniform(0.02, 0.2)
            elif k == "gamma[1]":
                sv[i] = rng.uniform(0.0, 0.1)
            elif k == "beta[1]":
                sv[i] = rng.uniform(0.5, 0.9)
            elif k == "nu":
                sv[i] = rng.uniform(4, 12)
        try:
            best = max(best, fit(y, spec, starting_values=sv).loglikelihood)
        except EstimationError:
            continue
    return float(best - res.loglikelihood)


def persistence(params: pd.Series) -> float:
    """alpha + beta + gamma/2 (the gamma/2 term assumes a symmetric distribution)."""
    return float(params.get("alpha[1]", 0) + params.get("beta[1]", 0)
                 + 0.5 * params.get("gamma[1]", 0))


def half_life(pers: float) -> float:
    """Periods for a variance shock to halve: ln(0.5) / ln(persistence)."""
    return float(np.log(0.5) / np.log(pers)) if 0 < pers < 1 else np.inf


def summarize(res, lb_lag: int = 10) -> dict:
    """Estimates, robust standard errors and post-estimation diagnostics."""
    p, se = res.params, res.std_err
    pers = persistence(p)
    z = res.std_resid.dropna()
    n_dyn = sum(k in p.index for k in ("alpha[1]", "gamma[1]", "beta[1]"))
    lb_z = ljung_box(z, lb_lag)
    lb_z2 = ljung_box(z ** 2, lb_lag, model_df=n_dyn)
    sb = sign_bias_test(z)
    out = {f"{k}": float(v) for k, v in p.items()}
    out.update({f"se_{k}": float(v) for k, v in se.items()})
    out.update({
        "persistence": pers,
        "half_life": half_life(pers),
        "uncond_var": float(p["omega"] / (1 - pers)) if pers < 1 else np.inf,
        "loglik": float(res.loglikelihood), "aic": float(res.aic), "bic": float(res.bic),
        "nobs": int(res.nobs),
        "lb_z": lb_z[0], "lb_z_p": lb_z[1], "lb_z2": lb_z2[0], "lb_z2_p": lb_z2[1],
        "sb_joint": sb["joint"], "sb_joint_p": sb["joint_p"], "sb_sign_t": sb["sign_t"],
        "converged": res.convergence_flag == 0,
    })
    return out
