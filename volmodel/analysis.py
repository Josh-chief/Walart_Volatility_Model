"""End-to-end analysis. Returns every number the paper reports in one object."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from arch import arch_model

from . import data, diagnostics, evaluation, forecasting, models

OOS_START = "2025-08-01"
BENCHMARK = "GARCH-t"
FORECAST_MODELS = ["EWMA", "GARCH-t", "GJR-t", "HAR-RV", "Log-HAR-RV"]


@dataclass
class Results:
    bars: pd.DataFrame
    overnight: pd.Series
    realized: pd.DataFrame
    r_daily: pd.Series
    diurnal: pd.Series
    descriptives: pd.DataFrame
    diurnal_table: pd.DataFrame
    original_replication: dict
    hourly_fits: dict
    hourly_table: pd.DataFrame
    daily_table: pd.DataFrame
    forecasts: dict
    oos: pd.DataFrame
    loss_table: pd.DataFrame
    var_table: pd.DataFrame
    daily_end: pd.Timestamp = None
    numbers: dict = field(default_factory=dict)


def replicate_original(raw_pct: pd.Series) -> dict:
    """Re-run the original specification on decimal returns, warnings captured."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = arch_model(raw_pct / 100, vol="GARCH", p=1, q=1, mean="Zero",
                         dist="normal").fit(disp="off")
    return {"params": res.params, "warnings": [type(w.message).__name__ for w in caught],
            "flag": res.convergence_flag}


def run(hourly_path, daily_path, mcs_reps: int = 10000) -> Results:
    h = data.load_hourly(hourly_path)
    bars, overnight = data.hourly_returns(h)
    s = data.diurnal_factor(bars)
    bars["x"] = bars["intra"] / s.reindex(bars["slot"]).values
    realized = data.daily_realized(bars, overnight)
    r_daily = data.load_daily(daily_path)
    r_daily_window = r_daily.reindex(realized.index).dropna()

    # ---- Table 1: descriptive statistics --------------------------------
    descriptives = pd.DataFrame({
        "Hourly, close-to-close": diagnostics.describe(bars["raw"]),
        "Hourly, intraday": diagnostics.describe(bars["intra"]),
        "Hourly, deseasonalised": diagnostics.describe(bars["x"]),
        "Overnight": diagnostics.describe(overnight),
        "Daily, sample year": diagnostics.describe(r_daily_window),
        "Daily, 2015-2026": diagnostics.describe(r_daily),
    })

    # ---- Intraday periodicity -------------------------------------------
    g = bars.groupby("slot")["intra"]
    diurnal_table = pd.DataFrame({"n": g.size(), "sd": g.std(), "factor": s})
    diurnal_table.loc["Overnight"] = [len(overnight), overnight.std(), np.nan]

    # ---- Hourly models ---------------------------------------------------
    original = replicate_original(bars["raw"])
    hourly_fits = {
        "Close-to-close, GARCH-N": models.fit(bars["raw"], "GARCH-N"),
        "Deseasonalised, GARCH-N": models.fit(bars["x"], "GARCH-N"),
        "Deseasonalised, GARCH-t": models.fit(bars["x"], "GARCH-t"),
        "Deseasonalised, GJR-t": models.fit(bars["x"], "GJR-t"),
    }
    hourly_y = {"Close-to-close, GARCH-N": bars["raw"]}
    hourly_table = pd.DataFrame({k: models.summarize(v) for k, v in hourly_fits.items()})
    hourly_table.loc["multistart_gap"] = [
        models.multistart_gap(hourly_y.get(k, bars["x"]), k.split(", ")[1], v)
        for k, v in hourly_fits.items()]

    # ---- Daily models, long sample (estimated up to the forecast origin) --
    r_est = r_daily[r_daily.index < OOS_START]
    daily_fits = {k: models.fit(r_est, k) for k in ("GARCH-N", "GARCH-t", "GJR-t")}
    daily_table = pd.DataFrame({k: models.summarize(v) for k, v in daily_fits.items()})
    daily_table.loc["multistart_gap"] = [models.multistart_gap(r_est, k, v)
                                         for k, v in daily_fits.items()]

    # ---- Out-of-sample forecasts ----------------------------------------
    dates = realized.index[(realized.index >= OOS_START)].intersection(r_daily.index)
    forecasts = {
        "EWMA": forecasting.ewma(r_daily, dates),
        "GARCH-t": forecasting.garch(r_daily, dates, "GARCH-t"),
        "GJR-t": forecasting.garch(r_daily, dates, "GJR-t"),
        "HAR-RV": forecasting.har(realized["rv"], r_daily, dates, log=False),
        "Log-HAR-RV": forecasting.har(realized["rv"], r_daily, dates, log=True),
    }
    oos = pd.DataFrame({"r": r_daily.reindex(dates), "rv": realized["rv"].reindex(dates)})
    oos["earnings"] = oos.index.isin(data.EARNINGS_DATES)
    for m, f in forecasts.items():
        oos[f"var_{m}"] = f["var"]
        for q in forecasting.VAR_LEVELS:
            oos[f"VaR{q}_{m}"] = f[f"VaR{q}"]

    # ---- Loss-based comparison ------------------------------------------
    proxy = oos["rv"].values
    L = {"MSE": pd.DataFrame({m: evaluation.mse(proxy, oos[f"var_{m}"].values)
                              for m in FORECAST_MODELS}, index=oos.index),
         "QLIKE": pd.DataFrame({m: evaluation.qlike(proxy, oos[f"var_{m}"].values)
                                for m in FORECAST_MODELS}, index=oos.index)}
    mcs = {k: evaluation.model_confidence_set(v, reps=mcs_reps) for k, v in L.items()}
    rows = {}
    for m in FORECAST_MODELS:
        row = {}
        for k in ("MSE", "QLIKE"):
            row[k] = L[k][m].mean()
            row[f"{k} rel"] = L[k][m].mean() / L[k][BENCHMARK].mean()
            if m != BENCHMARK:
                dm = evaluation.diebold_mariano(L[k][BENCHMARK].values, L[k][m].values)
                row[f"{k} DM"], row[f"{k} DM p"] = dm["stat"], dm["p"]
            row[f"{k} MCS p"] = mcs[k][m]
        ex = ~oos["earnings"].values
        row["QLIKE ex-earn"] = L["QLIKE"][m].values[ex].mean()
        row["QLIKE ex-earn rel"] = row["QLIKE ex-earn"] / L["QLIKE"][BENCHMARK].values[ex].mean()
        rows[m] = row
    loss_table = pd.DataFrame(rows).T

    # ---- VaR backtests ---------------------------------------------------
    vrows = []
    for m in FORECAST_MODELS:
        for q in forecasting.VAR_LEVELS:
            bt = evaluation.var_backtest(oos["r"].values, oos[f"VaR{q}_{m}"].values, q)
            vrows.append({"model": m, "level": q, **bt})
    var_table = pd.DataFrame(vrows)

    res = Results(bars, overnight, realized, r_daily, s, descriptives, diurnal_table,
                  original, hourly_fits, hourly_table, daily_table, forecasts, oos,
                  loss_table, var_table)
    res.daily_end = r_est.index[-1]
    res.numbers = _headline_numbers(res)
    return res


def _headline_numbers(r: Results) -> dict:
    """Scalars quoted in the text of the paper."""
    b, rz = r.bars, r.realized
    first_slot = r.diurnal_table.loc["09:30", "sd"]
    mid = r.diurnal_table.drop(["09:30", "Overnight"])["sd"]
    raw_first = b.loc[b["first"], "raw"]
    earn = rz.index.isin(data.EARNINGS_DATES)
    acf_raw = diagnostics.acf(b["raw"] ** 2, 35)
    acf_x = diagnostics.acf(b["x"] ** 2, 35)
    x2 = b["x"] ** 2
    acf_xw = diagnostics.acf(x2.clip(upper=x2.quantile(0.99)), 35)
    top = x2[x2 > x2.quantile(0.99)]
    acf_z = diagnostics.acf(r.hourly_fits["Deseasonalised, GJR-t"].std_resid ** 2, 35)
    return {
        "n_hourly": len(b), "n_days": len(rz), "n_daily_long": len(r.r_daily),
        "n_oos": len(r.oos), "oos_start": r.oos.index[0], "oos_end": r.oos.index[-1],
        "share_overnight_rv": float((rz["overnight"] ** 2).sum() / rz["rv"].sum()),
        "var_ratio_first_bar": float(raw_first.var() / b.loc[~b["first"], "raw"].var()),
        "sd_first_slot": float(first_slot), "sd_mid_min": float(mid.min()),
        "sd_mid_max": float(mid.max()), "sd_overnight": float(r.overnight.std()),
        "share_earnings_rv": float(rz.loc[earn, "rv"].sum() / rz["rv"].sum()),
        "n_earnings": int(earn.sum()),
        "acf_raw_lag7": float(acf_raw[6]), "acf_raw_lag1": float(acf_raw[0]),
        "acf_x_lag7": float(acf_x[6]), "acf_x_lag1": float(acf_x[0]),
        "acf_raw_daily_lags_mean": float(np.mean(acf_raw[[6, 13, 20, 27, 34]])),
        "acf_x_daily_lags_mean": float(np.mean(acf_x[[6, 13, 20, 27, 34]])),
        "acf_xw_lag1": float(acf_xw[0]), "acf_xw_lag7": float(acf_xw[6]),
        "acf_xw_lag6": float(acf_xw[5]), "acf_xw_lag8": float(acf_xw[7]),
        "acf_z_maxabs": float(np.abs(acf_z).max()),
        "n_top_outliers": int(len(top)),
        "n_top_outliers_apr2025": int((top.index.strftime("%Y-%m") == "2025-04").sum()),
        "hourly_ss_share_firstbar": float((raw_first ** 2).sum() / (b["raw"] ** 2).sum()),
        "corr_r_hourly_vs_official": float(rz["r_cc"].corr(r.r_daily.reindex(rz.index))),
    }
