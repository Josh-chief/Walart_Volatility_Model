"""Write LaTeX tables, figures and in-text number macros from a Results object.

Nothing in the paper is typed by hand: tables are \\input from results/tables and
every number quoted in the text is a macro defined in results/numbers.tex.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2  # noqa: E402

from . import data, diagnostics  # noqa: E402
from .analysis import BENCHMARK, FORECAST_MODELS, Results  # noqa: E402

# Validated categorical order (blue, orange, aqua) plus neutral inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
ANNUAL = 252


# --------------------------------------------------------------------------
# Number formatting
# --------------------------------------------------------------------------
def num(x: float, d: int = 3) -> str:
    """Number in math mode so negatives get a true minus sign."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if np.isinf(x):
        return r"$\infty$"
    return f"${x:,.{d}f}$".replace(",", "{,}")


def pval(p: float) -> str:
    if p is None or np.isnan(p):
        return ""
    return r"$<$0.001" if p < 0.0005 else f"{p:.3f}"


def stat_p(s: float, p: float, d: int = 2) -> str:
    return f"{num(s, d)} [{pval(p)}]"


def _table(path: Path, colspec: str, header: list[str], rows: list[list[str]],
           midrules: tuple[int, ...] = ()) -> None:
    lines = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", " & ".join(header) + r" \\",
             r"\midrule"]
    for i, row in enumerate(rows):
        if i in midrules:
            lines.append(r"\midrule")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def table_descriptives(r: Results, path: Path) -> None:
    D = r.descriptives
    header = [""] + [rf"\shortstack{{{c.replace(', ', r' \\ ')}}}" for c in D.columns]
    spec = [("$N$", "N", 0), ("Mean", "Mean", 3), ("Std.\\ dev.", "SD", 3),
            ("Minimum", "Min", 2), ("Maximum", "Max", 2), ("Skewness", "Skewness", 2),
            ("Excess kurtosis", "Excess kurtosis", 2)]
    rows = [[lab] + [num(D.loc[k, c], d) for c in D.columns] for lab, k, d in spec]
    tests = [("Jarque--Bera", "JB"), ("Ljung--Box $Q(10)$, $r$", "LB r"),
             ("Ljung--Box $Q(10)$, $r^2$", "LB r2"), ("ARCH-LM(12)", "ARCH-LM"),
             ("ADF", "ADF")]
    for lab, k in tests:
        rows.append([lab] + [num(D.loc[k, c], 1) for c in D.columns])
        rows.append([""] + [f"[{pval(D.loc[k + ' p', c])}]" for c in D.columns])
    _table(path, "l" + "r" * len(D.columns), header, rows, midrules=(len(spec),))


def _estimates_rows(T: pd.DataFrame, hl_unit: str) -> list[list[str]]:
    names = [(r"$\omega$", "omega"), (r"$\alpha$", "alpha[1]"), (r"$\gamma$", "gamma[1]"),
             (r"$\beta$", "beta[1]"), (r"$\nu$", "nu")]
    rows = []
    for lab, k in names:
        rows.append([lab] + [num(T.loc[k, c], 3) if k in T.index and pd.notna(T.loc[k, c])
                             else "" for c in T.columns])
        rows.append([""] + [f"({T.loc['se_' + k, c]:.3f})" if k in T.index and
                            pd.notna(T.loc[k, c]) else "" for c in T.columns])
    rows += [
        [r"Persistence $\alpha+\beta+\gamma/2$"] + [num(T.loc["persistence", c], 3) for c in T.columns],
        [f"Half-life ({hl_unit})"] + [num(T.loc["half_life", c], 1) for c in T.columns],
        ["Log-likelihood"] + [num(T.loc["loglik", c], 1) for c in T.columns],
        ["AIC"] + [num(T.loc["aic", c], 1) for c in T.columns],
        ["BIC"] + [num(T.loc["bic", c], 1) for c in T.columns],
        [r"Ljung--Box $Q(10)$, $z$"] + [stat_p(T.loc["lb_z", c], T.loc["lb_z_p", c]) for c in T.columns],
        [r"Li--Mak $Q(10)$, $z^2$"] + [stat_p(T.loc["lb_z2", c], T.loc["lb_z2_p", c]) for c in T.columns],
        ["Sign-bias, joint"] + [stat_p(T.loc["sb_joint", c], T.loc["sb_joint_p", c]) for c in T.columns],
    ]
    return rows


def table_hourly(r: Results, path: Path) -> None:
    T = r.hourly_table
    header = [""] + [rf"\shortstack{{({i}) {c.split(', ')[0]} \\ {c.split(', ')[1]}}}"
                     for i, c in enumerate(T.columns, 1)]
    _table(path, "l" + "c" * len(T.columns), header, _estimates_rows(T, "hours"),
           midrules=(10,))


def table_daily(r: Results, path: Path) -> None:
    T = r.daily_table
    _table(path, "l" + "c" * len(T.columns), [""] + list(T.columns),
           _estimates_rows(T, "days"), midrules=(10,))


def table_losses(r: Results, path: Path) -> None:
    L = r.loss_table
    header = ["Model", "MSE", "Ratio", "DM $p$", "MCS $p$", "QLIKE", "Ratio", "DM $p$",
              "MCS $p$", r"\shortstack{QLIKE ratio \\ ex-earnings}"]
    rows = []
    for m in FORECAST_MODELS:
        row = [m]
        for k in ("MSE", "QLIKE"):
            star = r"$^{\ast}$" if L.loc[m, f"{k} MCS p"] >= 0.10 else ""
            row += [num(L.loc[m, k], 3), num(L.loc[m, f"{k} rel"], 3),
                    "--" if m == BENCHMARK else pval(L.loc[m, f"{k} DM p"]),
                    pval(L.loc[m, f"{k} MCS p"]) + star]
        row.append(num(L.loc[m, "QLIKE ex-earn rel"], 3))
        rows.append(row)
    _table(path, "l" + "r" * 9, header, rows)


def table_var(r: Results, path: Path) -> None:
    V = r.var_table
    header = ["Model"] + ["Hits", "Rate", "$p_{uc}$", "$p_{ind}$", "$p_{cc}$"] * 2
    rows = []
    for m in FORECAST_MODELS:
        row = [m]
        for q in (0.01, 0.05):
            v = V[(V.model == m) & (V.level == q)].iloc[0]
            row += [str(int(v.hits)), f"{100 * v.rate:.1f}\\%", pval(v.p_uc), pval(v.p_ind),
                    pval(v.p_cc)]
        rows.append(row)
    lines_header = (r"& \multicolumn{5}{c}{1\% VaR} & \multicolumn{5}{c}{5\% VaR} \\"
                    "\n" r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}")
    _table(path, "l" + "r" * 10, header, rows)
    txt = path.read_text(encoding="utf-8").replace(r"\toprule", r"\toprule" + "\n" + lines_header, 1)
    path.write_text(txt, encoding="utf-8")


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.2, "legend.frameon": False, "savefig.bbox": "tight",
        "font.family": "serif",
    })


def _save(fig, outdir: Path, name: str) -> None:
    fig.savefig(outdir / f"{name}.pdf")
    fig.savefig(outdir / f"{name}.png", dpi=200)
    plt.close(fig)


def fig_diurnal(r: Results, outdir: Path) -> None:
    T = r.diurnal_table
    labels = ["Overnight"] + [s for s in T.index if s != "Overnight"]
    vals = [T.loc[s, "sd"] for s in labels]
    colors = [ORANGE] + [BLUE] * (len(labels) - 1)
    fig, ax = plt.subplots(figsize=(6, 2.8))
    bars = ax.bar(range(len(labels)), vals, color=colors, width=0.7, edgecolor="white",
                  linewidth=1.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center",
                va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(labels)), ["Overnight\ngap"] + [f"{s}" for s in labels[1:]])
    ax.set_ylabel("Std. dev. of return (%)")
    ax.set_xlabel("Bar start time (New York)")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE),
                       plt.Rectangle((0, 0), 1, 1, color=BLUE)],
              labels=["Previous close to open", "Intraday hourly bar"], loc="upper right")
    _save(fig, outdir, "fig1_diurnal")


def fig_acf(r: Results, outdir: Path, nlags: int = 35) -> None:
    b = r.bars
    x2 = b["x"] ** 2
    z = r.hourly_fits["Deseasonalised, GJR-t"].std_resid
    panels = [
        ("(a) Close-to-close $r_t^2$\n(original series)", b["raw"] ** 2),
        ("(b) Deseasonalised intraday $x_t^2$\n(winsorised at 99th pct.)",
         x2.clip(upper=x2.quantile(0.99))),
        ("(c) GJR-t standardised\nresiduals $z_t^2$", z ** 2),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    band = 1.96 / np.sqrt(len(b))
    lags = np.arange(1, nlags + 1)
    for ax, (title, s) in zip(axes, panels):
        a = diagnostics.acf(s, nlags)
        ax.axhspan(-band, band, color=GRID, zorder=0)
        ax.vlines(lags, 0, a, color=BLUE, linewidth=1.2)
        ax.plot(lags, a, "o", color=BLUE, markersize=2.5)
        for k in range(7, nlags + 1, 7):
            ax.axvline(k, color=NEUTRAL, linewidth=0.6, linestyle=":", zorder=0)
        ax.axhline(0, color=INK2, linewidth=0.6)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Lag (hourly bars)")
        ax.set_xticks(range(0, nlags + 1, 7))
    axes[0].set_ylabel("Autocorrelation")
    fig.tight_layout(w_pad=1.0)
    _save(fig, outdir, "fig2_acf")


def fig_hourly_vol(r: Results, outdir: Path) -> None:
    res = r.hourly_fits["Deseasonalised, GJR-t"]
    b = r.bars
    vol = res.conditional_volatility.values  # non-periodic component sqrt(h_t)
    x = np.arange(len(b))
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.plot(x, vol, color=BLUE, linewidth=0.8)
    dates = b["date"].values
    month_start = [i for i in range(len(b)) if i == 0 or
                   pd.Timestamp(dates[i]).month != pd.Timestamp(dates[i - 1]).month]
    ax.set_xticks(month_start, [pd.Timestamp(dates[i]).strftime("%b\n%Y") if
                                pd.Timestamp(dates[i]).month == 1 or i == 0 else
                                pd.Timestamp(dates[i]).strftime("%b") for i in month_start])
    top = np.nanmax(vol)
    for d in data.EARNINGS_DATES:
        idx = np.flatnonzero(b["date"].values == np.datetime64(d))
        if len(idx):
            ax.axvline(idx[0], color=ORANGE, linewidth=0.8, linestyle="--")
            ax.text(idx[0] + 6, top * 0.97, "Earnings", color=INK2, fontsize=7, va="top")
    ax.set_ylabel("Deseasonalised hourly\nvolatility (%)")
    ax.set_ylim(0, top * 1.02)
    ax.set_xlim(0, len(b))
    ax.grid(axis="x", visible=False)
    _save(fig, outdir, "fig3_hourly_vol")


def fig_forecasts(r: Results, outdir: Path) -> None:
    o = r.oos
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ann = lambda v: np.sqrt(ANNUAL * v)  # noqa: E731
    ax.plot(o.index, ann(o["rv"]), "o", color=NEUTRAL, markersize=2.5,
            label="Realised volatility (proxy)")
    ax.plot(o.index, ann(o[f"var_{BENCHMARK}"]), color=BLUE, label=f"{BENCHMARK} forecast")
    ax.plot(o.index, ann(o["var_HAR-RV"]), color=ORANGE, label="HAR-RV forecast")
    for d in data.EARNINGS_DATES:
        if o.index[0] <= d <= o.index[-1]:
            ax.axvline(d, color=INK2, linewidth=0.6, linestyle="--")
            ax.text(d, ax.get_ylim()[1] * 0.98, " Earnings", color=INK2, fontsize=7, va="top")
    ax.set_ylabel("Annualised volatility (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper right", ncol=3, bbox_to_anchor=(1, 1.13))
    _save(fig, outdir, "fig4_forecasts")


def fig_var(r: Results, outdir: Path, q: float = 0.05) -> None:
    o = r.oos
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.bar(o.index, o["r"], color=NEUTRAL, width=0.8, label="Daily return")
    for m, c, mk, dx in ((BENCHMARK, BLUE, "o", -1.5), ("HAR-RV", ORANGE, "v", 1.5)):
        v = o[f"VaR{q}_{m}"]
        ax.plot(o.index, v, color=c, label=f"{int(q * 100)}% VaR, {m}")
        hit = o["r"] < v
        ax.plot(o.index[hit] + pd.Timedelta(days=dx), o["r"][hit] - 0.4, mk, color=c,
                markersize=5.5, markeredgecolor="white", markeredgewidth=0.8,
                label=f"Violation, {m}")
    ax.axhline(0, color=INK2, linewidth=0.6)
    ax.set_ylabel("Return (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper right", ncol=3, bbox_to_anchor=(1, 1.22))
    _save(fig, outdir, "fig5_var")


# --------------------------------------------------------------------------
# In-text numbers
# --------------------------------------------------------------------------
def _date(d) -> str:
    d = pd.Timestamp(d)
    return f"{d.day} {d:%B %Y}"


def _macro(name: str, value: str) -> str:
    return rf"\newcommand{{\{name}}}{{{value}}}"


def numbers_tex(r: Results, path: Path) -> None:
    n, H, Dt, L, D = r.numbers, r.hourly_table, r.daily_table, r.loss_table, r.descriptives
    orig = r.original_replication
    hg = "Deseasonalised, GJR-t"
    ht = "Deseasonalised, GARCH-t"
    hn = "Deseasonalised, GARCH-N"
    hr = "Close-to-close, GARCH-N"
    pct = lambda x: f"{100 * x:.0f}\\%"  # noqa: E731
    f2 = lambda x: f"{x:.2f}"  # noqa: E731
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    V = r.var_table.set_index(["model", "level"])
    m = {
        "NHourly": f"{n['n_hourly']:,}", "NDays": str(n["n_days"]),
        "NDailyLong": f"{n['n_daily_long']:,}", "NOOS": str(n["n_oos"]),
        "OOSStart": _date(n["oos_start"]), "OOSEnd": _date(n["oos_end"]),
        "DailyEstEnd": _date(r.daily_end),
        "OrigAlpha": f2(orig["params"]["alpha[1]"]), "OrigBeta": f2(orig["params"]["beta[1]"]),
        "ShareFirstBarSS": pct(n["hourly_ss_share_firstbar"]),
        "ShareOvernightRV": pct(n["share_overnight_rv"]),
        "VarRatioFirstBar": f"{n['var_ratio_first_bar']:.1f}",
        "SDFirstSlot": f2(n["sd_first_slot"]), "SDMidMin": f2(n["sd_mid_min"]),
        "SDMidMax": f2(n["sd_mid_max"]), "SDOvernight": f2(n["sd_overnight"]),
        "ShareEarningsRV": pct(n["share_earnings_rv"]), "NEarnings": str(n["n_earnings"]),
        "AcfRawLagOne": f3(n["acf_raw_lag1"]), "AcfRawLagSeven": f3(n["acf_raw_lag7"]),
        "AcfXLagOne": f2(n["acf_x_lag1"]), "AcfXLagSeven": f2(n["acf_x_lag7"]),
        "AcfXwLagOne": f2(n["acf_xw_lag1"]), "AcfXwLagSix": f2(n["acf_xw_lag6"]),
        "AcfXwLagSeven": f2(n["acf_xw_lag7"]), "AcfXwLagEight": f2(n["acf_xw_lag8"]),
        "AcfZMax": f3(n["acf_z_maxabs"]),
        "CorrDaily": f3(n["corr_r_hourly_vs_official"]),
        "KurtRaw": f"{D.loc['Excess kurtosis', 'Hourly, close-to-close']:.1f}",
        "KurtIntra": f"{D.loc['Excess kurtosis', 'Hourly, intraday']:.1f}",
        "KurtOvernight": f"{D.loc['Excess kurtosis', 'Overnight']:.1f}",
        "ArchLMRaw": f"{D.loc['ARCH-LM', 'Hourly, close-to-close']:.1f}",
        "ArchLMIntra": f"{D.loc['ARCH-LM', 'Hourly, intraday']:.1f}",
        "ArchLMDesea": f"{D.loc['ARCH-LM', 'Hourly, deseasonalised']:.1f}",
        "ArchLMDailyYearP": f3(D.loc["ARCH-LM p", "Daily, sample year"]),
        "LBRawP": f3(D.loc["LB r p", "Hourly, close-to-close"]),
        "PersRaw": f3(H.loc["persistence", hr]), "HLRaw": f"{H.loc['half_life', hr]:.1f}",
        "PersN": f3(H.loc["persistence", hn]), "HLN": f"{H.loc['half_life', hn]:.1f}",
        "PersGJR": f3(H.loc["persistence", hg]), "HLGJR": f"{H.loc['half_life', hg]:.1f}",
        "HLGJRDays": f"{H.loc['half_life', hg] / 7:.1f}",
        "HLRawDays": f"{H.loc['half_life', hr] / 7:.1f}",
        "NuHourly": f"{H.loc['nu', ht]:.1f}",
        "LLGainT": f"{H.loc['loglik', ht] - H.loc['loglik', hn]:.1f}",
        "GammaHourly": f3(H.loc["gamma[1]", hg]), "GammaHourlySE": f3(H.loc["se_gamma[1]", hg]),
        "AlphaRaw": f3(H.loc["alpha[1]", hr]), "BetaRaw": f3(H.loc["beta[1]", hr]),
        "AlphaGJR": f3(H.loc["alpha[1]", hg]), "BetaGJR": f3(H.loc["beta[1]", hg]),
        "MaxMultistartGap": f"{max(H.loc['multistart_gap'].max(), Dt.loc['multistart_gap'].max()):.1e}",
        "GammaDaily": f3(Dt.loc["gamma[1]", "GJR-t"]), "GammaDailySE": f3(Dt.loc["se_gamma[1]", "GJR-t"]),
        "AlphaDailyGJR": f3(Dt.loc["alpha[1]", "GJR-t"]),
        "NuDaily": f"{Dt.loc['nu', 'GARCH-t']:.1f}",
        "PersDailyT": f3(Dt.loc["persistence", "GARCH-t"]), "HLDailyT": f"{Dt.loc['half_life', 'GARCH-t']:.1f}",
        "PersDailyGJR": f3(Dt.loc["persistence", "GJR-t"]), "HLDailyGJR": f"{Dt.loc['half_life', 'GJR-t']:.1f}",
        "SBDailyP": f3(Dt.loc["sb_joint_p", "GARCH-t"]),
        "QlikeHARRel": f2(L.loc["HAR-RV", "QLIKE rel"]),
        "QlikeHARGain": pct(1 - L.loc["HAR-RV", "QLIKE rel"]),
        "QlikeLogHARGain": pct(1 - L.loc["Log-HAR-RV", "QLIKE rel"]),
        "QlikeHARp": f3(L.loc["HAR-RV", "QLIKE DM p"]),
        "QlikeLogHARp": f3(L.loc["Log-HAR-RV", "QLIKE DM p"]),
        "QlikeEWMArel": f2(L.loc["EWMA", "QLIKE rel"]), "QlikeEWMAp": f3(L.loc["EWMA", "QLIKE DM p"]),
        "QlikeGJRp": f3(L.loc["GJR-t", "QLIKE DM p"]),
        "QlikeExEarnHARGain": pct(1 - L.loc["HAR-RV", "QLIKE ex-earn rel"]),
        "MSELogHARp": f3(L.loc["Log-HAR-RV", "MSE DM p"]),
        "MSEHARp": f3(L.loc["HAR-RV", "MSE DM p"]),
        "MSEHARGain": pct(1 - L.loc["HAR-RV", "MSE rel"]),
        "EWMAHitsFive": str(int(V.loc[("EWMA", 0.05), "hits"])),
        "EWMAPucFive": f3(V.loc[("EWMA", 0.05), "p_uc"]),
        "ExpHitsFive": f"{0.05 * n['n_oos']:.1f}", "ExpHitsOne": f"{0.01 * n['n_oos']:.1f}",
        "NTopOutliers": str(n["n_top_outliers"]), "NTopApril": str(n["n_top_outliers_apr2025"]),
        "LRGJRDaily": f2(2 * (Dt.loc["loglik", "GJR-t"] - Dt.loc["loglik", "GARCH-t"])),
        "LRGJRDailyP": f3(chi2.sf(2 * (Dt.loc["loglik", "GJR-t"] - Dt.loc["loglik", "GARCH-t"]), 1)),
        "LRGJRHourly": f2(2 * (H.loc["loglik", hg] - H.loc["loglik", ht])),
        "LRGJRHourlyP": f3(chi2.sf(2 * (H.loc["loglik", hg] - H.loc["loglik", ht]), 1)),
        "NDailyEst": f"{int(Dt.loc['nobs', 'GJR-t']):,}",
        "NSessions": str(r.bars["date"].nunique()),
        "LBDailyLongP": f3(D.loc["LB r p", "Daily, 2015-2026"]),
        "SkewOvernight": f2(D.loc["Skewness", "Overnight"]),
        "MeanOvernight": f2(D.loc["Mean", "Overnight"]),
    }
    path.write_text("% Generated by Walmart.py - do not edit by hand.\n" +
                    "\n".join(_macro(k, v) for k, v in m.items()) + "\n", encoding="utf-8")


def summary_txt(r: Results, path: Path) -> None:
    out = ["WMT volatility study - full estimation output (generated by Walmart.py)", ""]
    o = r.original_replication
    out += ["Original specification re-run on decimal returns (for the record):",
            f"  params = {o['params'].round(6).to_dict()}",
            f"  warnings raised = {o['warnings']}, optimiser flag = {o['flag']}",
            "  -> alpha/beta equal the optimiser's starting values; not estimates.", ""]
    for k, v in r.hourly_fits.items():
        out += ["=" * 78, f"HOURLY: {k}", "=" * 78, str(v.summary()), ""]
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        out += ["DESCRIPTIVES", str(r.descriptives.round(4)), "",
                "DIURNAL PROFILE", str(r.diurnal_table.round(4)), "",
                "HOURLY MODELS", str(r.hourly_table.round(4)), "",
                "DAILY MODELS (estimated to forecast origin)", str(r.daily_table.round(4)), "",
                "OUT-OF-SAMPLE LOSSES", str(r.loss_table.round(4)), "",
                "VaR BACKTESTS", str(r.var_table.round(4)), ""]
    out += ["HEADLINE NUMBERS"] + [f"  {k}: {v}" for k, v in r.numbers.items()]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def write_all(r: Results, outdir: str | Path = "results") -> None:
    outdir = Path(outdir)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    table_descriptives(r, outdir / "tables" / "descriptives.tex")
    table_hourly(r, outdir / "tables" / "hourly_models.tex")
    table_daily(r, outdir / "tables" / "daily_models.tex")
    table_losses(r, outdir / "tables" / "forecast_losses.tex")
    table_var(r, outdir / "tables" / "var_backtests.tex")
    numbers_tex(r, outdir / "numbers.tex")
    summary_txt(r, outdir / "full_results.txt")
    r.oos.to_csv(outdir / "oos_forecasts.csv")
    _style()
    figs = outdir / "figures"
    fig_diurnal(r, figs)
    fig_acf(r, figs)
    fig_hourly_vol(r, figs)
    fig_forecasts(r, figs)
    fig_var(r, figs)
