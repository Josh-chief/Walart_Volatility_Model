"""Data loading and return construction.

All returns are expressed in **percent** (100 x log price change). Working in
percent keeps the variance of hourly returns of order 0.1-1, which the `arch`
optimiser needs: on raw log returns (variance ~1e-5) the optimiser stalls at its
starting values while still reporting success.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TZ = "America/New_York"

# Walmart quarterly earnings release dates inside the hourly sample (pre-market
# releases, so the price reaction falls on the same trading day).
# Source: Walmart investor-relations release calendar - verify before citing.
EARNINGS_DATES = pd.to_datetime(["2025-02-20", "2025-05-15", "2025-08-21", "2025-11-20"])


def _read_yfinance_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV written by ``yfinance.download(...).to_csv`` (3 header rows)."""
    df = pd.read_csv(path, header=[0, 1], index_col=0, skiprows=[2])
    df.columns = df.columns.get_level_values(0)
    return df


def download(ticker: str, start: str, end: str, interval: str, path: str | Path) -> None:
    """Download prices from Yahoo Finance and save them unchanged.

    Yahoo only serves hourly bars for the most recent 730 days, so the hourly
    sample used in the paper can no longer be re-downloaded after early 2027.
    The analysis therefore always runs from the saved CSV files.
    """
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, interval=interval,
                     auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError(f"Yahoo returned no {interval} data for {ticker} {start}..{end}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)


def load_hourly(path: str | Path) -> pd.DataFrame:
    """Hourly OHLC bars indexed by New York time, with ``date`` and ``slot`` columns."""
    df = _read_yfinance_csv(path)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df["date"] = df.index.tz_localize(None).normalize()
    df["slot"] = df.index.strftime("%H:%M")
    return df


def load_daily(path: str | Path) -> pd.Series:
    """Daily close-to-close percent log returns from split/dividend-adjusted closes."""
    df = _read_yfinance_csv(path)
    df.index = pd.to_datetime(df.index)
    close = df["Close"].astype(float).sort_index()
    return (100 * np.log(close / close.shift(1))).dropna().rename("r")


def hourly_returns(h: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split hourly bars into intraday returns and overnight returns.

    Returns
    -------
    bars : DataFrame, one row per hourly bar, with columns
        ``raw``   close-to-close return, i.e. the original definition, whose first
                  bar of each day contains the overnight gap;
        ``intra`` intraday return: open-to-close for the first bar of the day,
                  close-to-close otherwise;
        ``first`` True for the first bar of a session; ``slot``; ``date``.
    overnight : Series indexed by date, log(open of first bar / previous close).

    By construction, overnight + sum of intraday returns of a day equals the
    close-to-close return between the last bars of consecutive days.
    """
    close, open_ = h["Close"].astype(float), h["Open"].astype(float)
    first = h["date"].ne(h["date"].shift(1))
    raw = 100 * np.log(close / close.shift(1))
    intra = raw.where(~first, 100 * np.log(close / open_))
    gap = 100 * np.log(open_ / close.shift(1))

    bars = pd.DataFrame({"raw": raw, "intra": intra, "first": first,
                         "slot": h["slot"], "date": h["date"]})
    bars = bars.iloc[1:]  # the very first bar has no previous close
    overnight = gap[first].iloc[1:]
    overnight.index = h.loc[overnight.index, "date"].values
    return bars, overnight.rename("overnight")


def daily_realized(bars: pd.DataFrame, overnight: pd.Series) -> pd.DataFrame:
    """Daily realised measures built from the hourly bars.

    ``rv_intra`` is the sum of squared intraday hourly returns; ``rv`` adds the
    squared overnight return, giving a whole-day (close-to-close) variance
    measure in squared percent. ``r_cc`` is the close-to-close return implied by
    the hourly bars.
    """
    g = bars.groupby("date")["intra"]
    out = pd.DataFrame({
        "rv_intra": g.apply(lambda x: float((x ** 2).sum())),
        "n_bars": g.size(),
        "r_intra": g.sum(),
    })
    out = out.join(overnight, how="inner")
    out["rv"] = out["rv_intra"] + out["overnight"] ** 2
    out["r_cc"] = out["r_intra"] + out["overnight"]
    out.index.name = "date"
    return out


def diurnal_factor(bars: pd.DataFrame, col: str = "intra") -> pd.Series:
    """Time-of-day volatility factor s_k = sqrt(E[r^2 | slot k]).

    Normalised so that the mean of s^2 across all bars equals one, which keeps
    deseasonalised returns in the same units as the raw ones.
    """
    s = np.sqrt((bars[col] ** 2).groupby(bars["slot"]).mean())
    s = s / np.sqrt((s.reindex(bars["slot"]).values ** 2).mean())
    return s.rename("diurnal_factor")
