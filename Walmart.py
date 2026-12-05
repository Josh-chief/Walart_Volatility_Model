"""Walmart (WMT) volatility study: run the full analysis and write all outputs.

Usage
-----
    python Walmart.py              # analyse the saved data in data/
    python Walmart.py --download   # re-download first (see the caveat below)

Outputs go to results/: LaTeX tables, figures (PDF and PNG), the in-text
number macros used by paper/main.tex, out-of-sample forecasts and a full
plain-text log of every estimation.

Data caveat: Yahoo Finance only serves hourly bars for the last 730 days, so the
hourly sample (10 Feb 2025 - 9 Feb 2026) cannot be re-downloaded after early
2027. The saved CSV files in data/ are the reference data for the paper.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from volmodel import analysis, data, report

ROOT = Path(__file__).resolve().parent
HOURLY = ROOT / "data" / "wmt_hourly.csv"
DAILY = ROOT / "data" / "wmt_daily.csv"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--download", action="store_true",
                    help="re-download the data from Yahoo Finance before running")
    ap.add_argument("--mcs-reps", type=int, default=10000,
                    help="bootstrap replications for the model confidence set")
    args = ap.parse_args()

    if args.download or not HOURLY.exists():
        data.download("WMT", "2025-02-10", "2026-02-10", "1h", HOURLY)
    if args.download or not DAILY.exists():
        data.download("WMT", "2015-01-01", "2026-02-10", "1d", DAILY)

    print("Running analysis (about a minute: daily models are re-estimated each day)...")
    res = analysis.run(HOURLY, DAILY, mcs_reps=args.mcs_reps)
    report.write_all(res, ROOT / "results")

    print(f"\nHourly bars: {res.numbers['n_hourly']}, trading days: {res.numbers['n_days']}, "
          f"out-of-sample days: {res.numbers['n_oos']}")
    print("\nHourly models\n", res.hourly_table.loc[
        ["alpha[1]", "gamma[1]", "beta[1]", "nu", "persistence", "loglik", "multistart_gap"]].round(3))
    print("\nOut-of-sample losses (benchmark GARCH-t)\n",
          res.loss_table[["QLIKE", "QLIKE rel", "QLIKE DM p", "QLIKE MCS p"]].round(3))
    print(f"\nAll outputs written to {ROOT / 'results'}")


if __name__ == "__main__":
    main()
