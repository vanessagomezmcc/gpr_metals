# get_new_prices.py
# CS 43900 final project - Geopolitical Risk & Precious Metals
# Vanessa Gomez
#
# The Kaggle price file stops on 2024-06-24, but the GPR index now goes to Oct 2026.
# This downloads the same Yahoo Finance futures with the yfinance package so we can
# extend the data. Starts in Jan 2024 so it overlaps Kaggle for Jan-Jun 2024 (used as a
# check in prep_data.py).
#
# run:  python get_new_prices.py   (needs internet + pip install yfinance)
# saves data/new_prices.csv with the same columns as the Kaggle file

import sys

import pandas as pd
import yfinance as yf

OUT_FILE = "data/new_prices.csv"
START = "2024-01-01"
END = "2026-11-01"   # yfinance's end date is not included, so this gets all of Oct 2026

TICKERS = {
    "GC=F": "Gold",
    "SI=F": "Silver",
    "PA=F": "Palladium",
    "PL=F": "Platinum",
    "HG=F": "Copper",
}


def download(ticker, commodity):
    # auto_adjust=False so we get the plain closing price like the Kaggle file
    raw = yf.Ticker(ticker).history(start=START, end=END, auto_adjust=False)
    if raw.empty:
        return None

    df = pd.DataFrame({
        "ticker": ticker,
        "commodity": commodity,
        # yfinance gives timezone-aware timestamps, we only want the day
        "date": raw.index.tz_localize(None).strftime("%Y-%m-%d"),
        "open": raw["Open"].values,
        "high": raw["High"].values,
        "low": raw["Low"].values,
        "close": raw["Close"].values,
        "volume": raw["Volume"].values,
    })
    return df


def main():
    frames = []
    for ticker, commodity in TICKERS.items():
        df = download(ticker, commodity)
        if df is None:
            # don't save a half-finished file, stop so we notice
            print(f"no data came back for {ticker} ({commodity}), stopping. "
                  "check the internet connection or try again later (rate limit).")
            sys.exit(1)
        print(f"{ticker:5s} {commodity:9s} {len(df):4d} days  {df['date'].min()} to {df['date'].max()}")
        frames.append(df)

    prices = pd.concat(frames, ignore_index=True)
    prices.to_csv(OUT_FILE, index=False)
    print("saved", OUT_FILE, "with", len(prices), "rows")


if __name__ == "__main__":
    main()
