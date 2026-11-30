# prep_data.py
# CS 43900 final project - Geopolitical Risk & Precious Metals
# Vanessa Gomez
#
# Builds the monthly table the dashboard uses:
#   1. load daily futures prices (Kaggle / Yahoo Finance) and the GPR index (Caldara & Iacoviello)
#   2. add the newer prices from get_new_prices.py (yfinance) after the Kaggle file ends
#   3. clean + check the daily data
#   4. daily log returns -> monthly volatility (std of daily log returns)
#   5. join with monthly GPR (overall index + threats GPRT + acts GPRA)
#
# run:  python prep_data.py
# needs data/all_commodities_data.csv, data/new_prices.csv (from get_new_prices.py)
# and data/data_gpr_export.xls

import numpy as np
import pandas as pd

PRICES_FILE = "data/all_commodities_data.csv"
NEW_PRICES_FILE = "data/new_prices.csv"
GPR_FILE = "data/data_gpr_export.xls"
OUT_FILE = "data/monthly_metals_gpr.csv"
COUNTRY_OUT_FILE = "data/country_gpr_gold.csv"

# Sep 2000 is the first full month where all 5 metals have data
# (gold/silver/copper only start on 2000-08-30)
START_MONTH = "2000-09"
# last full month with both prices (yfinance ends 2026-10-30) and GPR (ends Oct 2026)
END_MONTH = "2026-10"

# last day of the Kaggle file. we use Kaggle up to here and yfinance after it
SPLICE_DATE = "2024-06-24"

# the two price sources overlap in Jan-Jun 2024. a metal "matches" if the closes
# differ by at most this much on every shared day
MATCH_TOLERANCE = 0.01

# a "daily" return is only kept if the two trading days are at most this many
# calendar days apart. palladium + platinum have holes of up to 78 days in 2002-2010,
# and a return across a 2 month hole isn't a daily return. 7 days still keeps
# the 9/11 market closure (Sep 10 -> Sep 17, 2001).
MAX_GAP_DAYS = 7

# months with fewer returns than this get dropped (same rule we used in STAT 512)
MIN_DAYS_PER_MONTH = 15

# major gold producers we look at in the country tab
GOLD_PRODUCERS = ["CHN", "RUS", "AUS", "CAN", "USA", "PER", "MEX", "ZAF", "IDN"]


def check_overlap(old, new):
    # compare Kaggle and yfinance closes on the days both have (Jan-Jun 2024).
    # returns the metals that don't match
    print("\noverlap check, Kaggle vs yfinance closes (Jan - Jun 2024):")
    no_match = []
    for m in sorted(old["commodity"].unique()):
        a = old[old["commodity"] == m].set_index("date")["close"]
        b = new[new["commodity"] == m].set_index("date")["close"]
        shared = a.index.intersection(b.index)
        diff = (a[shared] - b[shared]).abs().max()
        ok = diff <= MATCH_TOLERANCE
        print(f"  {m:9s} shared days: {len(shared)}, max abs diff: {diff:.4f}  "
              + ("match" if ok else "DOES NOT MATCH"))
        if not ok:
            no_match.append(m)
    return no_match


def combine_prices(old_path, new_path):
    old = pd.read_csv(old_path)
    new = pd.read_csv(new_path)
    for d in [old, new]:
        d["date"] = pd.to_datetime(d["date"], errors="coerce")
    no_match = check_overlap(old, new)

    # Kaggle first, then only the yfinance rows after the Kaggle file ends
    old["source"] = "kaggle"
    new["source"] = "yfinance"
    new = new[new["date"] > SPLICE_DATE]
    print(f"\nKaggle rows: {len(old)}, yfinance rows after {SPLICE_DATE}: {len(new)}")
    return pd.concat([old, new], ignore_index=True), no_match


def clean_prices(df):
    print("raw rows:", len(df))
    print("bad dates:", df["date"].isna().sum())
    print("missing values:\n", df.isna().sum())

    df = df.dropna(subset=["date", "close"])

    # duplicates (same metal + same day)
    n_dup = df.duplicated(subset=["commodity", "date"]).sum()
    print("duplicate commodity-days:", n_dup)
    df = df.drop_duplicates(subset=["commodity", "date"], keep="last")

    # prices should be positive or log() breaks
    bad = df["close"] <= 0
    print("non-positive closes:", bad.sum())
    df = df[~bad]

    df = df.sort_values(["commodity", "date"]).reset_index(drop=True)

    print("\ndate coverage per metal:")
    print(df.groupby("commodity")["date"].agg(["min", "max", "count"]))
    return df


def add_returns(df, no_match):
    df["log_ret"] = df.groupby("commodity")["close"].transform(lambda s: np.log(s).diff())
    df["gap_days"] = df.groupby("commodity")["date"].diff().dt.days

    # the first return after the splice compares a Kaggle close with a yfinance close.
    # for a metal where the two sources don't match (gold: yfinance is up to $23 higher,
    # probably a different contract roll) that return is fake, so drop it
    prev_source = df.groupby("commodity")["source"].shift()
    splice_day = (df["source"] == "yfinance") & (prev_source == "kaggle")
    skip = splice_day & df["commodity"].isin(no_match)
    print("\nsplice-day returns dropped (sources don't match):")
    for _, row in df[skip].iterrows():
        print(f"  {row['commodity']} {row['date']:%Y-%m-%d}")
    df.loc[skip, "log_ret"] = np.nan

    # the new data should have no holes like the old palladium/platinum ones
    new_gaps = df[(df["source"] == "yfinance") & (df["gap_days"] > MAX_GAP_DAYS)]
    print(f"gaps over {MAX_GAP_DAYS} days in the yfinance data: {len(new_gaps)}")
    if len(new_gaps):
        print(new_gaps[["commodity", "date", "gap_days"]])

    gaps = df[df["gap_days"] > MAX_GAP_DAYS]
    print(f"\nreturns spanning more than {MAX_GAP_DAYS} days (dropped):")
    print(gaps.groupby("commodity").size())
    print("longest gap:", gaps["gap_days"].max(), "days")

    df.loc[df["gap_days"] > MAX_GAP_DAYS, "log_ret"] = np.nan
    return df


def monthly_volatility(df):
    df["month"] = df["date"].dt.to_period("M")
    rets = df.dropna(subset=["log_ret"])

    monthly = rets.groupby(["commodity", "month"]).agg(
        volatility=("log_ret", "std"),   # pandas std is the sample sd (ddof=1)
        n_days=("log_ret", "count"),
        close=("close", "last"),
    ).reset_index()

    # monthly return = sum of daily log returns in the month (only used for hover / country tab)
    monthly["month_ret"] = rets.groupby(["commodity", "month"])["log_ret"].sum().values

    keep = (monthly["month"] >= START_MONTH) & (monthly["month"] <= END_MONTH)
    monthly = monthly[keep]

    too_few = monthly["n_days"] < MIN_DAYS_PER_MONTH
    print(f"\nmonths with < {MIN_DAYS_PER_MONTH} returns (dropped):")
    print(monthly[too_few].groupby("commodity").size())
    monthly = monthly[~too_few]
    return monthly


def load_gpr(path):
    gpr = pd.read_excel(path)
    # var_name / var_label are notes about the columns, not data, so we never use them
    # the export calls the date column "month"
    date_col = "month" if "month" in gpr.columns else gpr.columns[0]
    gpr["month"] = pd.to_datetime(gpr[date_col]).dt.to_period("M")
    print("\nGPR months:", gpr["month"].min(), "to", gpr["month"].max())
    return gpr


def check_against_stat512(gpr):
    # spot checks against numbers we reported in the STAT 512 paper
    expected = {"2001-10": 512.5, "2003-03": 358.7, "2022-03": 319.0}
    for m, val in expected.items():
        got = gpr.loc[gpr["month"] == pd.Period(m), "GPR"].values
        got = round(float(got[0]), 1) if len(got) else None
        print(f"  GPR {m}: got {got}, STAT 512 had {val}")

    # the newest file revised Mar 2026 up from 297.3, so check we have the new one
    got = gpr.loc[gpr["month"] == pd.Period("2026-03"), "GPR"].values
    got = round(float(got[0]), 1) if len(got) else None
    print(f"  GPR 2026-03: got {got}, updated file should have 330.2")


def check_gpr_parts(gpr):
    # GPRT (threats) and GPRA (acts) are the two halves of the overall index.
    # they only start in 1985, so only count missing months inside our window
    window = gpr[(gpr["month"] >= START_MONTH) & (gpr["month"] <= END_MONTH)]
    for col in ["GPRT", "GPRA"]:
        print(f"  {col} missing in {START_MONTH} to {END_MONTH}: {window[col].isna().sum()}, "
              f"corr with GPR: {window['GPR'].corr(window[col]):.2f}")


def main():
    prices, no_match = combine_prices(PRICES_FILE, NEW_PRICES_FILE)
    prices = clean_prices(prices)
    prices = add_returns(prices, no_match)
    monthly = monthly_volatility(prices)

    gpr = load_gpr(GPR_FILE)
    check_against_stat512(gpr)
    check_gpr_parts(gpr)

    merged = monthly.merge(gpr[["month", "GPR", "GPRT", "GPRA"]], on="month", how="left")
    print("\nmonths with no GPR match:", merged["GPR"].isna().sum())
    merged = merged.dropna(subset=["GPR"])

    merged["date"] = merged["month"].dt.to_timestamp()
    merged["volatility_pct"] = merged["volatility"] * 100
    merged = merged[["date", "commodity", "GPR", "GPRT", "GPRA", "volatility", "volatility_pct",
                     "n_days", "close", "month_ret"]]
    merged = merged.sort_values(["commodity", "date"])

    print("\nfinal rows:", len(merged))
    print(merged.groupby("commodity").size())
    print(merged.groupby("commodity")["volatility_pct"].describe().round(2))

    merged.to_csv(OUT_FILE, index=False)
    print("saved", OUT_FILE)

    # country tab: country GPR for gold producers + gold monthly numbers
    country_cols = ["GPRC_" + c for c in GOLD_PRODUCERS if "GPRC_" + c in gpr.columns]
    if country_cols:
        gold = merged[merged["commodity"] == "Gold"][["date", "volatility_pct", "month_ret", "close"]]
        cg = gpr[["month"] + country_cols].copy()
        cg["date"] = cg["month"].dt.to_timestamp()
        cg = cg.drop(columns="month").merge(gold, on="date", how="inner")
        cg.to_csv(COUNTRY_OUT_FILE, index=False)
        print("saved", COUNTRY_OUT_FILE, "with", len(country_cols), "countries")
    else:
        print("no GPRC_ columns in the GPR file, skipping country tab data")


if __name__ == "__main__":
    main()
