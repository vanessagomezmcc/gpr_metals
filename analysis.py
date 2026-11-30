# analysis.py
# numbers for the presentation / report (not needed to run the dashboard)
# run after prep_data.py:  python analysis.py

import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("data/monthly_metals_gpr.csv", parse_dates=["date"])
METALS = ["Gold", "Silver", "Palladium", "Platinum", "Copper"]

gpr_monthly = df.groupby("date")["GPR"].first()
cutoff = np.percentile(gpr_monthly, 90)
print(f"high-GPR cutoff (top 10% of months): GPR >= {cutoff:.1f}, {(gpr_monthly >= cutoff).sum()} months")
print("high-GPR months:", ", ".join(gpr_monthly[gpr_monthly >= cutoff].index.strftime("%b %Y")))
high = gpr_monthly[gpr_monthly >= cutoff]
print(f"high-GPR months in 2025-2026: {(high.index.year >= 2025).sum()} of {len(high)}")

print("\n1) slope of log(volatility) on GPR, one metal at a time (same as STAT 512 table 2)")
for m in METALS:
    sub = df[df["commodity"] == m]
    res = stats.linregress(sub["GPR"], np.log(sub["volatility"]))
    # % change in volatility for a +100 jump in GPR
    pct = (np.exp(res.slope * 100) - 1) * 100
    print(f"  {m:9s} slope={res.slope:+.5f}  p={res.pvalue:.3f}  (+100 GPR -> {pct:+.1f}% vol)  r={res.rvalue:+.2f}")

print("\n2) median volatility (%), normal vs high-GPR months")
for m in METALS:
    sub = df[df["commodity"] == m]
    hi = sub[sub["GPR"] >= cutoff]["volatility_pct"]
    lo = sub[sub["GPR"] < cutoff]["volatility_pct"]
    u = stats.mannwhitneyu(hi, lo)
    print(f"  {m:9s} normal={lo.median():.2f}  high={hi.median():.2f}  "
          f"ratio={hi.median() / lo.median():.2f}  (Mann-Whitney p={u.pvalue:.3f})")

print("\n3) is it driven by a few months? same slopes without the 5 highest-GPR months")
top5 = gpr_monthly.nlargest(5).index
print("  dropped:", ", ".join(top5.strftime("%b %Y")))
for m in METALS:
    sub = df[(df["commodity"] == m) & (~df["date"].isin(top5))]
    res = stats.linregress(sub["GPR"], np.log(sub["volatility"]))
    print(f"  {m:9s} slope={res.slope:+.5f}  p={res.pvalue:.3f}")

print("\n4) by period")
periods = [("2000-09", "2007-12", "2000-2007"), ("2008-01", "2019-12", "2008-2019"),
           ("2020-01", "2026-10", "2020-2026")]
for start, end, name in periods:
    print(" ", name)
    for m in METALS:
        sub = df[(df["commodity"] == m) & (df["date"] >= start) & (df["date"] <= end)]
        if len(sub) < 20:
            continue
        r, p = stats.pearsonr(sub["GPR"], np.log(sub["volatility"]))
        print(f"    {m:9s} r={r:+.2f}  p={p:.3f}  n={len(sub)}")

print("\n5) event months: volatility vs that metal's median")
for d, label in [("2001-09-01", "9/11"), ("2001-10-01", "Oct 2001"), ("2003-03-01", "Iraq"),
                 ("2014-03-01", "Crimea"), ("2022-03-01", "Ukraine"), ("2023-10-01", "Israel-Hamas"),
                 ("2026-03-01", "Mar 2026")]:
    row = df[df["date"] == d]
    parts = []
    for m in METALS:
        r = row[row["commodity"] == m]
        if len(r):
            med = df[df["commodity"] == m]["volatility_pct"].median()
            parts.append(f"{m} {r['volatility_pct'].iloc[0] / med:.1f}x")
    print(f"  {label:12s} GPR={row['GPR'].iloc[0]:.0f}  " + ", ".join(parts))

print("\n6) highest-volatility month for each metal")
for m in METALS:
    sub = df[df["commodity"] == m]
    top = sub.loc[sub["volatility_pct"].idxmax()]
    print(f"  {m:9s} {top['date']:%b %Y}  {top['volatility_pct']:.2f}%  GPR={top['GPR']:.0f}")

print("\n7) correlation between metals' volatility (monthly)")
wide = df.pivot(index="date", columns="commodity", values="volatility_pct")[METALS]
print(wide.corr().round(2))

print("\n8) threats vs acts: slope of log(volatility) on GPRT and on GPRA (separate regressions)")
gprt = df.groupby("date")["GPRT"].first()
gpra = df.groupby("date")["GPRA"].first()
print(f"  corr(GPRT, GPRA) over the months = {gprt.corr(gpra):.2f}")
for m in METALS:
    sub = df[df["commodity"] == m]
    parts = []
    for col in ["GPRT", "GPRA"]:
        res = stats.linregress(sub[col], np.log(sub["volatility"]))
        pct = (np.exp(res.slope * 100) - 1) * 100
        parts.append(f"{col} slope={res.slope:+.5f} p={res.pvalue:.3f} ({pct:+.1f}% per +100)")
    print(f"  {m:9s} " + "   ".join(parts))
