# Geopolitical Risk & Precious Metals

CS 43900 final project. Interactive Plotly Dash dashboard for exploring how volatility in
five metal futures markets (gold, silver, palladium, platinum, copper) lines up with the
Geopolitical Risk (GPR) Index, Sep 2000 - Oct 2026.

## How to run

```
pip install -r requirements.txt
python get_new_prices.py   # only needed once: downloads prices after June 2024 (needs internet)
python prep_data.py     # builds data/monthly_metals_gpr.csv (and the country tab file)
python app.py           # then open http://127.0.0.1:8050
```

## Data

| file | source | covers |
|---|---|---|
| `all_commodities_data.csv` | Yahoo Finance futures via Kaggle: https://www.kaggle.com/datasets/guillemservera/precious-metals-data | up to 2024-06-24 |
| `new_prices.csv` | Yahoo Finance futures downloaded with the `yfinance` package (`get_new_prices.py`) | 2024-01-02 to 2026-10-30 |
| `data_gpr_export.xls` | Caldara & Iacoviello GPR Index: https://www.matteoiacoviello.com/gpr.htm (version running through Oct 2026) | 1900 - Oct 2026 |

Tickers: GC=F (gold), SI=F (silver), PA=F (palladium), PL=F (platinum), HG=F (copper).

**Combining the two price files:** Kaggle is used up to 2024-06-24 and yfinance after that.
The two files overlap in Jan-Jun 2024, and `prep_data.py` prints the largest difference in
closing price per metal. Silver, palladium, platinum and copper match exactly. Gold does not:
yfinance is higher by $0 to $23 (up to about 1%), growing and resetting every two months, which
looks like Yahoo now rolls to the next gold contract at a different time. Daily gold returns still
agree closely (correlation 0.99), so we use yfinance for gold too, but drop the one gold return
that goes from a Kaggle close to a yfinance close (2024-06-25), since that return would include
the price gap. Monthly gold volatility in the overlap months was 0 to 0.08 percentage points
higher with yfinance, so gold after June 2024 may read very slightly high.

The newer GPR file has the same 115 columns and identical values for 2000-2024. It revised
Mar 2026 from 297.3 to 330.2 (the largest spike since 2003). The `var_name` and `var_label`
columns are documentation and are not used.

## Preprocessing (prep_data.py)

- Combine Kaggle and yfinance prices (see above), with the overlap check printed.
- Parse dates, check for missing values, duplicate metal-days, and non-positive prices (none found).
- Daily log return = log(close_t) - log(close_t-1), computed separately for each metal.
- **Gaps:** palladium and platinum have 43 gaps of 8 to 78 calendar days between 2002 and 2010
  (the other three metals have none). A return across a two-month hole is not a daily return
  and inflates volatility, so returns spanning more than 7 calendar days are dropped. 7 days
  still keeps the 9/11 closure (Sep 10 -> Sep 17, 2001). The yfinance data has no gaps over
  7 days (also printed as a check).
- Monthly volatility = sample standard deviation of the daily log returns in that calendar
  month. Months with fewer than 15 returns are dropped.
- Window starts Sep 2000, the first full month where all five metals have data. (Gold, silver
  and copper start 2000-08-30. Palladium and platinum start in Jan 2000, and our STAT 512
  analysis kept those early months, which is why it had 1,388 rows instead of 1,372.)
- Window ends Oct 2026, the last full month with both prices and GPR.
- Each metal-month is joined to that month's global GPR value, plus the two halves of the
  index: GPRT (threats) and GPRA (acts). Both have no missing months in our window.

Result: 1,512 metal-months (copper 314, gold 314, silver 314, palladium 291, platinum 279).
Before the update (Sep 2000 - Jun 2024) it was 1,372. Every month before Jun 2024 is unchanged.
Jun 2024 changed slightly because the month is now complete (Kaggle stopped on Jun 24).

Note: the new period has some very large one-day moves that are real market events, not
geopolitical ones, for example copper -22% on 2025-07-31 and silver -31% on 2026-01-30. Jan 2026
is now the highest-volatility month for gold, silver and platinum.

## Dashboard

**Main tab**
- Summary strip: four number cards for the current date range (months shown, high-GPR months,
  the metal whose median volatility rises most in high-GPR months, the metal with the steepest
  trend in % volatility per +10 index points).
- Time series: GPR on top, monthly volatility for the selected metals underneath, same time
  axis. Every high-GPR month is shaded in the volatility panel (moves with the cutoff slider).
  Hovering shows one tooltip with every selected metal for that month ("no data" for the
  palladium/platinum gaps). Drag horizontally on it to brush a date range.
- Scatterplot: GPR (log scale) vs. volatility (log scale by default), one color per metal,
  optional least-squares trend line per metal. The trend is fitted on the GPR value itself,
  so on the log x-axis it can look slightly curved. Months outside the brushed range turn grey.
- Boxplots: volatility in normal (empty box) vs. high-GPR (filled box) months for each metal,
  using only the brushed range. The number above each metal is high-GPR median / normal median.
- Heatmap: correlation of monthly volatility between each pair of selected metals, for the
  brushed range.
- Event labels on the GPR line include "Mar 2026 spike" (placeholder name until we know
  what the event was).
- Controls: GPR measure (GPR overall, GPRT threats, GPRA acts; switches every view and the
  cutoff), metal checkboxes, high-GPR cutoff (top 5-30% of months), event labels, trend lines,
  log volatility axis, From / To month dropdowns to pick any date range (e.g. Jan 2014 to the
  latest month), event buttons (9/11, Iraq 2003, Crimea 2014, Ukraine 2022) that set the
  date range to a few months around the event, clear date range. The dropdowns, dragging on the
  time series and the event buttons all set the same date range, so the dropdowns always show
  the months currently selected. The "?" icons explain GPR
  and volatility.
- Defaults: Gold, Silver, Palladium; event labels, trend lines and log scale on.
- Clicking a point in the scatterplot marks that month in the time series and circles it for
  every selected metal in the scatterplot.

**Country view (gold)**: country-level GPR for the nine largest gold producers next to gold
volatility, plus a bar chart of how strongly each country's GPR correlates with gold
volatility or gold's monthly return.

**About the data**: sources with links, how volatility is computed, the 7-day gap rule,
15-return minimum, Sep 2000 start, and final row counts per metal.

## Files

```
get_new_prices.py downloads prices after the Kaggle file ends (yfinance)
prep_data.py      data cleaning + monthly table
analysis.py       numbers for the presentation/report (output saved in analysis_output.txt)
app.py            Dash app
assets/style.css  page styling (Dash loads it automatically)
data/             raw + processed data
```

## User Testing

**Purpose**
Determine how a user naturally interacts with the dashboard, given only the necessary context. We wanted to figure out if users would be able to interpret the data as desired and identify where friction exists. Using this feedback, we wanted to iterate through different versions of the dashboard to minimize difficulties with interaction and accessibility and maximize what the user was able to take away.

**Participants**
3 College Students

**Method**
- 3 Rounds of testing, each with a different participant
  - Each round consists of a series of tasks, where the participant's actions will be observed.
  - Each round also includes a short interview
- Iterate on feedback in between each round

**Changes**
<br><br>
Round One
- Clearer labels of controls to make their function more clear
- Removed lasso interaction to prevent undesired, dashboard breaking behavior
- Bolded the "No high-GPR months" message in the boxplot, for better visibility

Round Two
- Added legend for timeline graph, too many metals selected caused misalignment
- Added the option to close the summary strip
- Removed redundant and unnecessary text (chart junk)
- Limited user movement past min and max of the timeline

Round Three
- Repositioned the legend to prevent overlapping on narrower windows and create more spacing on the right side
- Switched more info hover to buttons to make it easier for users to read the blurb.

**Conclusion**
User testing gave us insight into the issues that users faced while using our dashboard and how we could more effectively communicate the relationship between GPR and different types of metals. Through iterative testing, we were able to refine our concept and develop a smoother interaction process. This process highlighted the importance of clear controls, consistency across the visualizations, and reducing chart junk to avoid information paralysis. Although we had a small testing group of 3 participants, testing was still able to provide insight to improve our dashboard.
