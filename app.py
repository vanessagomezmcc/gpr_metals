# app.py
# CS 43900 final project - Geopolitical Risk & Precious Metals dashboard
# Vanessa Gomez, Jessica He
#
# run prep_data.py first, then:  python app.py   (opens on http://127.0.0.1:8050)
# styling is in assets/style.css (Dash loads it automatically)

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, State, ctx

# ---------------- data ----------------

df = pd.read_csv("data/monthly_metals_gpr.csv", parse_dates=["date"])

# one GPR value per month (same for every metal)
gpr_monthly = df.groupby("date", as_index=False)[["GPR", "GPRT", "GPRA"]].first()

# date range of the data, e.g. "Sep 2000 - Oct 2026" (comes from the csv so it updates itself)
DATE_RANGE = f"{df['date'].min():%b %Y} - {df['date'].max():%b %Y}"

# every month in the data, for the From / To dropdowns. value is "YYYY-MM-01"
ALL_MONTHS = list(gpr_monthly["date"].sort_values())
FIRST_MONTH = f"{ALL_MONTHS[0]:%Y-%m-%d}"
LAST_MONTH = f"{ALL_MONTHS[-1]:%Y-%m-%d}"
MONTH_OPTIONS = [{"label": f"{d:%b %Y}", "value": f"{d:%Y-%m-%d}"} for d in ALL_MONTHS]
MONTH_OPTIONS[-1]["label"] += " (latest)"

country_df = None
if os.path.exists("data/country_gpr_gold.csv"):
    country_df = pd.read_csv("data/country_gpr_gold.csv", parse_dates=["date"])

METALS = ["Gold", "Silver", "Palladium", "Platinum", "Copper"]

# Okabe-Ito based so it works for colorblind viewers, with gold = orange and
# copper = brown so people can guess which is which. Checked with a CVD validator.
COLORS = {
    "Gold": "#E69F00",
    "Silver": "#56B4E9",
    "Palladium": "#CC79A7",
    "Platinum": "#009E73",
    "Copper": "#8B4513",
}
GPR_COLOR = "#222222"
FADED = "#d0d0d0"
BRUSH_FILL = "rgba(240, 200, 60, 0.25)"
HIGH_FILL = "rgba(192, 57, 43, 0.09)"  # shading for high-GPR months
CUTOFF_COLOR = "#c0392b"
LEGEND_GREY = "#777777"

# the three versions of the index in the GPR file
GPR_MEASURES = {
    "GPR": "GPR (overall)",
    "GPRT": "GPRT (threats)",
    "GPRA": "GPRA (acts)",
}

# big geopolitical events to label on the GPR line
EVENTS = [
    ("2001-09-01", "9/11"),
    ("2003-03-01", "Iraq invasion"),
    ("2014-03-01", "Crimea"),
    ("2022-03-01", "Russia invades Ukraine"),
    ("2023-10-01", "Israel-Hamas war"),
    ("2026-03-01", "US-Iran war begins"),
]
# how high to put each label (pixels above the point) so the 2022/2023 ones don't overlap
EVENT_OFFSET = [-22, -22, -22, -40, -22, -22]

# event buttons: button id -> (label, start, end). about 3 months before to 5 after
EVENT_RANGES = {
    "ev-911": ("9/11", "2001-06-01", "2002-02-01"),
    "ev-iraq": ("Iraq 2003", "2002-12-01", "2003-08-01"),
    "ev-crimea": ("Crimea 2014", "2013-12-01", "2014-08-01"),
    "ev-ukraine": ("Ukraine 2022", "2021-11-01", "2022-07-01"),
}

COUNTRY_NAMES = {
    "CHN": "China",
    "RUS": "Russia",
    "AUS": "Australia",
    "CAN": "Canada",
    "USA": "United States",
    "PER": "Peru",
    "MEX": "Mexico",
    "ZAF": "South Africa",
    "IDN": "Indonesia",
}

GPR_HELP = (
    "Geopolitical Risk index (Caldara & Iacoviello): how often major newspapers "
    "write about wars, terrorism and military tension each month. 100 = the "
    "1985-2019 average, so 200 means twice as much coverage as usual. "
    "GPRT counts only threats (e.g. war threats), GPRA only actual acts (e.g. war starting)."
)
VOL_HELP = (
    "How much a metal's price jumps around within a month: the standard deviation "
    "of its daily % price changes that month. Higher = a bumpier, riskier month."
)

FONT = dict(family="Arial, sans-serif", size=12, color="#333")


def base_layout(fig, height):
    fig.update_layout(
        height=height,
        margin=dict(l=60, r=20, t=70, b=40),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=FONT,
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor="#999", ticks="outside")
    fig.update_yaxes(gridcolor="#eee", linecolor="#999", zeroline=False)
    return fig


def add_title(fig, text, subtitle=""):
    fig.update_layout(
        title=dict(
            text=text,
            x=0.02,
            y=0.97,
            yanchor="top",
            font=dict(size=15, color="#222"),
            subtitle=dict(text=subtitle, font=dict(size=11, color="#595959")),
        )
    )


def empty_figure(height, message):
    fig = base_layout(go.Figure(), height)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=12, color="#595959"),
    )
    return fig


def gpr_cutoff(measure, top_pct):
    # value that marks the top X% of months (over the full date range, not the brush)
    return np.percentile(gpr_monthly[measure], 100 - top_pct)


def in_brush(dates, brush):
    if not brush:
        return pd.Series(True, index=dates.index)
    start, end = pd.to_datetime(brush[0]), pd.to_datetime(brush[1])
    return (dates >= start) & (dates <= end)


def high_gpr_runs(measure, cutoff):
    # group back-to-back high-GPR months into [start, end] blocks so we draw fewer shapes
    runs = []
    for d in gpr_monthly.loc[gpr_monthly[measure] >= cutoff, "date"].sort_values():
        if runs and d == runs[-1][1]:
            runs[-1][1] = d + pd.DateOffset(months=1)
        else:
            runs.append([d, d + pd.DateOffset(months=1)])
    return runs


def trend_slope(x, vol_pct):
    # slope of log(volatility) on GPR, same model as analysis.py
    return np.polyfit(x, np.log(vol_pct), 1)[0]


# ---------------- figures ----------------


def make_timeseries(metals, brush, measure, cutoff, show_events, clicked_month):
    label = GPR_MEASURES[measure]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.4, 0.6],
        subplot_titles=(
            f"Geopolitical Risk index: {label}",
            "Monthly volatility (sd of daily log returns, %)",
        ),
    )
    # subplot titles are annotations, make them smaller than the main title
    fig.update_annotations(font=dict(size=12, color="#555"))

    fig.add_trace(
        go.Scatter(
            x=gpr_monthly["date"],
            y=gpr_monthly[measure],
            name=measure,
            mode="lines+markers",
            line=dict(color=GPR_COLOR, width=1.5),
            marker=dict(size=3, color=GPR_COLOR),
            hovertemplate=measure + ": %{y:.0f}<extra></extra>",
            showlegend=True,
        ),
        row=1,
        col=1,
    )

    # dashed line for the high-GPR cutoff
    fig.add_hline(
        y=cutoff, line=dict(color=CUTOFF_COLOR, dash="dash", width=1), row=1, col=1
    )
    # label goes in the empty space after the last month so it never sits on the line
    fig.add_annotation(
        x=1,
        xshift=10,
        y=cutoff,
        text="high-GPR<br>cutoff",
        showarrow=False,
        xanchor="left",
        yanchor="middle",
        xref="paper",
        align="left",
        font=dict(size=10, color=CUTOFF_COLOR),
    )

    # shade every high-GPR month in the volatility panel.
    # shifted half a month so the band is centered on that month's point.
    # exclude_empty_subplots=False because the metal lines aren't added yet
    half = pd.Timedelta(days=15)
    for start, end in high_gpr_runs(measure, cutoff):
        fig.add_vrect(
            x0=start - half,
            x1=end - half,
            fillcolor=HIGH_FILL,
            line_width=0,
            layer="below",
            row=2,
            col=1,
            exclude_empty_subplots=False,
        )

    if show_events:
        for (d, text), offset in zip(EVENTS, EVENT_OFFSET):
            d = pd.Timestamp(d)
            row = gpr_monthly[gpr_monthly["date"] == d]
            if len(row) == 0:
                continue
            fig.add_annotation(
                x=d,
                y=row[measure].iloc[0],
                text=text,
                showarrow=True,
                arrowhead=0,
                ax=0,
                ay=offset,
                font=dict(size=10),
                row=1,
                col=1,
            )

    ends = []  # (last value, last date, metal) for the end-of-line labels
    for m in metals:
        sub = df[df["commodity"] == m]
        # give every month a row (empty if the metal has no data that month)
        sub = sub.set_index("date").reindex(gpr_monthly["date"]).reset_index()
        has_data = sub["volatility_pct"].notna()

        # the line, with breaks where a month is missing (palladium/platinum 2002-2010)
        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["volatility_pct"],
                name=m,
                mode="lines",
                line=dict(color=COLORS[m], width=1.5),
                legendgroup=m,
                showlegend=False,
                hoverinfo="skip",
            ),
            row=2,
            col=1,
        )

        # the dots + hover. missing months get an invisible dot that says "no data",
        # otherwise the shared hover would show the value from the month next to it
        hover = [
            f"{m}: {v:.2f}%" if ok else f"{m}: no data"
            for v, ok in zip(sub["volatility_pct"], has_data)
        ]
        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["volatility_pct"].interpolate(limit_direction="both"),
                name=m,
                mode="markers",
                marker=dict(size=3, color=COLORS[m], opacity=np.where(has_data, 1, 0)),
                legendgroup=m,
                showlegend=False,
                hovertext=hover,
                hovertemplate="%{hovertext}<extra></extra>",
            ),
            row=2,
            col=1,
        )
        last = sub.dropna(subset=["volatility_pct"]).iloc[-1]
        ends.append((last["volatility_pct"], last["date"], m))

        # legend trace connecting lines+markers

        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                name=m,
                mode="lines+markers",
                line=dict(color=COLORS[m], width=1.5),
                legendgroup=m,
                marker=dict(size=3, color=COLORS[m], opacity=np.where(has_data, 1, 0)),
                showlegend=True,
                hoverinfo="skip",
            ),
            row=2,
            col=1,
        )

    #

    # label the end of each line so you don't need the legend. // if enough metals selected, they don't line up with the lines
    # if two lines end at almost the same value, push the upper label up so they don't overlap
    # if metals:
    #     gap = 0.07 * df[df["commodity"].isin(metals)]["volatility_pct"].max()
    # prev_y = None
    # for y, d, m in sorted(ends):
    #     if prev_y is not None and y < prev_y + gap:
    #         y = prev_y + gap
    #     fig.add_annotation(x=d, y=y, text=m, showarrow=False, xanchor="left", xshift=4,
    #                        font=dict(size=10, color="#333"), row=2, col=1)
    #     prev_y = y

    if brush:
        fig.add_vrect(
            x0=brush[0],
            x1=brush[1],
            fillcolor=BRUSH_FILL,
            line_width=0,
            row="all",
            col=1,
        )

    if clicked_month:
        fig.add_vline(x=clicked_month, line=dict(color="#555", width=1, dash="dot"))

    base_layout(fig, 500)
    add_title(
        fig,
        "When does geopolitical risk spike, and does volatility follow?",
        "Red bands = high-GPR months. Drag across the chart to pick a date range.",
    )
    # "x unified" = one tooltip per panel listing every line for that month
    # remove plotly's dotted drag boxes whenever the date range changes, the yellow band
    # shows the range instead (otherwise old boxes stay after clicking an event button)
    fig.update_layout(
        dragmode="select",
        selectdirection="h",
        hovermode="x unified",
        uirevision="ts",
        selections=[],
        selectionrevision=str(brush),
        margin=dict(t=95, l=10),
        legend=dict(
            orientation="v",
            xref="container",
            xanchor="right",
            yref="paper",
            x=1,
            y=0,
            yanchor="bottom",
            traceorder="grouped",
            entrywidth=0.1,
            entrywidthmode="fraction",
        ),
    )
    fig.update_xaxes(
        range=[
            df["date"].min() - pd.Timedelta(days=60),
            df["date"].max() + pd.Timedelta(days=60),
        ],
        hoverformat="%b %Y",
    )
    fig.update_yaxes(title_text=measure, row=1, col=1)
    fig.update_yaxes(title_text="volatility (%)", row=2, col=1)
    return fig


def make_scatter(metals, brush, measure, log_y, show_trend, clicked_month):
    fig = go.Figure()

    # months outside the brush stay as faded grey context (drawn first so they sit underneath)
    if brush:
        out = df[df["commodity"].isin(metals) & ~in_brush(df["date"], brush)]
        fig.add_trace(
            go.Scatter(
                x=out[measure],
                y=out["volatility_pct"],
                mode="markers",
                marker=dict(size=5, color=FADED, opacity=0.6),
                name="outside date range",
                hoverinfo="skip",
            )
        )

    for m in metals:
        sub = df[df["commodity"] == m]
        inside = sub[in_brush(sub["date"], brush)]
        fig.add_trace(
            go.Scatter(
                x=inside[measure],
                y=inside["volatility_pct"],
                mode="markers",
                name=m,
                # all 26 years: small and see-through so dense areas don't form a blob.
                # a picked date range: fewer points, so make them bigger and solid
                marker=dict(
                    size=9 if brush else 6,
                    color=COLORS[m],
                    opacity=0.95 if brush else 0.45,
                    line=dict(color="white", width=1 if brush else 0.5),
                ),
                customdata=np.stack(
                    [
                        inside["date"].dt.strftime("%b %Y"),
                        inside["date"].dt.strftime("%Y-%m-01"),
                    ],
                    axis=1,
                ),
                hovertemplate=m
                + "<br>%{customdata[0]}<br>"
                + measure
                + ": %{x:.0f}<br>volatility: %{y:.2f}%<extra></extra>",
            )
        )

        # simple least squares line for each metal (on log vol if the axis is log).
        # the fit is on GPR itself, so on the log x-axis the line can look slightly curved
        if show_trend and len(inside) > 5:
            y = np.log(inside["volatility_pct"]) if log_y else inside["volatility_pct"]
            slope, intercept = np.polyfit(inside[measure], y, 1)
            xs = np.geomspace(inside[measure].min(), inside[measure].max(), 50)
            ys = intercept + slope * xs
            if log_y:
                ys = np.exp(ys)
            # white halo first, then the colored line on top
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=dict(color="white", width=6),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=dict(color=COLORS[m], width=3.5),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    fig.data = sorted(fig.data, key=lambda t: t.mode == "lines")

    # ring the clicked month for every metal so you can compare them
    if clicked_month:
        hit = df[
            (df["date"] == pd.Timestamp(clicked_month)) & (df["commodity"].isin(metals))
        ]
        fig.add_trace(
            go.Scatter(
                x=hit[measure],
                y=hit["volatility_pct"],
                mode="markers",
                marker=dict(
                    size=16, color="rgba(0,0,0,0)", line=dict(color="black", width=2)
                ),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    base_layout(fig, 420)
    y_note = "log scale" if log_y else "linear scale"
    # add_title(fig, "Do metals get shakier when GPR spikes?",
    #           f"One dot = one metal-month. x: {measure} (log scale), y: volatility ({y_note})")
    add_title(fig, "Do metals get shakier when GPR spikes?")
    fig.update_layout(
        xaxis_title=f"{measure} index (log scale)",
        yaxis_title="volatility (%)",
        legend=dict(orientation="h", y=-0.32, x=0),
        hovermode="closest",
        margin=dict(t=50, b=100),
    )
    # only a few round ticks, the default log ticks (2, 3, 4, ...) are too crowded
    fig.update_xaxes(type="log", tickvals=[25, 50, 100, 200, 400, 800])
    if log_y:
        fig.update_yaxes(type="log", tickvals=[0.25, 0.5, 1, 2, 4, 8])
    return fig


def make_boxplot(metals, brush, measure, cutoff, log_y=False):
    sub = df[df["commodity"].isin(metals)]
    sub = sub[in_brush(sub["date"], brush)]
    fig = go.Figure()

    for m in metals:
        msub = sub[sub["commodity"] == m]
        for group, is_high in [("normal months", False), ("high-GPR months", True)]:
            g = msub[(msub[measure] >= cutoff) == is_high]
            fill = COLORS[m] if is_high else "white"
            fig.add_trace(
                go.Box(
                    x=[m] * len(g),
                    y=g["volatility_pct"],
                    name=group,
                    offsetgroup=group,
                    showlegend=False,
                    marker=dict(color=COLORS[m], size=4),
                    line=dict(color=COLORS[m], width=1.5),
                    fillcolor=fill,
                    boxpoints="outliers",
                    # outliers smaller and lighter than the boxes so they don't pull the eye
                    marker_opacity=0.6,
                    hovertemplate=m
                    + " - "
                    + group
                    + f" (n={len(g)})<br>%{{y:.2f}}%<extra></extra>",
                )
            )

        # ratio label above each metal: high-GPR median / normal median
        hi = msub[msub[measure] >= cutoff]["volatility_pct"]
        lo = msub[msub[measure] < cutoff]["volatility_pct"]
        if len(hi) > 0 and len(lo) > 0:
            fig.add_annotation(
                x=m,
                y=1.0,
                yref="paper",
                yanchor="bottom",
                showarrow=False,
                text=f"<b>{hi.median() / lo.median():.2f}x</b>",
                font=dict(size=12, color="#333"),
            )

    # legend in neutral grey so it doesn't look like it belongs to one metal
    # say what the numbers above the boxes are
    if any(a.text.startswith("<b>") for a in fig.layout.annotations):
        fig.add_annotation(
            x=0,
            y=1.0,
            xref="paper",
            yref="paper",
            xanchor="right",
            yanchor="bottom",
            xshift=-8,
            showarrow=False,
            text="high ÷ normal<br>median:",
            font=dict(size=10, color="#595959"),
            align="right",
        )

    for group, fill in [("normal months", "white"), ("high-GPR months", LEGEND_GREY)]:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name=group,
                marker=dict(
                    symbol="square",
                    size=13,
                    color=fill,
                    line=dict(color=LEGEND_GREY, width=1.5),
                ),
            )
        )

    if len(sub) > 0 and (sub[measure] >= cutoff).sum() == 0:
        fig.add_annotation(
            text="No high-GPR months in this date range",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=12, color=CUTOFF_COLOR, weight="bold"),
        )
        fig.update_traces(opacity=0.3)

    base_layout(fig, 420)
    # add_title(fig, "Is volatility higher in high-GPR months?",
    #           "Label = high-GPR median ÷ normal median (above 1 = more volatile)")
    # pad the x-axis when only 1-2 metals are picked so a box can't fill the whole chart
    add_title(fig, "Is volatility higher in high-GPR months?")
    pad = max(0.5, (3 - len(metals)) / 2 + 0.5)
    fig.update_layout(
        boxmode="group",
        boxgap=0.3,
        boxgroupgap=0.15,
        yaxis_title="volatility (%)",
        legend=dict(orientation="h", y=-0.12, x=0),
        margin=dict(t=60, b=80, l=95),  # room for the "high ÷ normal" label
    )
    fig.update_xaxes(range=[-pad, len(metals) - 1 + pad])
    # same log toggle as the scatterplot, so one extreme month doesn't squash the boxes
    if log_y:
        fig.update_yaxes(type="log", tickvals=[0.25, 0.5, 1, 2, 4, 8])
    return fig


def make_heatmap(metals, brush):
    if len(metals) < 2:
        return empty_figure(420, "pick at least two metals to compare")
    sub = df[df["commodity"].isin(metals) & in_brush(df["date"], brush)]
    wide = sub.pivot(index="date", columns="commodity", values="volatility_pct")[metals]
    corr = wide.corr()

    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=metals,
            y=metals,
            colorscale="Blues",
            zmin=0,
            zmax=1,  # one hue, light = weak, dark = strong
            texttemplate="%{z:.2f}",
            textfont=dict(size=12),
            xgap=2,
            ygap=2,
            colorbar=dict(title=dict(text="r", side="top"), thickness=10, len=0.8),
            hovertemplate="%{y} & %{x}<br>r = %{z:.2f}<extra></extra>",
        )
    )
    base_layout(fig, 420)
    # add_title(fig, "Do the metals get shaky at the same time?",
    #           f"Correlation of monthly volatility, {len(wide)} months in range")
    add_title(fig, "Do the metals get shaky at the same time?")
    fig.update_layout(margin=dict(l=80, r=20, t=50, b=40))
    fig.update_xaxes(showline=False, ticks="")
    fig.update_yaxes(autorange="reversed", showgrid=False, showline=False)
    return fig


def summary_numbers(metals, brush, measure, cutoff):
    # the 4 numbers in the strip above the charts, for the current date range
    months = gpr_monthly[in_brush(gpr_monthly["date"], brush)]
    n_high = int((months[measure] >= cutoff).sum())
    sub = df[df["commodity"].isin(metals) & in_brush(df["date"], brush)]

    best_ratio, ratio_metal = None, None
    best_slope, slope_metal = None, None
    for m in metals:
        msub = sub[sub["commodity"] == m]
        hi = msub[msub[measure] >= cutoff]["volatility_pct"]
        lo = msub[msub[measure] < cutoff]["volatility_pct"]
        if len(hi) > 0 and len(lo) > 0:
            ratio = hi.median() / lo.median()
            if best_ratio is None or ratio > best_ratio:
                best_ratio, ratio_metal = ratio, m
        if len(msub) > 5:
            slope = trend_slope(msub[measure], msub["volatility_pct"])
            if best_slope is None or abs(slope) > abs(best_slope):
                best_slope, slope_metal = slope, m

    if len(months):
        range_text = f"{months['date'].min():%b %Y} - {months['date'].max():%b %Y}"
    else:
        range_text = "no months in range"

    cards = [
        (str(len(months)), "months shown", range_text, None),
        (str(n_high), "high-GPR months", f"{measure} ≥ {cutoff:.0f}", None),
    ]
    if ratio_metal:
        note = f"high-GPR median = {best_ratio:.2f}x normal"
        if best_ratio < 1:
            note += " (none rise, this one falls least)"
        cards.append(
            (
                ratio_metal,
                "biggest volatility rise in high-GPR months",
                note,
                ratio_metal,
            )
        )
    else:
        cards.append(
            (
                "-",
                "biggest volatility rise in high-GPR months",
                "needs high-GPR and normal months in range",
                None,
            )
        )
    if slope_metal:
        # per +10 points, because over short date ranges the slope can be big
        # and per +100 would always come out near -100%
        pct = (np.exp(best_slope * 10) - 1) * 100
        cards.append(
            (
                slope_metal,
                "steepest trend",
                f"{pct:+.1f}% volatility per +10 {measure}",
                slope_metal,
            )
        )
    else:
        cards.append(("-", "steepest trend", "needs more months", None))
    return cards


def make_summary(cards):
    out = []
    for value, label, note, metal in cards:
        value_div = [value]
        if metal:
            # small color dot so the metal name can stay in normal text color
            value_div = [
                html.Span(className="swatch", style={"background": COLORS[metal]}),
                value,
            ]
        out.append(
            html.Div(
                [
                    html.Div(label, className="stat-label"),
                    html.Div(value_div, className="stat-value"),
                    html.Div(note, className="stat-note"),
                ],
                className="stat-card",
            )
        )
    return out


def make_country_timeseries(code, measure):
    col = "GPRC_" + code
    label = "Volatility" if measure == "volatility_pct" else "Returns"
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=(
            f"Country GPR: {COUNTRY_NAMES[code]}",
            f"Gold Monthly {label}",
        ),
    )
    fig.update_annotations(font=dict(size=12, color="#555"))
    fig.add_trace(
        go.Scatter(
            x=country_df["date"],
            y=country_df[col],
            mode="lines",
            line=dict(color=GPR_COLOR, width=1.5),
            showlegend=False,
            hovertemplate="%{x|%b %Y}<br>%{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=country_df["date"],
            y=country_df[measure],
            mode="lines",
            line=dict(color=COLORS["Gold"], width=1.5),
            showlegend=False,
            hovertemplate="%{x|%b %Y}<br>%{y:.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )
    base_layout(fig, 440)
    add_title(
        fig, f"Does risk in {COUNTRY_NAMES[code]} move with gold's {label.lower()}?"
    )
    fig.update_layout(margin=dict(t=80))
    fig.update_yaxes(title_text="share of articles (%)", row=1, col=1)
    fig.update_yaxes(title_text=label.lower(), row=2, col=1)
    return fig


def make_country_bars(selected, measure):
    rows = []
    for code in COUNTRY_NAMES:
        col = "GPRC_" + code
        if col in country_df.columns:
            r = country_df[col].corr(country_df[measure])
            rows.append((COUNTRY_NAMES[code], code, r))
    bars = pd.DataFrame(rows, columns=["country", "code", "r"]).sort_values("r")

    colors = [COLORS["Gold"] if c == selected else "#9e9e9e" for c in bars["code"]]
    fig = go.Figure(
        go.Bar(
            x=bars["r"],
            y=bars["country"],
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}: r = %{x:.2f}<extra></extra>",
        )
    )
    label = (
        "gold volatility" if measure == "volatility_pct" else "gold's monthly return"
    )
    base_layout(fig, 440)
    add_title(
        fig,
        f"Which producer's risk lines up most with {label}?",
        "Pearson correlation, " + DATE_RANGE,
    )
    fig.update_layout(xaxis_title="Pearson r", margin=dict(l=100, t=80))
    fig.add_vline(x=0, line=dict(color="#999", width=1))
    return fig


# ---------------- layout ----------------

app = Dash(__name__)
app.title = "Geopolitical Risk & Precious Metals"


def help_icon(text):
    # "?" circle, the text shows up when you hover over it
    # return html.Span("?", title=text, className="help")
    return html.Details(
        [
            html.Summary(
                "?",
                className="help",
                style={"display": "inline-block", "cursor": "pointer"},
            ),
            html.Div(
                text,
                className="small-text",
                style={
                    "position": "absolute",
                    "left": "100%",
                    "top": 0,
                    "marginLeft": "6px",
                    "width": "220px",
                    "padding": "8px",
                    "background": "white",
                    "border": "1px solid #bbb",
                    "borderRadius": "4px",
                    "zIndex": 20,
                    "textAlign": "left",
                    "textTransform": "none",
                    "fontWeight": "normal",
                },
            ),
        ],
        style={"display": "inline-block", "position": "relative"},
    )


def card(graph_id, flex=1):
    return html.Div(
        dcc.Graph(
            id=graph_id,
            config={
                "displaylogo": False,
                "showAxisDragHandles": False,
                "modeBarButtonsToRemove": [
                    "lasso2d",
                ],
            },
        ),
        className="card",
        style={"flex": flex},
    )


controls = html.Div(
    [
        html.H4("Controls"),
        html.Div(["GPR measure", help_icon(GPR_HELP)], className="control-label"),
        dcc.Dropdown(
            id="measure-gpr",
            value="GPR",
            clearable=False,
            options=[{"label": v, "value": k} for k, v in GPR_MEASURES.items()],
        ),
        html.Div(
            ["Metals (monthly volatility", help_icon(VOL_HELP), ")"],
            className="control-label",
        ),
        dcc.Checklist(
            id="metals",
            options=METALS,
            value=["Gold", "Silver", "Palladium"],
            labelStyle={"display": "block"},
        ),
        # html.Div("High-GPR months = top ...", className="control-label"),
        html.Div("Top X% of GPR values : high GPR cutoff", className="control-label"),
        dcc.Slider(
            id="cutoff",
            min=5,
            max=30,
            step=5,
            value=10,
            marks={v: f"{v}%" for v in [5, 10, 15, 20, 25, 30]},
            updatemode="drag",
        ),
        html.Div(id="cutoff-text", className="small-text", style={"marginTop": "10px"}),
        html.Div("Timeline Options", className="control-label"),
        dcc.Checklist(
            id="options",
            options=[{"label": "event labels", "value": "events"}],
            value=["events"],
            labelStyle={"display": "block"},
        ),
        html.Div("Scatter & Boxplot Options", className="control-label"),
        dcc.Checklist(
            id="scatter-options",
            options=[
                {"label": "trend lines", "value": "trend"},
                {"label": "log volatility axis", "value": "log"},
            ],
            value=["trend", "log"],
            labelStyle={"display": "block"},
        ),
        html.Div("Date range", className="control-label"),
        html.Div(
            [
                html.Div("From", className="small-text range-label"),
                dcc.Dropdown(
                    id="start-month",
                    options=MONTH_OPTIONS,
                    value=FIRST_MONTH,
                    clearable=False,
                    style={"flex": 1},
                ),
            ],
            className="range-row",
        ),
        html.Div(
            [
                html.Div("To", className="small-text range-label"),
                dcc.Dropdown(
                    id="end-month",
                    options=MONTH_OPTIONS,
                    value=LAST_MONTH,
                    clearable=False,
                    style={"flex": 1},
                ),
            ],
            className="range-row",
        ),
        # html.Div(id="brush-text", className="small-text"),
        html.Div(
            [
                html.Button(label, id=key, n_clicks=0, className="event-btn")
                for key, (label, start, end) in EVENT_RANGES.items()
            ],
            className="event-buttons",
        ),
        html.Button(
            "Clear date range", id="clear-brush", n_clicks=0, className="clear-btn"
        ),
        html.P(
            "Pick From / To months, drag across the time series, or use the event buttons "
            "to set the date range. "
            "Click a point in the scatterplot to mark that month everywhere.",
            className="small-text",
            style={"marginTop": "20px"},
        ),
    ],
    className="controls",
)

main_tab = html.Div(
    [
        controls,
        html.Div(
            [
                html.Details(
                    [
                        html.Summary("", className="summary-toggle"),
                        html.Div(id="summary", className="summary-strip"),
                    ],
                    open=True,
                ),
                card("timeseries"),
                html.Div(
                    [
                        card("scatter", 1.2),
                        card("boxplot", 1.2),
                        card("heatmap", 0.9),
                    ],
                    className="card-row",
                ),
            ],
            className="main-area",
        ),
    ],
    className="tab-body",
)

tabs = [
    dcc.Tab(
        label="Main dashboard",
        children=main_tab,
        className="tab",
        selected_className="tab--selected",
    )
]

if country_df is not None:
    country_tab = html.Div(
        [
            html.Div(
                [
                    html.H4("Controls"),
                    html.Div("Country", className="control-label"),
                    dcc.Dropdown(
                        id="country",
                        value="RUS",
                        clearable=False,
                        options=[
                            {"label": v, "value": k}
                            for k, v in COUNTRY_NAMES.items()
                            if "GPRC_" + k in country_df.columns
                        ],
                    ),
                    html.Div("Compare with", className="control-label"),
                    dcc.RadioItems(
                        id="measure",
                        value="volatility_pct",
                        options=[
                            {"label": "gold volatility", "value": "volatility_pct"},
                            {"label": "gold monthly return", "value": "month_ret"},
                        ],
                        labelStyle={"display": "block"},
                    ),
                    html.P(
                        "Country GPR is the share of newspaper articles about geopolitical "
                        "risk that mention that country. These are the 9 biggest gold producers.",
                        className="small-text",
                        style={"marginTop": "20px"},
                    ),
                ],
                className="controls",
            ),
            html.Div(
                [
                    html.Div(
                        [card("country-ts"), card("country-bars")], className="card-row"
                    ),
                ],
                className="main-area",
            ),
        ],
        className="tab-body",
    )
    tabs.append(
        dcc.Tab(
            label="Country view (gold)",
            children=country_tab,
            className="tab",
            selected_className="tab--selected",
        )
    )


# ---- about tab ----
counts = (
    df.groupby("commodity")
    .agg(rows=("date", "size"), first=("date", "min"), last=("date", "max"))
    .reindex(METALS)
)
counts_table = html.Table(
    [
        html.Tr(
            [
                html.Th("metal"),
                html.Th("metal-months"),
                html.Th("first month"),
                html.Th("last month"),
            ]
        ),
    ]
    + [
        html.Tr(
            [
                html.Td(m),
                html.Td(int(r["rows"])),
                html.Td(f"{r['first']:%b %Y}"),
                html.Td(f"{r['last']:%b %Y}"),
            ]
        )
        for m, r in counts.iterrows()
    ]
    + [
        html.Tr(
            [
                html.Td(html.B("total")),
                html.Td(html.B(len(df))),
                html.Td(""),
                html.Td(""),
            ]
        ),
    ],
    className="counts-table",
)

about_tab = html.Div(
    html.Div(
        [
            html.H3("Where the data comes from"),
            html.Ul(
                [
                    html.Li(
                        [
                            "Metal prices: daily futures closing prices from Yahoo Finance, via the Kaggle "
                            "dataset ",
                            html.A(
                                "precious-metals-data",
                                href="https://www.kaggle.com/datasets/guillemservera/precious-metals-data",
                                target="_blank",
                            ),
                            " up to 2024-06-24, and downloaded with the yfinance Python package after that. "
                            "Tickers GC=F (gold), SI=F (silver), PA=F (palladium), PL=F (platinum), "
                            "HG=F (copper).",
                        ]
                    ),
                    html.Li(
                        "The two price sources overlap in Jan-Jun 2024. Silver, palladium, platinum and "
                        "copper match exactly. Gold's closes differ by up to $23 (yfinance is higher, "
                        "probably a different futures contract roll), so the one gold return that goes "
                        "from a Kaggle price to a yfinance price (Jun 25, 2024) is dropped."
                    ),
                    html.Li(
                        [
                            "Geopolitical risk: the GPR index by Caldara & Iacoviello, ",
                            html.A(
                                "matteoiacoviello.com/gpr.htm",
                                href="https://www.matteoiacoviello.com/gpr.htm",
                                target="_blank",
                            ),
                            ". It counts newspaper articles about wars, terrorism and military tension each "
                            "month (100 = the 1985-2019 average). GPRT only counts articles about threats, "
                            "GPRA only counts articles about acts that actually happened. The country tab "
                            "uses the country versions (GPRC_ columns).",
                        ]
                    ),
                ]
            ),
            html.H3("How volatility is computed"),
            html.Ul(
                [
                    html.Li(
                        "Daily log return = log(close today) - log(close on the previous trading day), "
                        "computed separately for each metal."
                    ),
                    html.Li(
                        "Monthly volatility = sample standard deviation of the daily log returns in that "
                        "calendar month, shown in %. Example: 1.5% means a typical day moved about 1.5%."
                    ),
                    html.Li(
                        [
                            "7-day gap rule: a return is only kept if the two trading days are at most 7 "
                            "calendar days apart. Palladium and platinum have 43 gaps of 8 to 78 days in "
                            "2002-2010 (missing data in the source). A return across a two-month hole is not "
                            "a daily return and would make volatility look much bigger than it was. 7 days "
                            "still keeps the 9/11 market closure (Sep 10 -> Sep 17, 2001)."
                        ]
                    ),
                    html.Li(
                        "15-return minimum: months with fewer than 15 daily returns are dropped, because "
                        "a standard deviation from a handful of days isn't reliable."
                    ),
                    html.Li(
                        "Start date: Sep 2000, the first full month where all five metals have data "
                        "(gold, silver and copper only start on 2000-08-30). End: Oct 2026, the last "
                        "full month with both prices and GPR."
                    ),
                    html.Li(
                        "High-GPR months: the top X% of months by the chosen GPR measure over the whole "
                        f"{DATE_RANGE} period (the slider sets X). The cutoff does not change when you brush."
                    ),
                ]
            ),
            html.H3("Final data"),
            html.P(
                "Each row is one metal in one month, joined to that month's GPR, GPRT and GPRA values."
            ),
            counts_table,
        ],
        className="about card",
    ),
    className="about-wrap",
)

tabs.append(
    dcc.Tab(
        label="About the data",
        children=about_tab,
        className="tab",
        selected_className="tab--selected",
    )
)

app.layout = html.Div(
    [
        html.Div(
            [
                html.H2("Geopolitical Risk & Precious Metals"),
                html.Div(
                    "How do five metal futures markets behave when geopolitical risk spikes? "
                    f"Monthly data, {DATE_RANGE}.",
                    className="subtitle",
                ),
            ],
            className="header",
        ),
        dcc.Tabs(tabs, className="tabs"),
        dcc.Store(id="brush-store"),
        dcc.Store(id="click-store"),
    ],
    className="page",
)


# ---------------- callbacks ----------------


def snap_to_months(start, end):
    # turn any two dates into [first month, last month] that fall inside them,
    # so the dropdowns, the text and the charts all agree on which months are in
    months = [d for d in ALL_MONTHS if pd.Timestamp(start) <= d <= pd.Timestamp(end)]
    if not months:
        return None
    return [f"{months[0]:%Y-%m-%d}", f"{months[-1]:%Y-%m-%d}"]


def brush_output(brush):
    # what update_brush returns: the stored range + the two dropdown values.
    # the full range is stored as None (= no brush)
    if brush is None or brush == [FIRST_MONTH, LAST_MONTH]:
        return None, FIRST_MONTH, LAST_MONTH
    return brush, brush[0], brush[1]


# the date range can be set 4 ways (dropdowns, dragging, event buttons, clear button).
# they all go through this one callback so the dropdowns always show the current range
@app.callback(
    Output("brush-store", "data"),
    Output("start-month", "value"),
    Output("end-month", "value"),
    Input("timeseries", "selectedData"),
    Input("clear-brush", "n_clicks"),
    Input("ev-911", "n_clicks"),
    Input("ev-iraq", "n_clicks"),
    Input("ev-crimea", "n_clicks"),
    Input("ev-ukraine", "n_clicks"),
    Input("start-month", "value"),
    Input("end-month", "value"),
    State("brush-store", "data"),
)
def update_brush(
    selected, n_clear, n_911, n_iraq, n_crimea, n_ukraine, start, end, current
):
    if ctx.triggered_id == "clear-brush":
        return brush_output(None)
    # event buttons work the same as brushing that date range
    if ctx.triggered_id in EVENT_RANGES:
        label, ev_start, ev_end = EVENT_RANGES[ctx.triggered_id]
        return brush_output(snap_to_months(ev_start, ev_end))
    if ctx.triggered_id in ["start-month", "end-month"]:
        # if someone picks a From after the To, just swap them
        if start > end:
            start, end = end, start
        return brush_output([start, end])
    if ctx.triggered_id == "timeseries" and selected and "range" in selected:
        # range key is "x" or "x2" depending on which panel you dragged on
        for key, val in selected["range"].items():
            if key.startswith("x"):
                brush = snap_to_months(val[0], val[1])
                if brush:
                    return brush_output(brush)
    return brush_output(current)


@app.callback(
    Output("click-store", "data"),
    Input("scatter", "clickData"),
    Input("clear-brush", "n_clicks"),
)
def update_click(click, n_clicks):
    if ctx.triggered_id == "clear-brush" or not click:
        return None
    point = click["points"][0]
    if "customdata" in point:
        return point["customdata"][1]
    return None


@app.callback(
    Output("timeseries", "figure"),
    Output("scatter", "figure"),
    Output("boxplot", "figure"),
    Output("heatmap", "figure"),
    Output("summary", "children"),
    # Output("brush-text", "children"),
    Output("cutoff-text", "children"),
    Input("metals", "value"),
    Input("measure-gpr", "value"),
    Input("cutoff", "value"),
    Input("options", "value"),
    Input("scatter-options", "value"),
    Input("brush-store", "data"),
    Input("click-store", "data"),
)
def update_main(metals, measure, top_pct, options, scatter_options, brush, clicked):
    metals = [m for m in METALS if m in (metals or [])]  # keep a fixed order
    options = options or []
    cutoff = gpr_cutoff(measure, top_pct)

    ts = make_timeseries(metals, brush, measure, cutoff, "events" in options, clicked)
    sc = make_scatter(
        metals,
        brush,
        measure,
        "log" in scatter_options,
        "trend" in scatter_options,
        clicked,
    )
    if metals:
        bx = make_boxplot(metals, brush, measure, cutoff, "log" in scatter_options)
    else:
        bx = empty_figure(420, "pick at least one metal")
    hm = make_heatmap(metals, brush)
    summary = make_summary(summary_numbers(metals, brush, measure, cutoff))

    # removed because led to redundancy + clutter
    # if brush:
    #    s, e = pd.to_datetime(brush[0]), pd.to_datetime(brush[1])
    #    n = int(in_brush(gpr_monthly["date"], brush).sum())
    #    brush_text = f"{s:%b %Y} - {e:%b %Y} ({n} months)"
    # else:
    # brush_text = f"all months ({DATE_RANGE})"

    n_high = int((gpr_monthly[measure] >= cutoff).sum())
    cutoff_text = f"{measure} >= {cutoff:.0f}  ({n_high} months)"
    return ts, sc, bx, hm, summary, cutoff_text


if country_df is not None:

    @app.callback(
        Output("country-ts", "figure"),
        Output("country-bars", "figure"),
        Input("country", "value"),
        Input("measure", "value"),
    )
    def update_country(code, measure):
        return make_country_timeseries(code, measure), make_country_bars(code, measure)


if __name__ == "__main__":
    app.run(debug=False)
