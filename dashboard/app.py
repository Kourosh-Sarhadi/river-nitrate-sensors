"""Interactive explorer of the river nitrate results.

Run from the repository root:
    streamlit run dashboard/app.py
"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
FIGURES = Path(__file__).parent.parent / "results" / "figures"
# the sensor line is mid-grey so that it shows on both the light and the dark theme
COLORS = {"Sensor": "#8a8a8a", "WRTDS": "#257de0", "XGBoost": "#f47230", "LSTM": "#00b894",
          "XGBoost (site held out)": "#f6a36f", "LSTM (site held out)": "#6fd4bd"}
US_STATES = "https://cdn.jsdelivr.net/npm/vega-datasets@v1.29.0/data/us-10m.json"
FLAGS = {"ok": "storm events analysed", "regulated_or_tidal": "flow driven by tides, pumps, gates or locks",
         "too_few_events": "too few storm events"}

st.set_page_config(page_title="River nitrate from high-frequency sensors", layout="wide")


@st.cache_data
def load():
    sites = pd.read_csv(DATA / "sites.csv", index_col="site")
    daily = pd.read_parquet(DATA / "daily.parquet")
    events = pd.read_csv(DATA / "events.csv", index_col="event", parse_dates=["start", "peak", "end"])
    loops = pd.read_parquet(DATA / "event_loops.parquet")
    metrics = pd.read_csv(DATA / "model_metrics.csv")
    return sites, daily, events, loops, metrics


sites, daily, events, loops, metrics = load()
names = sites.monitoring_location_name.str.title()

st.sidebar.header("Site")
groups = {"model": "Modelling set (31)", "large": "Large rivers (10)", "no_area": "Springs and canals (11)"}
group = st.sidebar.radio("Group", list(groups), format_func=groups.get)
choices = sites.index[sites.group == group]
site = st.sidebar.selectbox("River", choices, format_func=lambda s: f"{names[s]} ({sites.state_name[s]})")
s = sites.loc[site]
area = "no defined basin" if pd.isna(s.area_km2) else f"{s.area_km2:,.0f} km²"
st.sidebar.markdown(f"**{site}**  \nArea: {area}  \nMean nitrate: {s.mean_no3:.2f} mg/L  \n"
                    f"Events: {FLAGS.get(s.event_flag, s.event_flag)}")

st.title("River nitrate from high-frequency sensors")
st.markdown("Daily and 15-minute nitrate (mg/L as N) from 52 USGS sensor sites: storm behaviour, "
            "daily prediction with WRTDS, XGBoost and a regional LSTM, and annual load error.")
record, storms, overview, findings = st.tabs(["Record and models", "Storm events", "All sites", "Key findings"])

with record:
    d = daily[daily.site == site].set_index("date")
    years = sorted(d.index.year.unique())
    span = st.select_slider("Years", options=years, value=(years[-3] if len(years) > 2 else years[0], years[-1]))
    d = d[(d.index.year >= span[0]) & (d.index.year <= span[1])]
    available = [m for m in COLORS if m != "Sensor" and m in d and d[m].notna().any()]
    if available:
        shown = st.multiselect("Models", available, default=[m for m in available if "held out" not in m])
    else:
        shown = []
        st.caption("Model predictions exist only for the 31 rivers of the modelling set, which have basin "
                   "weather and attributes. This chart shows the sensor record.")
    long = d[["no3_mgl", *shown]].rename(columns={"no3_mgl": "Sensor"}).reset_index() \
        .melt("date", var_name="series", value_name="nitrate")
    series = ["Sensor", *shown]
    scale = alt.Scale(domain=series, range=[COLORS[k] for k in series])
    base = alt.Chart(long).encode(
        x=alt.X("date:T", title=None), y=alt.Y("nitrate:Q", title="Nitrate (mg/L as N)"),
        color=alt.Color("series:N", scale=scale, legend=alt.Legend(orient="top", title=None)),
        tooltip=["date:T", "series:N", alt.Tooltip("nitrate:Q", format=".2f")])
    # models first, the sensor record drawn on top of them
    chart = (base.transform_filter(alt.datum.series != "Sensor").mark_line(strokeWidth=1.2)
             + base.transform_filter(alt.datum.series == "Sensor").mark_line(strokeWidth=1.6)).properties(height=320)
    q = alt.Chart(d.reset_index()).mark_area(color="#9dc8f7").encode(
        x=alt.X("date:T", title=None), y=alt.Y("q_m3s:Q", title="Discharge (m³/s)"),
        tooltip=["date:T", alt.Tooltip("q_m3s:Q", format=".1f")]).properties(height=120)
    st.altair_chart(alt.vconcat(q, chart).resolve_scale(x="shared"), use_container_width=True)
    if group == "model":
        st.caption("WRTDS, XGBoost and LSTM were trained on earlier years; the last three years of each record "
                   "and the hidden 2-8 week blocks were never used for training. 'Site held out' predictions "
                   "come from models that never saw this river.")
        m = metrics[metrics.site == site].pivot_table(index="model", columns="test", values="KGE")
        st.dataframe(m.round(2), use_container_width=False)

with storms:
    ev = events[events.site == site]
    if ev.empty:
        st.info(f"No storm events for this site: {FLAGS.get(s.event_flag, s.event_flag)}.")
    else:
        left, right = st.columns([1, 1])
        with left:
            scat = alt.Chart(ev.reset_index()).mark_circle(size=40, color="#257de0", opacity=0.6).encode(
                x=alt.X("hi:Q", title="Hysteresis index (> 0 clockwise)", scale=alt.Scale(domain=[-1, 1])),
                y=alt.Y("fi:Q", title="Flushing index (> 0 flushing)", scale=alt.Scale(domain=[-1, 1])),
                tooltip=["event", "peak:T", alt.Tooltip("hi:Q", format=".2f"), alt.Tooltip("fi:Q", format=".2f"),
                         "season"]).properties(height=360, title=f"{len(ev)} storm events")
            st.altair_chart(scat, use_container_width=True)
        with right:
            pick = st.selectbox("Event", ev.index[::-1], format_func=lambda i: (
                f"{ev.peak[i]:%Y-%m-%d}  HI {ev.hi[i]:+.2f}  FI {ev.fi[i]:+.2f}"))
            lp = loops[loops.event == pick].assign(limb=lambda x: x.after_peak.map({False: "rising", True: "falling"}))
            loop = alt.Chart(lp).mark_line(point=alt.OverlayMarkDef(size=12)).encode(
                x=alt.X("q_m3s:Q", title="Discharge (m³/s)"), y=alt.Y("no3_mgl:Q", title="Nitrate (mg/L)",
                                                                     scale=alt.Scale(zero=False)),
                order="time:T", color=alt.Color("limb:N", scale=alt.Scale(domain=["rising", "falling"],
                                                                         range=["#257de0", "#f47230"]),
                                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["time:T", alt.Tooltip("q_m3s:Q", format=".2f"), alt.Tooltip("no3_mgl:Q", format=".2f")]
            ).properties(height=360, title="C-Q loop (hourly)")
            st.altair_chart(loop, use_container_width=True)

with overview:
    st.markdown("Long-term C-Q slope b (log C vs log Q): above 0 nitrate rises with flow, below 0 it is diluted.")
    world = sites.reset_index()
    pts = alt.Chart(world).mark_circle(size=90, stroke="#666666", strokeWidth=0.5).encode(
        longitude="lon:Q", latitude="lat:Q",
        color=alt.Color("b:Q", scale=alt.Scale(scheme="blueorange", domain=[-1, 1]), title="b"),
        tooltip=["monitoring_location_name", "state_name", alt.Tooltip("b:Q", format=".2f"),
                 alt.Tooltip("hi_median:Q", format=".2f"), alt.Tooltip("fi_median:Q", format=".2f"), "event_flag"]
    ).project("albersUsa").properties(height=420)
    states = alt.Chart(alt.topo_feature(US_STATES, "states")).mark_geoshape(
        fill="#e9e9e9", stroke="#ffffff", strokeWidth=0.6).project("albersUsa")
    st.altair_chart(states + pts, use_container_width=True)
    summary = metrics.groupby(["test", "model"])[["KGE", "NSE", "PBIAS"]].median().round(2)
    st.markdown("**Median skill over sites**")
    st.dataframe(summary, use_container_width=False)

with findings:
    for name, caption in [("cq_hysteresis_flushing.png", "Storm behaviour by river"),
                          ("cq_slope_drainage.png", "Long-term C-Q slope and tile drainage"),
                          ("models_skill.png", "Daily prediction skill in the three tests"),
                          ("loads_error_methods.png", "Annual load error from monthly samples")]:
        if (FIGURES / name).exists():
            st.image(str(FIGURES / name), caption=caption)
