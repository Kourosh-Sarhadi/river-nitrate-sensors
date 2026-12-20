"""Step 6 (question 1): C-Q slopes, storm events and event indices for every site.

Long-term slopes come from the daily records (all days, and per season); storm events and their
hysteresis (HI) and flushing (FI) indices come from the cleaned 15-minute records, averaged to hours.

Output:
    results/cq/events.csv  one row per event (all detected events; indices for usable ones)
    results/cq/sites.csv   one row per site: slope b, CVc/CVq, event counts and median indices,
                           overall and per season, joined with the site table

Usage:
    python scripts/analyze_cq.py
"""

import argparse
import logging

import pandas as pd
from tqdm import tqdm

from river_nitrate import cq
from river_nitrate.cleaning import hourly
from river_nitrate.config import PROJECT_ROOT, load_config, resolve

log = logging.getLogger("analyze_cq")
MIN_EVENTS = 5   # usable events needed for a site (or season) median
# Above this rate the "events" are flow fluctuations from tides, pumps, gates or locks, not storms
# (natural streams here have up to ~60 per year); such sites get no event medians.
MAX_EVENTS_PER_YEAR = 80


def site_summary(daily: pd.DataFrame, events: pd.DataFrame, q_years: float) -> dict:
    out = cq.cq_slope(daily.no3_mgl, daily.q_m3s)
    season = daily.index.month.map(cq.SEASONS)
    for s in ("DJF", "MAM", "JJA", "SON"):
        out[f"b_{s}"] = cq.cq_slope(daily.no3_mgl[season == s], daily.q_m3s[season == s])["b"]

    usable = events[events["usable"]] if len(events) else events
    out["events"] = len(events)
    out["events_usable"] = len(usable)
    out["events_per_year"] = len(events) / q_years if q_years > 0 else float("nan")
    if out["events_per_year"] > MAX_EVENTS_PER_YEAR:
        out["event_flag"] = "regulated_or_tidal"
    elif len(usable) < MIN_EVENTS:
        out["event_flag"] = "too_few_events"
    else:
        out["event_flag"] = "ok"
    if out["event_flag"] == "ok":
        for col in ("hi", "fi", "b_event"):
            out[f"{col}_median"] = usable[col].median()
        out["share_clockwise"] = (usable.hi > 0).mean()
        out["share_flushing"] = (usable.fi > 0).mean()
        for s, grp in usable.groupby("season"):
            if len(grp) >= MIN_EVENTS:
                out[f"hi_{s}"] = grp.hi.median()
                out[f"fi_{s}"] = grp.fi.median()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    raw = resolve(cfg["paths"]["raw"])
    processed = resolve(cfg["paths"]["processed"])
    out_dir = resolve(PROJECT_ROOT / "results" / "cq")
    sites = pd.read_csv(processed / "sites.csv", index_col="site")

    all_events, rows = [], {}
    for site in tqdm(sites.index, desc="C-Q"):
        daily = pd.read_csv(raw / "usgs_daily" / f"{site}.csv", index_col="date", parse_dates=True)
        hours = hourly(pd.read_parquet(processed / "continuous" / f"{site}.parquet"))
        events = cq.site_events(hours)
        rows[site] = site_summary(daily, events, hours.q_m3s.notna().sum() / 8766)
        if len(events):
            all_events.append(events.assign(site=site, site_flag=rows[site]["event_flag"]))

    events = pd.concat(all_events, ignore_index=True)
    events = events[["site"] + [c for c in events.columns if c != "site"]]
    numeric = events.select_dtypes("number").columns
    events[numeric] = events[numeric].round(4)
    events.to_csv(out_dir / "events.csv", index=False)

    summary = pd.DataFrame.from_dict(rows, orient="index").rename_axis("site")
    summary = sites[["monitoring_location_name", "state_name", "group", "area_km2", "mean_no3",
                     "lon", "lat"]].join(summary)
    summary.round(4).to_csv(out_dir / "sites.csv")
    ok = events[events.usable & events.site_flag.eq("ok")]
    log.info("%d usable storm events at %d sites; flags: %s", len(ok), ok.site.nunique(),
             summary.event_flag.value_counts().to_dict())


if __name__ == "__main__":
    main()
