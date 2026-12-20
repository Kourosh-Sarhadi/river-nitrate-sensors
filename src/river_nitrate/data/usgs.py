"""USGS sensor records from the Water Data API (via the `dataretrieval` package).

An optional API key raises the request limit: set the environment variable API_USGS_PAT
(free key from https://api.waterdata.usgs.gov/signup/).
"""

from __future__ import annotations

import pandas as pd
from dataretrieval import waterdata

from river_nitrate.utils import retry

NITRATE = "99133"     # nitrate plus nitrite, in situ sensor, mg/L as N
DISCHARGE = "00060"   # discharge, ft3/s
DAILY_MEAN = "00003"
CFS_TO_M3S = 0.028316846592


@retry()
def daily_series_catalog(parameter_code: str = NITRATE) -> pd.DataFrame:
    """All daily-mean time series of a parameter: one row per series, with begin and end dates."""
    df, _ = waterdata.get_time_series_metadata(parameter_code=parameter_code, statistic_id=DAILY_MEAN,
                                               skip_geometry=True)
    for col in ("begin", "end"):
        df[col] = pd.to_datetime(df[col], utc=True, format="mixed").dt.tz_localize(None)
    return df


@retry()
def fetch_daily(site: str, start: str, end: str) -> pd.DataFrame:
    """Daily mean nitrate (mg/L) and discharge (m3/s) for one site, on a complete daily index.

    Days without a value are NaN; negative discharge (an error code here) is treated as missing.
    Columns: no3_mgl, q_m3s, no3_approved (True when USGS has approved the nitrate value).
    """
    df, _ = waterdata.get_daily(monitoring_location_id=site, parameter_code=[NITRATE, DISCHARGE],
                                statistic_id=DAILY_MEAN, time=f"{start}/{end}", skip_geometry=True)
    index = pd.date_range(start, end, freq="D", name="date")
    out = pd.DataFrame(index=index, columns=["no3_mgl", "q_m3s", "no3_approved"])
    if df is None or len(df) == 0:
        return out
    df = df.assign(date=pd.to_datetime(df["time"]).dt.tz_localize(None).dt.normalize(),
                   value=pd.to_numeric(df["value"], errors="coerce"))
    df = df.drop_duplicates(["date", "parameter_code"])
    wide = df.pivot(index="date", columns="parameter_code", values="value").reindex(index)
    approved = df[df.parameter_code == NITRATE].set_index("date")["approval_status"].reindex(index)

    out["no3_mgl"] = wide.get(NITRATE)
    q = wide.get(DISCHARGE)
    out["q_m3s"] = None if q is None else q.where(q >= 0) * CFS_TO_M3S
    out["no3_approved"] = approved.eq("Approved")
    return out.astype({"no3_mgl": float, "q_m3s": float, "no3_approved": bool})


@retry()
def fetch_continuous(site: str, start: str, end: str) -> pd.DataFrame:
    """15-minute nitrate (mg/L) and discharge (m3/s) for one site, as reported (no regular index).

    The API serves at most three years per request, so callers should ask for a year at a time.
    Index: time in UTC (timezone-naive). Columns: no3_mgl, q_m3s, no3_approved, no3_qual, q_qual,
    where the *_qual columns hold the USGS qualifiers joined by "," (e.g. "ESTIMATED,ICE").
    """
    columns = ["no3_mgl", "q_m3s", "no3_approved", "no3_qual", "q_qual"]
    df, _ = waterdata.get_continuous(monitoring_location_id=site, parameter_code=[NITRATE, DISCHARGE],
                                     time=f"{start}/{end}",
                                     properties=["time", "parameter_code", "value", "approval_status", "qualifier"])
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], name="time"))
    df = pd.DataFrame({
        "time": pd.to_datetime(df["time"], utc=True).dt.tz_localize(None),
        "pcode": df["parameter_code"].astype(str),
        "value": pd.to_numeric(df["value"], errors="coerce"),
        "approved": df["approval_status"].eq("Approved"),
        "qual": df["qualifier"].map(lambda q: ",".join(q) if isinstance(q, (list, tuple)) else ""),
    }).drop_duplicates(["time", "pcode"])

    def part(pcode: str) -> pd.DataFrame:
        return df[df.pcode == pcode].set_index("time")

    no3, q = part(NITRATE), part(DISCHARGE)
    out = pd.DataFrame(index=no3.index.union(q.index).rename("time"))
    out["no3_mgl"] = no3["value"]
    out["q_m3s"] = q["value"].where(q["value"] >= 0) * CFS_TO_M3S
    out["no3_approved"] = no3["approved"].reindex(out.index).fillna(False).astype(bool)
    out["no3_qual"] = no3["qual"].reindex(out.index).fillna("")
    out["q_qual"] = q["qual"].reindex(out.index).fillna("")
    return out


@retry()
def site_info(sites: list[str]) -> pd.DataFrame:
    """Name, state, coordinates and drainage area (km2) of monitoring locations."""
    df, _ = waterdata.get_monitoring_locations(monitoring_location_id=sites)
    df = df.set_index("monitoring_location_id")
    out = df[["monitoring_location_name", "state_name", "hydrologic_unit_code"]].copy()
    out["lon"] = df.geometry.x
    out["lat"] = df.geometry.y
    out["area_km2"] = pd.to_numeric(df["drainage_area"], errors="coerce") * 2.58999  # mi2 -> km2
    return out
