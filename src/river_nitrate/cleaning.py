"""Cleaning of the 15-minute sensor records before the event analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Sensor noise around zero: small negative readings are set to zero, larger ones are dropped.
NEGATIVE_TOLERANCE = -0.1   # mg/L
MAX_NO3 = 100.0             # mg/L, above any plausible river value
SPIKE_WINDOW = 5            # readings in the centred rolling median
SPIKE_ABS = 0.5             # mg/L
SPIKE_REL = 0.2             # fraction of the rolling median
MAX_FILL = pd.Timedelta("1h")


def native_step(index: pd.DatetimeIndex) -> pd.Timedelta:
    """Most common interval between readings (15 min at almost every site)."""
    steps = pd.Series(index).diff().dropna()
    return steps.mode().iloc[0] if len(steps) else pd.Timedelta("15min")


def despike(no3: pd.Series) -> pd.Series:
    """Drop isolated readings that depart from the centred rolling median by more than
    SPIKE_ABS mg/L and more than SPIKE_REL of that median."""
    x = no3.dropna()
    med = x.rolling(SPIKE_WINDOW, center=True, min_periods=3).median()
    dev = (x - med).abs()
    spikes = (dev > SPIKE_ABS) & (dev > SPIKE_REL * med.abs())
    return no3.drop(index=spikes[spikes].index).reindex(no3.index)


def clean_continuous(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean one site's raw 15-minute record (output of usgs.fetch_continuous, years concatenated).

    Steps: drop rows without a timestamp and duplicates; drop nitrate flagged EQUIP (equipment
    problem); set readings between NEGATIVE_TOLERANCE and 0 to 0 and drop lower or implausibly high
    ones; remove isolated spikes; put both series on a regular grid at the site's native step and
    fill gaps of up to one hour by linear interpolation.

    Returns the cleaned frame (no3_mgl, q_m3s, q_estimated) and counts of what was changed.
    """
    df = raw[raw.index.notna()].sort_index()
    df = df[~df.index.duplicated(keep="first")]
    no3 = df["no3_mgl"].astype(float)
    n_in = int(no3.notna().sum())

    equip = df["no3_qual"].str.contains("EQUIP", na=False)
    no3 = no3.mask(equip)
    small_neg = no3.between(NEGATIVE_TOLERANCE, 0, inclusive="left")
    bad = (no3 < NEGATIVE_TOLERANCE) | (no3 > MAX_NO3)
    no3 = no3.mask(small_neg, 0.0).mask(bad)
    before_spikes = int(no3.notna().sum())
    no3 = despike(no3)

    step = native_step(df.index)
    grid = pd.date_range(df.index[0].floor(step), df.index[-1].ceil(step), freq=step, name="time")
    limit = max(int(MAX_FILL / step), 1)

    def regular(s: pd.Series) -> pd.Series:
        s = s.reindex(s.index.union(grid)).interpolate(method="time", limit=limit, limit_area="inside")
        return s.reindex(grid)

    out = pd.DataFrame({"no3_mgl": regular(no3), "q_m3s": regular(df["q_m3s"].astype(float))})
    est = df["q_qual"].str.contains("ESTIMATED|ICE", na=False)
    out["q_estimated"] = est.reindex(grid, method="nearest", tolerance=step).fillna(False).astype(bool)

    stats = {
        "step_min": step / pd.Timedelta("1min"),
        "no3_raw": n_in,
        "no3_equip": int((equip & df["no3_mgl"].notna()).sum()),
        "no3_neg_to_zero": int(small_neg.sum()),
        "no3_out_of_range": int(bad.sum()),
        "no3_spikes": before_spikes - int(no3.notna().sum()),
        "no3_clean": int(out["no3_mgl"].notna().sum()),
    }
    return out, stats


def hourly(df: pd.DataFrame, min_count: int | None = None) -> pd.DataFrame:
    """Hourly means of a cleaned record; an hour needs at least half of its readings."""
    step = native_step(df.index)
    per_hour = max(int(pd.Timedelta("1h") / step), 1)
    min_count = min_count or int(np.ceil(per_hour / 2))
    grouped = df[["no3_mgl", "q_m3s"]].resample("1h")
    out = grouped.mean().where(grouped.count() >= min_count)
    out["q_estimated"] = df["q_estimated"].resample("1h").max().fillna(False).astype(bool)
    return out
