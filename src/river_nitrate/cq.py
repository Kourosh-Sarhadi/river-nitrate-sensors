"""Concentration-discharge (C-Q) behaviour: long-term slopes, storm events and event indices.

References
----------
Godsey, S. E., Kirchner, J. W., Clow, D. W. (2009). Concentration-discharge relationships reflect
    chemostatic characteristics of US catchments. Hydrological Processes, 23, 1844-1864.
Lloyd, C. E. M., Freer, J. E., Johnes, P. J., Collins, A. L. (2016). Technical note: Testing an
    improved index for analysing storm discharge-concentration hysteresis. HESS, 20, 625-632.
Vaughan, M. C. H., et al. (2017). High-frequency dissolved organic carbon and nitrate measurements
    reveal differences in storm hysteresis and loading in relation to land cover and seasonality.
    Water Resources Research, 53, 5345-5363.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
HI_LEVELS = np.round(np.arange(0.02, 0.981, 0.02), 2)   # normalised discharge levels (Vaughan 2017)


# ---------------------------------------------------------------- long-term relation (daily data)

def cq_slope(c: pd.Series, q: pd.Series, min_n: int = 30) -> dict:
    """Slope b of log C = a + b log Q by least squares, with its R2, and CVc/CVq.

    CVc/CVq well below 1 together with b near 0 marks chemostatic behaviour (Thompson et al., 2011).
    """
    df = pd.DataFrame({"c": c, "q": q}).dropna()
    df = df[(df.c > 0) & (df.q > 0)]
    if len(df) < min_n or df.q.nunique() < 3:
        return {"n": len(df), "b": np.nan, "r2": np.nan, "cv_ratio": np.nan}
    x, y = np.log(df.q.to_numpy()), np.log(df.c.to_numpy())
    b, a = np.polyfit(x, y, 1)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum((y - (a + b * x)) ** 2) / ss_tot if ss_tot > 0 else np.nan
    cv_q = df.q.std() / df.q.mean()
    cv_ratio = (df.c.std() / df.c.mean()) / cv_q if cv_q > 0 else np.nan
    return {"n": len(df), "b": float(b), "r2": float(r2), "cv_ratio": float(cv_ratio)}


# ---------------------------------------------------------------- event separation (hourly data)

@dataclass
class EventRules:
    min_rise: float = 1.5        # peak discharge at least this multiple of the pre-event minimum
    min_gap_h: int = 24          # minimum time between two peaks
    max_rise_h: int = 120        # longest search window for the event start before the peak
    max_fall_h: int = 240        # longest falling limb
    end_fraction: float = 0.25   # event ends when Q is back to start + this fraction of the rise
    min_coverage: float = 0.8    # share of event hours with both nitrate and discharge
    max_estimated: float = 0.2   # share of event hours with estimated (e.g. ice-affected) discharge
    min_limb_h: int = 3          # minimum hours with data on each limb


def find_events(hourly: pd.DataFrame, rules: EventRules = EventRules()) -> pd.DataFrame:
    """Storm events in an hourly record (columns no3_mgl, q_m3s, q_estimated).

    Peaks are local maxima of log Q with a prominence of at least log(min_rise), so that the peak
    is at least min_rise times the higher of the minima on either side. The start is the lowest
    discharge in the max_rise_h hours before the peak (not earlier than the previous peak); the end
    is the first hour after the peak at which discharge falls back to start + end_fraction of the
    rise, or the lowest point before the next peak, at most max_fall_h hours later.

    Returns one row per event with start, peak, end and the checks; `usable` marks events that meet
    the data rules and can be given indices.
    """
    q = hourly["q_m3s"]
    logq = np.log(q.where(q > 0)).interpolate(limit=6, limit_area="inside")
    values = logq.fillna(-np.inf).to_numpy()   # gaps break peaks apart instead of bridging them
    peaks, _ = find_peaks(values, prominence=np.log(rules.min_rise), distance=rules.min_gap_h)
    qv = q.to_numpy()

    rows = []
    for k, p in enumerate(peaks):
        prev_p = peaks[k - 1] if k else -1
        next_p = peaks[k + 1] if k + 1 < len(peaks) else len(qv)
        lo = max(p - rules.max_rise_h, prev_p + 1, 0)
        rise = qv[lo:p + 1]
        if np.isnan(qv[p]):   # peak on a short interpolated gap
            continue
        s = lo + int(np.nanargmin(rise))
        q0, qp = qv[s], qv[p]
        if not np.isfinite(q0) or qp < rules.min_rise * q0:
            continue
        hi = min(p + rules.max_fall_h, next_p, len(qv) - 1)
        fall = qv[p:hi + 1]
        target = q0 + rules.end_fraction * (qp - q0)
        below = np.flatnonzero(fall <= target)
        e = p + int(below[0]) if len(below) else p + int(np.nanargmin(fall))
        if e <= p:
            continue

        window = hourly.iloc[s:e + 1]
        both = window[["no3_mgl", "q_m3s"]].notna().all(axis=1)
        rows.append({
            "start": hourly.index[s], "peak": hourly.index[p], "end": hourly.index[e],
            "q_start": q0, "q_peak": qp, "q_end": qv[e],
            "coverage": float(both.mean()),
            "estimated": float(window["q_estimated"].mean()),
            "rise_h": int(both.iloc[:p - s + 1].sum()), "fall_h": int(both.iloc[p - s:].sum()),
        })
    events = pd.DataFrame(rows)
    if events.empty:
        return events
    events["usable"] = ((events.coverage >= rules.min_coverage) & (events.estimated <= rules.max_estimated)
                        & (events.rise_h >= rules.min_limb_h) & (events.fall_h >= rules.min_limb_h))
    return events


# ---------------------------------------------------------------- event indices

def _normalise(x: np.ndarray) -> np.ndarray:
    span = np.nanmax(x) - np.nanmin(x)
    return (x - np.nanmin(x)) / span if span > 0 else np.full_like(x, np.nan)


def _limb_curve(qn: np.ndarray, cn: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Normalised concentration of one limb at the given normalised discharge levels.

    The limb must be ordered towards the peak (the falling limb is passed in reverse). Discharge is
    replaced by its running maximum so that it is monotonic, and concentration is read at each level
    by linear interpolation; levels outside the limb's discharge range are NaN.
    """
    ok = ~(np.isnan(qn) | np.isnan(cn))
    qn, cn = qn[ok], cn[ok]
    if len(qn) < 2:
        return np.full(len(levels), np.nan)
    qs, first = np.unique(np.maximum.accumulate(qn), return_index=True)
    return np.interp(levels, qs, cn[first], left=np.nan, right=np.nan)


def event_indices(window: pd.DataFrame, peak: pd.Timestamp) -> dict:
    """Hysteresis and flushing indices of one event (hourly rows from start to end).

    Both series are normalised to 0-1 over the event. HI is the mean over discharge levels of
    C_rising - C_falling (Lloyd et al., 2016, with the levels and normalisation of Vaughan et al.,
    2017): positive for clockwise loops (concentration higher on the rising limb), negative for
    anticlockwise loops. FI is normalised concentration at peak discharge minus that at the start:
    positive when the event flushes nitrate, negative when it dilutes it. Event b is the log-log C-Q
    slope within the event.
    """
    c = window["no3_mgl"].to_numpy(float)
    q = window["q_m3s"].to_numpy(float)
    cn, qn = _normalise(c), _normalise(q)
    ip = window.index.get_loc(peak)
    rise = _limb_curve(qn[:ip + 1], cn[:ip + 1], HI_LEVELS)
    fall = _limb_curve(qn[ip:][::-1], cn[ip:][::-1], HI_LEVELS)
    diff = rise - fall
    hi = float(np.nanmean(diff)) if np.isfinite(diff).sum() >= 5 else np.nan

    first_c = cn[~np.isnan(cn)][0] if np.isfinite(cn).any() else np.nan
    peak_c = cn[ip] if np.isfinite(cn[ip]) else np.nan
    fi = float(peak_c - first_c) if np.isfinite(peak_c) and np.isfinite(first_c) else np.nan
    slope = cq_slope(window["no3_mgl"], window["q_m3s"], min_n=6)
    c_ok = c[np.isfinite(c)]
    return {
        "hi": hi, "fi": fi, "b_event": slope["b"],
        "c_start": float(c_ok[0]) if len(c_ok) else np.nan,
        "c_peak": float(c[ip]) if np.isfinite(c[ip]) else np.nan,
        "c_min": float(np.nanmin(c)), "c_max": float(np.nanmax(c)),
        "hi_levels": int(np.isfinite(diff).sum()),
    }


def site_events(hourly: pd.DataFrame, rules: EventRules = EventRules()) -> pd.DataFrame:
    """Events of one site with their indices (usable events only get indices)."""
    events = find_events(hourly, rules)
    if events.empty:
        return events
    idx = [event_indices(hourly.loc[r.start:r.end], r.peak) if r.usable else {} for r in events.itertuples()]
    events = pd.concat([events, pd.DataFrame(idx, index=events.index)], axis=1)
    events["season"] = events["peak"].dt.month.map(SEASONS)
    events["rise_ratio"] = events["q_peak"] / events["q_start"]
    return events
