"""Annual nitrate loads (question 3): the sensor reference and estimates from monthly samples."""

from __future__ import annotations

import numpy as np
import pandas as pd

from river_nitrate.wrtds import WRTDS, decimal_year, tricube

KG_PER_DAY = 86.4   # (mg/L) x (m3/s) -> kg/day


def complete_years(c: pd.Series, q: pd.Series, min_days: int) -> list[int]:
    """Calendar years with at least min_days days of both sensor nitrate and discharge."""
    ok = (c.notna() & q.notna()).groupby(c.index.year).sum()
    return [int(y) for y in ok.index[ok >= min_days]]


def reference_loads(c: pd.Series, q: pd.Series, years: list[int]) -> pd.Series:
    """Annual load (kg) from the sensor record; the few missing days of a complete year are filled by
    linear interpolation of concentration."""
    c = c.interpolate(limit_area="inside")
    daily = c * q * KG_PER_DAY
    return daily[daily.index.year.isin(years)].groupby(daily.index.year[daily.index.year.isin(years)]).sum()


def annual(daily_conc: pd.Series, q: pd.Series, years: list[int]) -> pd.Series:
    load = daily_conc * q * KG_PER_DAY
    sel = load.index.year.isin(years)
    return load[sel].groupby(load.index.year[sel]).sum(min_count=1)


def monthly_samples(c: pd.Series, rng: np.random.Generator) -> pd.Series:
    """One 'grab sample' per month: the daily sensor value of a random day with data in that month."""
    c = c.dropna()
    months = c.index.to_period("M")
    pick = [rng.choice(np.flatnonzero(months == m)) for m in months.unique()]
    return c.iloc[np.sort(pick)]


# ------------------------------------------------------------------ estimators

def estimate_interpolation(samples: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Concentration linearly interpolated between samples (held constant beyond the first and last)."""
    s = samples.reindex(samples.index.union(index)).interpolate(method="time").ffill().bfill()
    return s.reindex(index)


def estimate_wrtds(samples: pd.Series, q: pd.Series, index: pd.DatetimeIndex, cfg: dict) -> pd.Series:
    model = WRTDS(**cfg).fit(samples.index, q.reindex(samples.index).to_numpy(), samples.to_numpy())
    return pd.Series(model.predict(index, q.reindex(index).to_numpy()), index=index)


def estimate_corrected(regional: pd.Series, samples: pd.Series, index: pd.DatetimeIndex,
                       half_window_days: float = 30) -> pd.Series:
    """Regional model prediction scaled by the site's own samples.

    The log ratio sample / prediction on sample days is smoothed in time with tricube weights and
    applied to the daily predictions, so that the regional model supplies the day-to-day dynamics
    and the samples fix the local level. A 30-day half-window gave lower errors than 15, 60 or
    182 days in a check on these data (10 replicates per site).
    """
    reg = regional.reindex(index)
    at = regional.reindex(samples.index)
    ok = at.notna() & (at > 0) & (samples > 0)
    if ok.sum() < 3:
        return reg
    r = np.log(samples[ok] / at[ok]).to_numpy()
    ts, td = decimal_year(samples.index[ok]), decimal_year(index)
    w = tricube(np.abs(td[:, None] - ts[None, :]) / (half_window_days / 365.25))
    # days far from any sample fall back on the mean correction
    corr = np.where(w.sum(axis=1) > 0, (w @ r) / np.where(w.sum(axis=1) > 0, w.sum(axis=1), 1), r.mean())
    return reg * np.exp(corr)


def flashiness(q: pd.Series) -> float:
    """Richards-Baker flashiness index: sum of day-to-day changes over total discharge."""
    q = q.dropna()
    return float(q.diff().abs().sum() / q.iloc[1:].sum())


def top_day_share(c: pd.Series, q: pd.Series, years: list[int], top: float = 0.1) -> float:
    """Median share of the annual load carried by the top `top` fraction of days."""
    load = (c.interpolate(limit_area="inside") * q * KG_PER_DAY)
    shares = []
    for y in years:
        v = np.sort(load[load.index.year == y].dropna().to_numpy())[::-1]
        if len(v):
            shares.append(v[:max(1, int(round(top * len(v))))].sum() / v.sum())
    return float(np.median(shares)) if shares else np.nan
