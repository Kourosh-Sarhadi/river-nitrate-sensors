"""Daily features for the regional XGBoost model: discharge state and history, antecedent weather,
season and basin attributes."""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_features(df: pd.DataFrame, static: pd.Series) -> pd.DataFrame:
    """Features of one site (frame from dataset.site_frame) with its static attributes.

    Rolling windows end on the day itself (no future information).
    """
    logq = np.log(df["q_m3s"].where(df["q_m3s"] > 0))
    tmean = (df["tmax_c"] + df["tmin_c"]) / 2
    f = pd.DataFrame(index=df.index)
    f["logq"] = logq
    for lag in (1, 3, 7):
        f[f"logq_lag{lag}"] = logq.shift(lag)
    f["dlogq_1d"] = logq - logq.shift(1)
    f["dlogq_7d"] = logq - logq.shift(7)
    for w in (7, 30, 90, 365):
        f[f"logq_mean{w}"] = logq.rolling(w, min_periods=int(0.8 * w)).mean()
    f["logq_anomaly"] = logq - f["logq_mean365"]
    for w in (1, 3, 7, 30, 90):
        f[f"prcp_sum{w}"] = df["prcp_mm"].rolling(w).sum()
    f["tmax"], f["tmin"] = df["tmax_c"], df["tmin_c"]
    for w in (7, 30):
        f[f"tmean_mean{w}"] = tmean.rolling(w).mean()
    doy = df.index.day_of_year
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    for name, value in static.items():
        f[name] = value
    return f
