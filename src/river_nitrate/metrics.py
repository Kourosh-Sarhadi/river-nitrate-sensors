"""Skill metrics for daily concentration. Days where either series is missing are ignored."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _valid(obs, sim):
    obs, sim = np.asarray(obs, dtype=float), np.asarray(sim, dtype=float)
    mask = np.isfinite(obs) & np.isfinite(sim)
    return obs[mask], sim[mask]


def nse(obs, sim) -> float:
    """Nash-Sutcliffe efficiency (1 is perfect, 0 equals predicting the mean)."""
    obs, sim = _valid(obs, sim)
    if len(obs) < 2 or obs.std() == 0:
        return np.nan
    return float(1 - np.sum((sim - obs) ** 2) / np.sum((obs - obs.mean()) ** 2))


def kge(obs, sim) -> float:
    """Kling-Gupta efficiency (Gupta et al., 2009): correlation, variability and bias terms."""
    obs, sim = _valid(obs, sim)
    if len(obs) < 2 or obs.std() == 0 or sim.std() == 0:
        return np.nan
    r = np.corrcoef(obs, sim)[0, 1]
    return float(1 - np.sqrt((r - 1) ** 2 + (sim.std() / obs.std() - 1) ** 2 + (sim.mean() / obs.mean() - 1) ** 2))


def pbias(obs, sim) -> float:
    """Percent bias (positive means overestimation)."""
    obs, sim = _valid(obs, sim)
    return float(100 * (sim.sum() - obs.sum()) / obs.sum()) if len(obs) else np.nan


def monthly_mean_error(obs: pd.Series, sim: pd.Series, min_days: int = 15) -> float:
    """Median absolute percent error of monthly mean concentration, over months with at least
    min_days days of both series."""
    df = pd.DataFrame({"obs": obs, "sim": sim}).dropna()
    g = df.groupby(df.index.to_period("M"))
    m = g.mean()[g.size() >= min_days]
    if m.empty:
        return np.nan
    return float(np.median(100 * np.abs(m.sim - m.obs) / m.obs))


def evaluate(obs: pd.Series, sim: pd.Series, q: pd.Series, high_flow_quantile: float = 0.9) -> dict:
    """Metric set of question 2 for one site and test. High-flow skill uses the days above the
    site's discharge quantile (computed over the days evaluated)."""
    df = pd.DataFrame({"obs": obs, "sim": sim, "q": q}).dropna()
    high = df[df.q >= df.q.quantile(high_flow_quantile)]
    return {
        "n": len(df), "NSE": nse(df.obs, df.sim), "KGE": kge(df.obs, df.sim), "PBIAS": pbias(df.obs, df.sim),
        "monthly_error_pct": monthly_mean_error(df.obs, df.sim),
        "KGE_high_flow": kge(high.obs, high.sim), "PBIAS_high_flow": pbias(high.obs, high.sim),
    }
