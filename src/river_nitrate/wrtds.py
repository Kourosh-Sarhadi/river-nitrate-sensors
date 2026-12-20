"""WRTDS: Weighted Regressions on Time, Discharge and Season (Hirsch et al., 2010).

For every day to be estimated, a separate weighted least-squares regression

    ln C = b0 + b1 t + b2 ln Q + b3 sin(2 pi t) + b4 cos(2 pi t)

is fitted to the calibration samples, with tricube weights on the distance in time, in ln Q and in
season from that day. The estimate is exp(fitted value + s^2 / 2), where s^2 is the weighted
residual variance (log-normal bias correction).

Differences from the EGRET R package: concentrations are uncensored sensor values, so ordinary
weighted least squares replaces censored (Tobit) regression; regressions are fitted at each
estimation day rather than on a grid that is then interpolated; the time window is not widened near
the ends of the record.

Hirsch, R. M., Moyer, D. L., Archfield, S. A. (2010). Weighted Regressions on Time, Discharge, and
    Season (WRTDS), with an application to Chesapeake Bay river inputs. JAWRA, 46(5), 857-880.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_CONC = 0.01   # mg/L, floor before taking logarithms
RIDGE = 1e-8


def decimal_year(dates: pd.DatetimeIndex) -> np.ndarray:
    dates = pd.DatetimeIndex(dates)
    days = np.where(dates.is_leap_year, 366.0, 365.0)
    return np.asarray(dates.year + (dates.day_of_year - 0.5) / days, dtype=float)


def tricube(d: np.ndarray) -> np.ndarray:
    return np.where(d < 1, (1 - np.clip(d, 0, 1) ** 3) ** 3, 0.0)


def design(t: np.ndarray, lnq: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones_like(t), t, lnq, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)])


class WRTDS:
    def __init__(self, half_window_years: float = 7, half_window_logq: float = 2,
                 half_window_season: float = 0.5, min_obs: int = 100, batch: int = 512):
        self.h = np.array([half_window_years, half_window_logq, half_window_season])
        self.min_obs = min_obs
        self.batch = batch

    def fit(self, dates, q, c) -> "WRTDS":
        ok = np.isfinite(q) & np.isfinite(c) & (np.asarray(q) > 0)
        self.t = decimal_year(pd.DatetimeIndex(dates)[ok])
        self.lnq = np.log(np.asarray(q, float)[ok])
        self.y = np.log(np.clip(np.asarray(c, float)[ok], MIN_CONC, None))
        self.X = design(self.t, self.lnq)
        if len(self.y) < 10:
            raise ValueError(f"WRTDS needs at least 10 samples, got {len(self.y)}")
        return self

    def _weights(self, t0: np.ndarray, lnq0: np.ndarray, scale: np.ndarray) -> np.ndarray:
        """(m, n) weights of the n calibration samples for m estimation points."""
        h = self.h[None, :] * scale[:, None]
        dt = np.abs(self.t[None, :] - t0[:, None])
        season = dt % 1.0
        ds = np.minimum(season, 1 - season)
        dq = np.abs(self.lnq[None, :] - lnq0[:, None])
        return tricube(dt / h[:, [0]]) * tricube(dq / h[:, [1]]) * tricube(ds / h[:, [2]])

    def predict(self, dates, q) -> np.ndarray:
        """Daily concentration estimates (NaN where discharge is missing)."""
        q = np.asarray(q, float)
        out = np.full(len(q), np.nan)
        idx = np.flatnonzero(np.isfinite(q) & (q > 0))
        t_all, lnq_all = decimal_year(pd.DatetimeIndex(dates)), np.log(np.where(q > 0, q, np.nan))
        need = min(self.min_obs, len(self.y))
        for start in range(0, len(idx), self.batch):
            sel = idx[start:start + self.batch]
            t0, lnq0 = t_all[sel], lnq_all[sel]
            scale = np.ones(len(sel))
            w = self._weights(t0, lnq0, scale)
            for _ in range(50):   # widen the windows by 10% until enough samples carry weight
                short = (w > 0).sum(axis=1) < need
                if not short.any():
                    break
                scale[short] *= 1.1
                w[short] = self._weights(t0[short], lnq0[short], scale[short])
            XtW = np.einsum("mn,ni->min", w, self.X)
            A = np.einsum("min,nj->mij", XtW, self.X) + RIDGE * np.eye(5)
            b = np.einsum("min,n->mi", XtW, self.y)
            beta = np.linalg.solve(A, b[..., None])[..., 0]
            resid = self.y[None, :] - beta @ self.X.T
            s2 = (w * resid ** 2).sum(axis=1) / w.sum(axis=1)
            x0 = design(t0, lnq0)
            out[sel] = np.exp((x0 * beta).sum(axis=1) + s2 / 2)
        return out
