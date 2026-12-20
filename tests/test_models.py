import numpy as np
import pandas as pd
import pytest

from river_nitrate import metrics
from river_nitrate.dataset import gap_blocks, site_frame, temporal_split
from river_nitrate.wrtds import WRTDS, decimal_year


def synthetic(years=6, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-01", periods=365 * years, freq="D")
    t = decimal_year(dates)
    q = np.exp(1 + np.sin(2 * np.pi * t) + 0.3 * rng.standard_normal(len(t)))
    c = np.exp(0.5 + 0.4 * np.log(q) + 0.3 * np.cos(2 * np.pi * t) + 0.02 * (t - 2010))
    return dates, q, c


def test_decimal_year():
    t = decimal_year(pd.DatetimeIndex(["2020-01-01", "2020-12-31", "2021-07-02"]))
    assert t[0] == pytest.approx(2020 + 0.5 / 366)
    assert 2020.99 < t[1] < 2021
    assert t[2] == pytest.approx(2021.5, abs=0.01)


def test_wrtds_recovers_exact_model():
    """With noise-free data from the WRTDS model itself, the fit must reproduce the concentrations."""
    dates, q, c = synthetic()
    est = WRTDS(min_obs=100).fit(dates[::7], q[::7], c[::7]).predict(dates, q)
    assert np.allclose(est, c, rtol=1e-3)


def test_wrtds_skips_missing_discharge():
    dates, q, c = synthetic(years=3)
    q = q.copy()
    q[5] = np.nan
    est = WRTDS().fit(dates, q, c).predict(dates[:10], q[:10])
    assert np.isnan(est[5]) and np.isfinite(est[[0, 9]]).all()


def test_metrics_perfect_and_bias():
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    assert metrics.nse(obs, obs) == 1 and metrics.kge(obs, obs) == pytest.approx(1)
    assert metrics.pbias(obs, obs * 1.1) == pytest.approx(10)


def test_site_frame_fills_only_short_gaps():
    dates = pd.date_range("2020-01-01", periods=40, freq="D")
    q = pd.Series(1.0, index=dates)
    q.iloc[5:8] = np.nan       # 3-day gap: filled
    q.iloc[15:35] = np.nan     # 20-day gap: kept
    daily = pd.DataFrame({"no3_mgl": 1.0, "q_m3s": q})
    weather = pd.DataFrame({"prcp_mm": 0.0, "tmax_c": 10.0, "tmin_c": 0.0}, index=dates)
    df = site_frame(daily, weather, max_q_fill_days=14)
    assert df.q_m3s.iloc[5:8].notna().all() and df.q_filled.sum() == 3
    assert df.q_m3s.iloc[15:35].isna().all()


def test_splits_and_gap_blocks():
    dates = pd.date_range("2010-01-01", "2019-12-31", freq="D")
    frame = pd.DataFrame({"no3_mgl": 1.0, "q_m3s": 1.0}, index=dates)
    cut = temporal_split(frame, test_years=3, validation_years=1)
    assert cut["test_start"] == pd.Timestamp("2017-01-01")
    assert cut["val_start"] == pd.Timestamp("2016-01-01")
    mask = gap_blocks(frame, cut["val_start"], 0.15, (14, 56), np.random.default_rng(1))
    assert not mask[mask.index >= cut["val_start"]].any()
    share = mask[mask.index < cut["val_start"]].mean()
    assert 0.15 <= share < 0.25
