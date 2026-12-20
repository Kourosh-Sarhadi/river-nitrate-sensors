import numpy as np
import pandas as pd
import pytest

from river_nitrate import cq
from river_nitrate.cleaning import clean_continuous, hourly


def storm(n_hours=96, peak_h=24, lag_h=0, flushing=True):
    """Hourly record with one storm: Q rises to 10x base; C follows Q, shifted by lag_h hours."""
    t = np.arange(n_hours)
    shape = lambda centre: np.exp(-0.5 * ((t - centre) / 6.0) ** 2)  # noqa: E731
    q = 1 + 9 * shape(peak_h)
    c = 5 + (2 if flushing else -2) * shape(peak_h + lag_h)
    index = pd.date_range("2020-05-01", periods=n_hours, freq="h", name="time")
    return pd.DataFrame({"no3_mgl": c, "q_m3s": q, "q_estimated": False}, index=index)


def test_cq_slope_recovers_power_law():
    q = pd.Series(np.logspace(-1, 2, 200))
    res = cq.cq_slope(3 * q ** 0.4, q)
    assert res["b"] == pytest.approx(0.4)
    assert res["r2"] == pytest.approx(1.0)


def test_find_events_single_storm():
    events = cq.find_events(storm())
    assert len(events) == 1
    ev = events.iloc[0]
    assert ev.peak == pd.Timestamp("2020-05-02 00:00")
    assert ev.start < ev.peak < ev.end
    assert ev.usable


def test_small_rise_is_not_an_event():
    h = storm()
    h["q_m3s"] = 1 + 0.2 * (h["q_m3s"] - 1) / 9   # peak only 1.2x base
    assert cq.find_events(h).empty


@pytest.mark.parametrize("lag_h, sign", [(-4, 1), (4, -1)])
def test_hysteresis_direction(lag_h, sign):
    """Concentration peaking before discharge gives a clockwise loop (HI > 0), after it anticlockwise."""
    ev = cq.site_events(storm(lag_h=lag_h)).iloc[0]
    assert np.sign(ev.hi) == sign
    assert ev.fi > 0


def test_flushing_index_sign():
    assert cq.site_events(storm(flushing=True)).iloc[0].fi > 0.5
    assert cq.site_events(storm(flushing=False)).iloc[0].fi < -0.5
    no_loop = cq.site_events(storm()).iloc[0]
    assert abs(no_loop.hi) < 0.05


def test_clean_continuous_rules():
    index = pd.date_range("2021-01-01", periods=12, freq="15min", name="time")
    no3 = [0.1, 0.1, -0.05, 0.1, 0.1, 9.0, 0.1, 0.1, -3.0, 0.1, 0.1, 0.1]
    raw = pd.DataFrame({"no3_mgl": no3, "q_m3s": 1.0, "no3_approved": True,
                        "no3_qual": [""] * 11 + ["EQUIP"], "q_qual": ""}, index=index)
    clean, stats = clean_continuous(raw)
    assert stats["no3_neg_to_zero"] == 1
    assert stats["no3_out_of_range"] == 1
    assert stats["no3_spikes"] == 1          # the 9.0 reading
    assert stats["no3_equip"] == 1
    assert clean["no3_mgl"].max() == pytest.approx(0.1)
    assert len(hourly(clean)) == 3
