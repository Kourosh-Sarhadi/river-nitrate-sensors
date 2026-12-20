import numpy as np
import pandas as pd

from river_nitrate.selection import assign_group, record_summary, select


def _daily():
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    no3 = [np.nan, 1.0, 2.0, np.nan, 3.0, 4.0, np.nan, np.nan, 5.0, np.nan]
    q = [1.0, 1.0, np.nan, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    return pd.DataFrame({"no3_mgl": no3, "q_m3s": q}, index=idx)


def test_record_summary_counts_span_between_first_and_last_value():
    s = record_summary(_daily())
    assert s["no3_days"] == 5
    assert s["first"] == pd.Timestamp("2020-01-02") and s["last"] == pd.Timestamp("2020-01-09")
    assert np.isclose(s["completeness"], 5 / 8)
    assert np.isclose(s["q_coverage"], 4 / 5)


def test_record_summary_empty():
    d = _daily().assign(no3_mgl=np.nan)
    assert record_summary(d)["no3_days"] == 0


def test_groups_and_selection():
    assert assign_group(100.0, 25000) == "model"
    assert assign_group(30000.0, 25000) == "large"
    assert assign_group(np.nan, 25000) == "no_area"
    summary = pd.DataFrame({"no3_days": [2000, 2000, 100], "q_coverage": [0.95, 0.5, 1.0]})
    assert select(summary, 1277, 0.9).tolist() == [True, False, False]
