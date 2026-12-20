"""Site selection from record length and discharge coverage."""

from __future__ import annotations

import pandas as pd


def record_summary(daily: pd.DataFrame) -> dict:
    """Length and completeness of a daily nitrate record (columns no3_mgl, q_m3s)."""
    no3 = daily["no3_mgl"].dropna()
    if no3.empty:
        return {"no3_days": 0, "first": pd.NaT, "last": pd.NaT, "completeness": 0.0, "q_coverage": 0.0}
    span = (no3.index[-1] - no3.index[0]).days + 1
    return {
        "no3_days": len(no3),
        "first": no3.index[0],
        "last": no3.index[-1],
        "completeness": len(no3) / span,
        "q_coverage": float(daily.loc[no3.index, "q_m3s"].notna().mean()),
        "mean_no3": float(no3.mean()),
    }


def assign_group(area_km2: float, max_area_km2: float) -> str:
    """'model' for rivers up to max_area_km2, 'large' above it, 'no_area' when the area is unknown
    (springs, canals and other sites without a defined drainage basin)."""
    if pd.isna(area_km2):
        return "no_area"
    return "model" if area_km2 <= max_area_km2 else "large"


def select(summary: pd.DataFrame, min_no3_days: int, min_q_coverage: float) -> pd.Series:
    """Boolean mask of sites with enough nitrate days and discharge on enough of them."""
    return (summary["no3_days"] >= min_no3_days) & (summary["q_coverage"] >= min_q_coverage)
