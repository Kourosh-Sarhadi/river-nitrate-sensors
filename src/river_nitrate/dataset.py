"""Daily modelling dataset (question 2): one frame per site and the three test designs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DYNAMIC = ["q_m3s", "prcp_mm", "tmax_c", "tmin_c"]
TARGET = "no3_mgl"


def site_frame(daily: pd.DataFrame, weather: pd.DataFrame, max_q_fill_days: int) -> pd.DataFrame:
    """Daily inputs and target of one site over the weather period.

    Discharge gaps of up to max_q_fill_days are filled by linear interpolation (q_filled marks
    them); longer gaps stay missing, and days without discharge are not used.
    """
    df = weather.join(daily[["no3_mgl", "q_m3s"]], how="left")
    q = df["q_m3s"]
    filled = q.interpolate(limit=max_q_fill_days, limit_area="inside")
    # interpolate() fills the first days of a long gap too; undo that for gaps above the limit
    gap_id = q.notna().cumsum()
    gap_len = q.isna().groupby(gap_id).transform("sum")
    df["q_m3s"] = filled.where(q.notna() | (gap_len <= max_q_fill_days))
    df["q_filled"] = q.isna() & df["q_m3s"].notna()
    return df


def static_table(processed: Path, metrics: list[str], sites: list[str]) -> pd.DataFrame:
    """Basin attributes used by the regional models: the StreamCat metrics and log drainage area."""
    attrs = pd.read_csv(processed / "attributes.csv", index_col="site")[metrics]
    info = pd.read_csv(processed / "sites.csv", index_col="site")
    attrs["log_area"] = np.log(info.area_km2)
    return attrs.loc[sites]


def load_frames(directory: Path, sites: list[str]) -> dict[str, pd.DataFrame]:
    return {s: pd.read_parquet(directory / f"{s}.parquet") for s in sites}


def temporal_split(frame: pd.DataFrame, test_years: int, validation_years: int) -> dict[str, pd.Timestamp]:
    """Start of the validation and test periods: the test period is the last test_years of the
    nitrate record, the validation period the validation_years before it."""
    last = frame[TARGET].last_valid_index()
    test_start = last - pd.DateOffset(years=test_years) + pd.Timedelta(days=1)
    return {"val_start": test_start - pd.DateOffset(years=validation_years), "test_start": test_start}


def gap_blocks(frame: pd.DataFrame, end: pd.Timestamp, share: float, block_days: tuple[int, int],
               rng: np.random.Generator) -> pd.Series:
    """Boolean mask of hidden days: random non-overlapping blocks before `end` until `share` of the
    nitrate days there are covered."""
    days = frame.index[frame.index < end]
    observed = frame.loc[days, TARGET].notna()
    target = share * observed.sum()
    mask = pd.Series(False, index=frame.index)
    covered, tries = 0, 0
    while covered < target and tries < 10_000:
        tries += 1
        length = int(rng.integers(block_days[0], block_days[1] + 1))
        start = int(rng.integers(0, len(days) - length))
        block = days[start:start + length]
        # keep a week of space between blocks, so each one is a real gap
        if mask.loc[block[0] - pd.Timedelta(days=7):block[-1] + pd.Timedelta(days=7)].any():
            continue
        mask.loc[block] = True
        covered += int(observed.loc[block].sum())
    return mask


def make_splits(frames: dict[str, pd.DataFrame], cfg: dict) -> pd.DataFrame:
    """Role of every (site, day) with a nitrate value: train, val, test (temporal) or gap.

    Also returns, as the `fold` column, the spatial cross-validation fold of each site.
    """
    rng = np.random.default_rng(cfg["seed"])
    sites = list(frames)
    folds = dict(zip(rng.permutation(sites), np.arange(len(sites)) % cfg["spatial_folds"]))
    rows = []
    for site, df in frames.items():
        cut = temporal_split(df, cfg["test_years"], cfg["validation_years"])
        gaps = gap_blocks(df, cut["val_start"], cfg["gap_share"], tuple(cfg["gap_block_days"]), rng)
        role = pd.Series("train", index=df.index)
        role[df.index >= cut["val_start"]] = "val"
        role[df.index >= cut["test_start"]] = "test"
        role[gaps] = "gap"
        role = role[df[TARGET].notna() & df["q_m3s"].notna()]
        rows.append(pd.DataFrame({"site": site, "date": role.index, "role": role.values,
                                  "fold": int(folds[site])}))
    return pd.concat(rows, ignore_index=True)
