"""Step 8 (question 2): daily modelling dataset and test designs for the modelling group.

Output:
    data/processed/daily/<site>.parquet  prcp_mm, tmax_c, tmin_c, no3_mgl, q_m3s, q_filled
    data/processed/splits.csv            role of each site-day with nitrate (train, val, gap, test)
                                         and the spatial fold of each site

Usage:
    python scripts/build_dataset.py
"""

import pandas as pd

from river_nitrate.config import load_config, resolve
from river_nitrate.dataset import make_splits, site_frame


def main() -> None:
    data_cfg = load_config("configs/data.yaml")
    cfg = load_config("configs/models.yaml")["dataset"]
    raw = resolve(data_cfg["paths"]["raw"])
    processed = resolve(data_cfg["paths"]["processed"])
    out_dir = resolve(processed / "daily")
    sites = pd.read_csv(processed / "sites.csv", index_col="site")
    sites = sites.index[sites.group == "model"]

    frames = {}
    for site in sites:
        daily = pd.read_csv(raw / "usgs_daily" / f"{site}.csv", index_col="date", parse_dates=True)
        weather = pd.read_csv(raw / "gridmet" / f"{site}.csv", index_col="date", parse_dates=True)
        frames[site] = site_frame(daily, weather, cfg["max_q_fill_days"])
        frames[site].to_parquet(out_dir / f"{site}.parquet")

    splits = make_splits(frames, cfg)
    splits.to_csv(processed / "splits.csv", index=False)
    table = splits.pivot_table(index="site", columns="role", values="date", aggfunc="count").fillna(0)
    print(table.sum().astype(int).to_dict(), "| sites:", len(table))
    print("site-days per role, median over sites:", table.median().astype(int).to_dict())


if __name__ == "__main__":
    main()
