"""Step 5: clean the 15-minute records (see river_nitrate.cleaning for the rules).

Output: data/processed/continuous/<site>.parquet (no3_mgl, q_m3s, q_estimated on a regular grid)
and data/processed/cleaning_report.csv with what was changed at each site.

Usage:
    python scripts/clean_continuous.py
"""

import argparse
import logging

import pandas as pd
from tqdm import tqdm

from river_nitrate.cleaning import clean_continuous
from river_nitrate.config import load_config, resolve

log = logging.getLogger("clean_continuous")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    raw_dir = resolve(cfg["paths"]["raw"]) / "usgs_15min"
    processed = resolve(cfg["paths"]["processed"])
    out_dir = resolve(processed / "continuous")
    sites = pd.read_csv(processed / "sites.csv", index_col="site")

    report = {}
    for site in tqdm(sites.index, desc="clean"):
        parts = [pd.read_parquet(f) for f in sorted((raw_dir / site).glob("*.parquet"))]
        raw = pd.concat([p for p in parts if len(p)])
        clean, report[site] = clean_continuous(raw)
        clean.to_parquet(out_dir / f"{site}.parquet")

    report = pd.DataFrame.from_dict(report, orient="index").rename_axis("site")
    report["removed_pct"] = (100 * (report.no3_equip + report.no3_out_of_range + report.no3_spikes)
                             / report.no3_raw).round(3)
    report.to_csv(processed / "cleaning_report.csv")
    log.info("Removed %.2f%% of nitrate readings overall (median site %.2f%%)",
             100 * (report.no3_equip + report.no3_out_of_range + report.no3_spikes).sum() / report.no3_raw.sum(),
             report.removed_pct.median())


if __name__ == "__main__":
    main()
