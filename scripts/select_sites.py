"""Step 1: find USGS nitrate sensor sites, download their daily records and select the study sites.

1. List every daily-mean nitrate sensor series (parameter 99133) published by the USGS.
2. Download daily nitrate and discharge for series spanning at least `min_span_years`.
3. Keep sites with enough nitrate days and discharge on most of them, and sort them into groups:
   model (rivers up to `max_model_area_km2`), large (bigger rivers), no_area (springs, canals).

Output: data/raw/usgs_daily/<site>.csv and data/processed/sites.csv.

Usage:
    python scripts/select_sites.py
"""

import argparse
import logging

import pandas as pd
from tqdm import tqdm

from river_nitrate import selection
from river_nitrate.config import load_config, resolve
from river_nitrate.data import usgs

log = logging.getLogger("select_sites")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    sel = cfg["selection"]
    start, end = cfg["period"]
    raw_daily = resolve(resolve(cfg["paths"]["raw"]) / "usgs_daily")
    processed = resolve(cfg["paths"]["processed"])

    catalog = usgs.daily_series_catalog()
    spans = catalog.groupby("monitoring_location_id").agg(begin=("begin", "min"), end=("end", "max"))
    candidates = spans.index[(spans["end"] - spans["begin"]).dt.days >= sel["min_span_years"] * 365]
    log.info("Nitrate sensor sites: %d, spanning >= %d years: %d", len(spans), sel["min_span_years"], len(candidates))

    rows = []
    for site in tqdm(candidates, desc="daily records"):
        path = raw_daily / f"{site}.csv"
        if path.exists():
            daily = pd.read_csv(path, index_col="date", parse_dates=True)
        else:
            daily = usgs.fetch_daily(site, start, end)
            daily.to_csv(path)
        rows.append({"site": site, **selection.record_summary(daily)})
    summary = pd.DataFrame(rows).set_index("site")

    keep = selection.select(summary, sel["min_no3_days"], sel["min_q_coverage"])
    sites = summary[keep].join(usgs.site_info(list(summary.index[keep])))
    sites["group"] = [selection.assign_group(a, sel["max_model_area_km2"]) for a in sites["area_km2"]]
    sites.round({"completeness": 4, "q_coverage": 4, "mean_no3": 4, "area_km2": 1}).to_csv(processed / "sites.csv")
    log.info("Selected %d sites: %s", len(sites), sites["group"].value_counts().to_dict())


if __name__ == "__main__":
    main()
