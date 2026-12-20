"""Step 3: basin-averaged daily weather from gridMET for the rivers of the modelling group.

Each basin is read over OPeNDAP from `spinup_days` before its first nitrate value to the last day
gridMET provides, and averaged with exact cell/polygon area weights. Basins already downloaded are
skipped, so the script can be started again after an interruption.

Output: data/raw/gridmet/<site>.csv with columns prcp_mm, tmax_c, tmin_c.

Usage:
    python scripts/download_gridmet.py --workers 2
"""

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed

import geopandas as gpd
import pandas as pd
import xarray as xr
from tqdm import tqdm

from river_nitrate.config import load_config, resolve
from river_nitrate.data import gridmet

log = logging.getLogger("download_gridmet")


def fetch(site: str, geometry, variables: dict, start: str, end: str, path) -> str:
    df = gridmet.basin_forcing(geometry, variables, start, end)
    tmp = path.with_suffix(".part")
    df.round(4).to_csv(tmp)
    tmp.replace(path)
    return site


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    processed = resolve(cfg["paths"]["processed"])
    out_dir = resolve(resolve(cfg["paths"]["raw"]) / "gridmet")
    sites = pd.read_csv(processed / "sites.csv", index_col="site", parse_dates=["first"])
    polygons = gpd.read_file(processed / "basins.gpkg").set_index("site")

    with xr.open_dataset(gridmet.OPENDAP_URL.format(var="pr")) as ds:
        end = pd.Timestamp(ds.day.values[-1]).strftime("%Y-%m-%d")
    log.info("gridMET available to %s", end)

    spinup = pd.Timedelta(days=cfg["gridmet"]["spinup_days"])
    todo = {}
    for site in polygons.index:
        path = out_dir / f"{site}.csv"
        if not path.exists():
            start = (sites.loc[site, "first"] - spinup).strftime("%Y-%m-%d")
            todo[site] = (polygons.loc[site, "geometry"], start, path)
    log.info("%d of %d basins to download", len(todo), len(polygons))

    failed = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, site, geom, cfg["gridmet"]["variables"], start, end, path): site
                   for site, (geom, start, path) in todo.items()}
        for f in tqdm(as_completed(futures), total=len(futures), desc="gridMET"):
            try:
                f.result()
            except Exception as exc:  # noqa: BLE001 - report and continue with the other basins
                failed.append(futures[f])
                log.error("gridMET failed for %s: %s", futures[f], exc)
    if failed:
        raise SystemExit(f"gridMET failed for {failed}; run the script again to resume.")
    log.info("Done")


if __name__ == "__main__":
    main()
