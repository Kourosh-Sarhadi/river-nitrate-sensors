"""Step 2: basin boundaries and attributes for the selected sites.

1. NHDPlus COMID of every site (NLDI).
2. Basin polygons for the rivers of the modelling group (NLDI), with their area compared to the USGS
   drainage area. Larger rivers do not need polygons: they get no basin-averaged weather.
3. StreamCat attributes of the upstream watershed for every site with a COMID.

Output: data/processed/basins.gpkg (polygons) and data/processed/attributes.csv (one row per site:
COMID, NLDI area, area check and StreamCat attributes).

Usage:
    python scripts/download_basins.py
"""

import argparse
import logging

import geopandas as gpd
import pandas as pd
from tqdm import tqdm

from river_nitrate.config import load_config, resolve
from river_nitrate.data import basins

log = logging.getLogger("download_basins")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    processed = resolve(cfg["paths"]["processed"])
    sites = pd.read_csv(processed / "sites.csv", index_col="site")

    comids = {site: basins.comid(site) for site in tqdm(sites.index, desc="COMID")}
    attrs = pd.DataFrame({"comid": pd.Series(comids, dtype="Int64")})
    log.info("COMID found for %d of %d sites", attrs["comid"].notna().sum(), len(attrs))

    model_sites = sites.index[sites["group"] == "model"]
    polygons = {site: basins.basin(site) for site in tqdm(model_sites, desc="basins")}
    gdf = gpd.GeoDataFrame({"site": list(polygons)}, geometry=list(polygons.values()), crs=4326).set_index("site")
    gdf["nldi_area_km2"] = basins.area_km2(gdf.geometry)
    gdf["usgs_area_km2"] = sites.loc[gdf.index, "area_km2"]
    gdf["area_discrepancy"] = (gdf["nldi_area_km2"] / gdf["usgs_area_km2"] - 1).abs()
    gdf["area_ok"] = gdf["area_discrepancy"] <= cfg["basins"]["max_area_discrepancy"]
    gdf.to_file(processed / "basins.gpkg", driver="GPKG")
    bad = gdf[~gdf["area_ok"]]
    if len(bad):
        log.warning("Basin area differs from USGS by more than %.0f%% at: %s",
                    100 * cfg["basins"]["max_area_discrepancy"],
                    ", ".join(f"{s} ({d:+.0%})" for s, d in zip(bad.index, bad["nldi_area_km2"] / bad["usgs_area_km2"] - 1)))

    known = attrs["comid"].dropna().astype(int)
    sc = basins.streamcat(sorted(set(known)), cfg["basins"]["streamcat_metrics"])
    attrs = attrs.join(known.rename("comid_int").to_frame().join(sc, on="comid_int").drop(columns="comid_int"))
    attrs = attrs.join(gdf[["nldi_area_km2", "area_discrepancy", "area_ok"]])
    attrs.index.name = "site"
    attrs.round(4).to_csv(processed / "attributes.csv")
    log.info("Attributes for %d sites written; %d polygons in basins.gpkg", attrs["pctcrop2019"].notna().sum(), len(gdf))


if __name__ == "__main__":
    main()
