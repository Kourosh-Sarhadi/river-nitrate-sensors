"""Basin boundaries (USGS NLDI) and basin attributes (EPA StreamCat).

NLDI links each USGS gauge to its NHDPlus V2 catchment (COMID) and returns the upstream basin.
StreamCat gives landscape attributes for the whole upstream watershed of every NHDPlus V2 catchment
(Hill et al., 2016).
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import shape

from river_nitrate.utils import retry

NLDI = "https://api.water.usgs.gov/nldi/linked-data/nwissite/{site}"
STREAMCAT = "https://api.epa.gov/StreamCat/streams/metrics"
EQUAL_AREA_CRS = 5070  # CONUS Albers equal-area


@retry()
def comid(site: str) -> int | None:
    """NHDPlus V2 COMID of the catchment containing a USGS site (None when NLDI has no link)."""
    r = requests.get(NLDI.format(site=site), timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    features = r.json().get("features", [])
    value = features[0]["properties"].get("comid") if features else None
    return int(value) if value not in (None, "") else None


@retry()
def basin(site: str):
    """Upstream basin polygon of a USGS site (EPSG:4326).

    The basin ends at the outlet of the NHDPlus catchment holding the gauge (splitting it at the gauge
    itself fails on the NLDI server), so it can be slightly larger than the true drainage area.
    """
    r = requests.get(NLDI.format(site=site) + "/basin", params={"simplified": "false"},
                     timeout=300)
    r.raise_for_status()
    return shape(r.json()["features"][0]["geometry"])


def area_km2(geometries: gpd.GeoSeries) -> pd.Series:
    """Polygon areas in km2, computed in an equal-area projection."""
    return geometries.to_crs(EQUAL_AREA_CRS).area / 1e6


@retry()
def streamcat(comids: list[int], metrics: list[str], aoi: str = "ws") -> pd.DataFrame:
    """StreamCat metrics for the upstream watershed ('ws') of each COMID, indexed by COMID.

    Column names are the metric names without the AOI suffix, e.g. 'pctcrop2019'.
    """
    r = requests.get(STREAMCAT, params={"name": ",".join(metrics), "comid": ",".join(map(str, comids)),
                                        "aoi": aoi}, timeout=120)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["items"]).set_index("comid")
    df.columns = [c.removesuffix(aoi) for c in df.columns]
    missing = sorted(set(m.lower() for m in metrics) - set(df.columns))
    if missing:
        raise KeyError(f"StreamCat returned no values for {missing}")
    return df
