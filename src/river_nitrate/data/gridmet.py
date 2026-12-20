"""Basin-averaged daily meteorology from gridMET (Abatzoglou, 2013).

gridMET is a 1/24 degree (~4 km) daily grid over the contiguous US from 1979 to
the present. Data are read over OPeNDAP, so only the cells around each basin
are transferred. Each basin value is the area-weighted mean of the grid cells
it overlaps, with weights from the exact cell/polygon intersection areas.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box

from river_nitrate.utils import retry

OPENDAP_URL = "http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_met_{var}_1979_CurrentYear_CONUS.nc"
EQUAL_AREA_CRS = 5070  # CONUS Albers equal-area
KELVIN = 273.15


def cell_weights(geometry, lats: np.ndarray, lons: np.ndarray, res: float) -> xr.DataArray:
    """Fraction of the basin area falling in each grid cell (weights sum to 1).

    `geometry` is a basin polygon in EPSG:4326; `lats`/`lons` are cell centres.
    """
    cells = [box(lon - res / 2, lat - res / 2, lon + res / 2, lat + res / 2) for lat in lats for lon in lons]
    # Edges are split into short segments before projecting, so that lines of constant latitude
    # stay (nearly) the same curve in both the cells and the basin outline.
    step = res / 10
    grid = gpd.GeoSeries(cells, crs=4326).segmentize(step).to_crs(EQUAL_AREA_CRS)
    basin = gpd.GeoSeries([geometry], crs=4326).segmentize(step).to_crs(EQUAL_AREA_CRS).iloc[0]
    area = grid.intersection(basin).area.to_numpy().reshape(len(lats), len(lons))
    if area.sum() == 0:
        raise ValueError("Basin does not overlap the grid")
    return xr.DataArray(area / area.sum(), coords={"lat": lats, "lon": lons}, dims=("lat", "lon"))


def weighted_mean(data: xr.DataArray, weights: xr.DataArray) -> pd.Series:
    """Area-weighted mean over lat/lon, renormalising weights where cells are missing."""
    valid = data.notnull()
    total = (data.fillna(0) * weights).sum(("lat", "lon"))
    norm = (valid * weights).sum(("lat", "lon"))
    return (total / norm.where(norm > 0)).to_series()


# A damaged OPeNDAP response can arrive zero-filled or with garbage values without raising an
# error. Every block is therefore read twice and accepted only if both reads are identical,
# and then checked against physical limits.
# Longest plausible run of days on which a variable is exactly zero in every cell of a basin:
MAX_ZERO_RUN_DAYS = {"pr": 150, "pet": 15, "srad": 1, "vpd": 60}
# Plausible range of daily values over the contiguous US (gridMET units):
PHYSICAL_RANGE = {
    "pr": (0.0, 1100.0),      # mm/day
    "pet": (0.0, 30.0),       # mm/day
    "srad": (0.0, 450.0),     # W/m2
    "vpd": (0.0, 10.0),       # kPa
    "tmmx": (225.0, 330.0),   # K
    "tmmn": (225.0, 320.0),   # K
}


def _longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for flag in mask:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def check_chunk(var: str, da: xr.DataArray) -> None:
    """Raise if a downloaded block looks corrupted (zero-filled or out of physical range)."""
    if var in MAX_ZERO_RUN_DAYS:
        all_zero = (da.fillna(0) == 0).all(("lat", "lon")).to_numpy()
        if _longest_run(all_zero) > MAX_ZERO_RUN_DAYS[var]:
            raise ValueError(f"{var}: implausible run of all-zero days, response probably truncated")
    if var in PHYSICAL_RANGE:
        lo, hi = PHYSICAL_RANGE[var]
        if float(da.min()) < lo or float(da.max()) > hi:
            raise ValueError(f"{var}: values outside the plausible range {PHYSICAL_RANGE[var]}")


def _download(var: str, bounds: tuple[float, float, float, float], start, end) -> xr.DataArray:
    lon_min, lat_min, lon_max, lat_max = bounds
    with xr.open_dataset(OPENDAP_URL.format(var=var)) as ds:
        name = next(iter(ds.data_vars))
        # gridMET latitudes are stored north to south
        return ds[name].sel(lat=slice(lat_max, lat_min), lon=slice(lon_min, lon_max), day=slice(start, end)).load()


@retry(attempts=8)
def _read_chunk(var: str, bounds: tuple[float, float, float, float], start, end) -> xr.DataArray:
    first = _download(var, bounds, start, end)
    second = _download(var, bounds, start, end)
    if not first.identical(second):
        raise ValueError(f"{var}: two reads of the same block differ, response damaged in transfer")
    check_chunk(var, first)
    return first


def _read_subset(var: str, bounds: tuple[float, float, float, float], start: str, end: str,
                 chunk_years: int = 10) -> xr.DataArray:
    """Read the period in chunks of a few years; small requests fail less often on the server."""
    first, stop = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    inner = [d for d in pd.date_range(first, stop, freq=f"{chunk_years}YS") if first < d < stop]
    edges = [first, *inner, stop]
    parts = [_read_chunk(var, bounds, a, b - pd.Timedelta(days=1)) for a, b in zip(edges[:-1], edges[1:])]
    return xr.concat(parts, dim="day")


def basin_forcing(geometry, variables: dict[str, str], start: str, end: str) -> pd.DataFrame:
    """Daily basin-averaged forcing for one basin.

    `variables` maps gridMET short names (e.g. "pr") to output column names.
    Temperatures are converted from K to degC.
    """
    res = 1 / 24
    lon_min, lat_min, lon_max, lat_max = geometry.bounds
    bounds = (lon_min - res, lat_min - res, lon_max + res, lat_max + res)

    columns, weights = {}, None
    for var, column in variables.items():
        da = _read_subset(var, bounds, start, end)
        if weights is None:
            weights = cell_weights(geometry, da.lat.values, da.lon.values, res)
        series = weighted_mean(da, weights)
        if var in ("tmmx", "tmmn"):
            series = series - KELVIN
        columns[column] = series

    df = pd.DataFrame(columns)
    df.index = pd.to_datetime(df.index).rename("date")
    return df.reindex(pd.date_range(start, end, freq="D", name="date"))
