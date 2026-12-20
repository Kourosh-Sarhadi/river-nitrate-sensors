"""Step 13 (question 3): error of annual nitrate loads estimated from monthly samples.

The sensor record is the reference (complete calendar years only). From it, monthly 'grab samples'
are drawn many times (one random day per month), and annual loads are estimated with:
- interpolation: concentration interpolated linearly between samples, times daily discharge;
- WRTDS fitted to the samples, as an agency would;
- regional model alone: the site-held-out prediction of question 2 (LSTM, with XGBoost on the
  few days the LSTM cannot predict), without local samples;
- regional model + samples: that prediction rescaled by the local samples.

Output:
    results/loads/errors.parquet  percent error of every site, year, replicate and method
    results/loads/sites.csv       per site: median and 90th-percentile absolute error, bias,
                                  basin size, flashiness, share of load in the top 10% of days

Usage:
    python scripts/run_loads.py
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

from river_nitrate import loads
from river_nitrate.config import PROJECT_ROOT, load_config, resolve

METHODS = ["interpolation", "WRTDS", "regional model", "regional model + samples"]


def main() -> None:
    data_cfg = load_config("configs/data.yaml")
    cfg = load_config("configs/models.yaml")
    lcfg = cfg["loads"]
    raw = resolve(data_cfg["paths"]["raw"])
    processed = resolve(data_cfg["paths"]["processed"])
    out_dir = resolve(PROJECT_ROOT / "results" / "loads")
    sites = pd.read_csv(processed / "sites.csv", index_col="site")
    sites = sites[sites.group != "no_area"]
    # site-held-out predictions; days the first model cannot predict are taken from the next one
    regional = {}
    for name in reversed(lcfg["regional_models"]):
        p = pd.read_parquet(PROJECT_ROOT / "results" / "models" / f"predictions_{name}.parquet")
        for s, g in p.groupby("site"):
            new = g.set_index("date").pred.clip(lower=0)
            regional[s] = new.combine_first(regional[s]) if s in regional else new
    rng = np.random.default_rng(lcfg["seed"])

    rows, info = [], {}
    for site in tqdm(sites.index, desc="loads"):
        d = pd.read_csv(raw / "usgs_daily" / f"{site}.csv", index_col="date", parse_dates=True)
        c, q = d.no3_mgl, d.q_m3s
        years = loads.complete_years(c, q, lcfg["min_days_per_year"])
        if len(years) < 2:
            continue
        ref = loads.reference_loads(c, q, years)
        index = q.index[q.index.year.isin(years) & q.notna()]
        info[site] = {"years": len(years), "flashiness": loads.flashiness(q),
                      "top10_load_share": loads.top_day_share(c, q, years)}
        reg = regional.get(site)
        if reg is not None:
            est = loads.annual(reg.reindex(index), q.reindex(index), years)
            rows += [{"site": site, "year": y, "replicate": -1, "method": "regional model",
                      "error_pct": 100 * (est[y] - ref[y]) / ref[y]} for y in years]
        for r in range(lcfg["replicates"]):
            samples = loads.monthly_samples(c, rng)
            ests = {"interpolation": loads.estimate_interpolation(samples, index),
                    "WRTDS": loads.estimate_wrtds(samples, q, index, cfg["wrtds"])}
            if reg is not None:
                window = lcfg["correction_half_window_days"]
                ests["regional model + samples"] = loads.estimate_corrected(reg, samples, index, window)
            for method, conc in ests.items():
                est = loads.annual(conc, q.reindex(index), years)
                rows += [{"site": site, "year": y, "replicate": r, "method": method,
                          "error_pct": 100 * (est[y] - ref[y]) / ref[y]} for y in years]

    errors = pd.DataFrame(rows)
    errors.to_parquet(out_dir / "errors.parquet", index=False)
    g = errors.assign(abs_error=errors.error_pct.abs()).groupby(["site", "method"])
    summary = pd.DataFrame({"median_abs_error": g.abs_error.median(), "p90_abs_error": g.abs_error.quantile(0.9),
                            "median_error": g.error_pct.median()}).unstack("method")
    summary.columns = [f"{a}|{b}" for a, b in summary.columns]
    summary = sites[["monitoring_location_name", "state_name", "group", "area_km2"]].join(
        pd.DataFrame.from_dict(info, orient="index"), how="inner").join(summary)
    summary.round(3).to_csv(out_dir / "sites.csv", index_label="site")
    med = errors.assign(abs_error=errors.error_pct.abs()).groupby("method").abs_error.median()
    print(f"{len(info)} sites, {errors[['site', 'year']].drop_duplicates().shape[0]} site-years")
    print("median absolute error of annual load (%):", med.round(1).to_dict())


if __name__ == "__main__":
    main()
