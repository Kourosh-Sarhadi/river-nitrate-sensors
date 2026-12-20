"""Step 4: 15-minute nitrate and discharge for every selected site, for the event (C-Q) analysis.

Each site is read one calendar year at a time over its nitrate record (the API serves at most
three years per request). Years already downloaded are skipped, so the script can be started again
after an interruption.

Output: data/raw/usgs_15min/<site>/<year>.parquet with columns no3_mgl, q_m3s, no3_approved,
no3_qual, q_qual, indexed by time in UTC.

Usage:
    python scripts/download_continuous.py --workers 2
"""

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from river_nitrate.config import load_config, resolve
from river_nitrate.data import usgs

log = logging.getLogger("download_continuous")


def fetch(site: str, year: int, path) -> int:
    df = usgs.fetch_continuous(site, f"{year}-01-01T00:00:00Z", f"{year}-12-31T23:59:59Z")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    df.to_parquet(tmp)
    tmp.replace(path)
    return len(df)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    out_dir = resolve(resolve(cfg["paths"]["raw"]) / "usgs_15min")
    sites = pd.read_csv(resolve(cfg["paths"]["processed"]) / "sites.csv", index_col="site",
                        parse_dates=["first", "last"])

    todo = [(site, year, out_dir / site / f"{year}.parquet")
            for site, row in sites.iterrows()
            for year in range(row["first"].year, row["last"].year + 1)]
    total = len(todo)
    todo = [t for t in todo if not t[2].exists()]
    log.info("%d of %d site-years to download", len(todo), total)

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, *t): t[:2] for t in todo}
        for f in tqdm(as_completed(futures), total=len(futures), desc="15-min", mininterval=30):
            try:
                f.result()
            except Exception as exc:  # noqa: BLE001 - report and continue with the other years
                failed.append(futures[f])
                log.error("failed for %s %d: %s", *futures[f], exc)
    if failed:
        raise SystemExit(f"{len(failed)} site-years failed: {failed}; run the script again to resume.")
    log.info("Done")


if __name__ == "__main__":
    main()
