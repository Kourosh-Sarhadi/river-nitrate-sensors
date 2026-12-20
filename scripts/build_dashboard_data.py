"""Step 15: pack the results into a small bundle for the Streamlit dashboard.

The bundle (dashboard/data/) is committed, so the dashboard runs from a fresh clone without
downloading data or retraining models.

Usage:
    python scripts/build_dashboard_data.py
"""

import pandas as pd

from river_nitrate.cleaning import hourly
from river_nitrate.config import PROJECT_ROOT, load_config, resolve

PREDICTIONS = {"wrtds": "WRTDS", "xgboost": "XGBoost", "lstm": "LSTM",
               "xgboost_spatial": "XGBoost (site held out)", "lstm_spatial": "LSTM (site held out)"}


def main() -> None:
    cfg = load_config("configs/data.yaml")
    raw = resolve(cfg["paths"]["raw"])
    processed = resolve(cfg["paths"]["processed"])
    res = PROJECT_ROOT / "results"
    out = resolve(PROJECT_ROOT / "dashboard" / "data")

    sites = pd.read_csv(res / "cq" / "sites.csv", index_col="site")
    loads = pd.read_csv(res / "loads" / "sites.csv", index_col="site")
    sites = sites.join(loads[[c for c in loads.columns if "|" in c or c in ("years", "flashiness")]])
    sites.to_csv(out / "sites.csv")

    preds = {name: pd.read_parquet(res / "models" / f"predictions_{f}.parquet").set_index(["site", "date"]).pred
             for f, name in PREDICTIONS.items()}
    splits = pd.read_csv(processed / "splits.csv", parse_dates=["date"]).set_index(["site", "date"]).role
    frames = []
    for site in sites.index:
        d = pd.read_csv(raw / "usgs_daily" / f"{site}.csv", index_col="date", parse_dates=True)
        d = d.loc[d.no3_mgl.first_valid_index():d.no3_mgl.last_valid_index(), ["no3_mgl", "q_m3s"]]
        d = d.assign(site=site).reset_index().set_index(["site", "date"])
        frames.append(d)
    daily = pd.concat(frames)
    for name, p in preds.items():
        daily[name] = p.reindex(daily.index)
    daily["role"] = splits.reindex(daily.index)
    daily.reset_index().astype({c: "float32" for c in ["no3_mgl", "q_m3s", *PREDICTIONS.values()]}) \
        .to_parquet(out / "daily.parquet", index=False)

    events = pd.read_csv(res / "cq" / "events.csv", parse_dates=["start", "peak", "end"])
    events = events[events.usable & events.site_flag.eq("ok")]
    cols = ["site", "start", "peak", "end", "q_start", "q_peak", "hi", "fi", "c_start", "c_peak", "season"]
    events[cols].reset_index(drop=True).rename_axis("event").to_csv(out / "events.csv")
    loops = []
    for site, g in events.groupby("site"):
        h = hourly(pd.read_parquet(processed / "continuous" / f"{site}.parquet"))
        for i, e in g.iterrows():
            w = h.loc[e.start:e.end, ["no3_mgl", "q_m3s"]].dropna()
            loops.append(w.assign(event=i, after_peak=w.index > e.peak))
    loops = pd.concat(loops).reset_index()
    events_idx = {old: new for new, old in enumerate(events.index)}
    loops["event"] = loops.event.map(events_idx)
    loops.astype({"no3_mgl": "float32", "q_m3s": "float32"}).to_parquet(out / "event_loops.parquet", index=False)

    pd.read_csv(res / "models" / "metrics.csv").to_csv(out / "model_metrics.csv", index=False)
    size = sum(f.stat().st_size for f in out.iterdir()) / 1e6
    print(f"dashboard bundle: {size:.1f} MB")


if __name__ == "__main__":
    main()
