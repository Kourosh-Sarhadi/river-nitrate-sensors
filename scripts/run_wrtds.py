"""Step 9 (question 2): WRTDS at each site, fitted to its training and validation days.

One fit per site serves both the temporal test (last years) and the gap-filling test (hidden
blocks), since neither set is used in the fit. WRTDS needs local samples, so it has no
site-held-out result.

Output: results/models/predictions_wrtds.parquet (site, date, pred)

Usage:
    python scripts/run_wrtds.py
"""

import pandas as pd
from tqdm import tqdm

from river_nitrate.config import PROJECT_ROOT, load_config, resolve
from river_nitrate.dataset import TARGET, load_frames
from river_nitrate.wrtds import WRTDS


def main() -> None:
    data_cfg = load_config("configs/data.yaml")
    cfg = load_config("configs/models.yaml")["wrtds"]
    processed = resolve(data_cfg["paths"]["processed"])
    out_dir = resolve(PROJECT_ROOT / "results" / "models")
    splits = pd.read_csv(processed / "splits.csv", parse_dates=["date"])
    frames = load_frames(processed / "daily", sorted(splits.site.unique()))

    preds = []
    for site, df in tqdm(frames.items(), desc="WRTDS"):
        fit_days = splits.date[(splits.site == site) & splits.role.isin(["train", "val"])]
        cal = df.loc[fit_days]
        model = WRTDS(**cfg).fit(cal.index, cal.q_m3s.to_numpy(), cal[TARGET].to_numpy())
        pred = model.predict(df.index, df.q_m3s.to_numpy())
        preds.append(pd.DataFrame({"site": site, "date": df.index, "pred": pred}))
    pd.concat(preds).dropna().to_parquet(out_dir / "predictions_wrtds.parquet", index=False)


if __name__ == "__main__":
    main()
