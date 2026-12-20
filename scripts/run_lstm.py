"""Step 11 (question 2): regional LSTM for daily nitrate, in the same two designs as XGBoost.

For each design, one network per seed is trained and the predictions of the seeds are averaged.

Output: results/models/predictions_lstm.parquet, predictions_lstm_spatial.parquet,
        lstm_training.csv (best epoch of each run)

Usage:
    python scripts/run_lstm.py
"""

import logging

import numpy as np
import pandas as pd
import torch

from river_nitrate.config import PROJECT_ROOT, load_config, resolve
from river_nitrate.dataset import load_frames, static_table
from river_nitrate.lstm import SiteArrays, fit_stats, predict, train

log = logging.getLogger("run_lstm")


def run(design: str, cfg, frames, static, splits, train_rows, val_rows, predict_rows) -> tuple[pd.DataFrame, list]:
    stats = fit_stats(frames, static, train_rows)
    data = SiteArrays(frames, static, stats, cfg["seq_length"], cfg["device"])
    train_pairs, val_pairs = data.pairs(train_rows), data.pairs(val_rows)
    pred_pairs = data.pairs(predict_rows)
    log.info("%s: %d training and %d validation samples", design, len(train_pairs), len(val_pairs))
    runs, preds = [], []
    for seed in cfg["seeds"]:
        model, best_epoch = train(seed, cfg, data, train_pairs, val_pairs)
        preds.append(predict(model, data, pred_pairs))
        runs.append({"design": design, "seed": seed, "best_epoch": best_epoch})
        del model
        torch.cuda.empty_cache()
    p = pred_pairs.cpu().numpy()
    out = pd.DataFrame({"site": np.array(data.sites)[p[:, 0]], "date": data.dates[p[:, 1]],
                        "pred": np.mean(preds, axis=0) * stats["y_std"] + stats["y_mean"]})
    return out, runs


def all_days(frames, sites) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({"site": s, "date": frames[s].index}) for s in sites], ignore_index=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data_cfg = load_config("configs/data.yaml")
    cfg = load_config("configs/models.yaml")["lstm"]
    processed = resolve(data_cfg["paths"]["processed"])
    out_dir = resolve(PROJECT_ROOT / "results" / "models")
    splits = pd.read_csv(processed / "splits.csv", parse_dates=["date"])
    sites = sorted(splits.site.unique())
    frames = load_frames(processed / "daily", sites)
    static = static_table(processed, data_cfg["basins"]["streamcat_metrics"], sites)
    runs = []

    pred, r = run("temporal", cfg, frames, static, splits, splits[splits.role == "train"],
                  splits[splits.role == "val"], all_days(frames, sites))
    pred.to_parquet(out_dir / "predictions_lstm.parquet", index=False)
    runs += r

    fold_of = splits.drop_duplicates("site").set_index("site").fold
    preds = []
    for k in sorted(fold_of.unique()):
        held = list(fold_of.index[fold_of == k])
        other = splits[~splits.site.isin(held)]
        pred, r = run(f"spatial fold {k}", cfg, frames, static, splits,
                      other[other.role.isin(["train", "gap", "test"])], other[other.role == "val"],
                      all_days(frames, held))
        preds.append(pred)
        runs += r
    pd.concat(preds).to_parquet(out_dir / "predictions_lstm_spatial.parquet", index=False)
    pd.DataFrame(runs).to_csv(out_dir / "lstm_training.csv", index=False)


if __name__ == "__main__":
    main()
