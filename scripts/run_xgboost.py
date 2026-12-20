"""Step 10 (question 2): one regional XGBoost model for daily nitrate.

Two designs:
- temporal / gap filling: trained on the training days of all sites, early stopping on the
  validation days; predicts every day (test years and hidden blocks are never seen);
- site-held-out: for each spatial fold, trained on all days of the other sites (early stopping on
  their validation days) and used to predict the sites of the fold.

Output: results/models/predictions_xgboost.parquet, predictions_xgboost_spatial.parquet,
        feature_importance_xgboost.csv

Usage:
    python scripts/run_xgboost.py
"""

import pandas as pd
import xgboost as xgb

from river_nitrate.config import PROJECT_ROOT, load_config, resolve
from river_nitrate.dataset import TARGET, load_frames, static_table
from river_nitrate.features import daily_features


def fit(cfg, train: pd.DataFrame, val: pd.DataFrame, features: list[str]) -> xgb.XGBRegressor:
    params = {k: v for k, v in cfg.items() if k != "early_stopping_rounds"}
    model = xgb.XGBRegressor(**params, early_stopping_rounds=cfg["early_stopping_rounds"],
                             tree_method="hist", device="cuda", random_state=0)
    model.fit(train[features], train[TARGET], eval_set=[(val[features], val[TARGET])], verbose=False)
    return model


def main() -> None:
    data_cfg = load_config("configs/data.yaml")
    cfg = load_config("configs/models.yaml")["xgboost"]
    processed = resolve(data_cfg["paths"]["processed"])
    out_dir = resolve(PROJECT_ROOT / "results" / "models")
    splits = pd.read_csv(processed / "splits.csv", parse_dates=["date"])
    sites = sorted(splits.site.unique())
    frames = load_frames(processed / "daily", sites)
    static = static_table(processed, data_cfg["basins"]["streamcat_metrics"], sites)

    table = pd.concat([daily_features(df, static.loc[s]).assign(site=s, **{TARGET: df[TARGET]})
                       .rename_axis("date").reset_index() for s, df in frames.items()], ignore_index=True)
    table = table[table.logq.notna()]
    features = [c for c in table.columns if c not in ("site", "date", TARGET)]
    table = table.merge(splits[["site", "date", "role"]], on=["site", "date"], how="left")
    fold_of = splits.drop_duplicates("site").set_index("site").fold

    model = fit(cfg, table[table.role == "train"], table[table.role == "val"], features)
    print(f"temporal: best iteration {model.best_iteration}")
    pd.DataFrame({"site": table.site, "date": table.date, "pred": model.predict(table[features])}) \
        .to_parquet(out_dir / "predictions_xgboost.parquet", index=False)
    pd.Series(model.get_booster().get_score(importance_type="gain"), name="gain") \
        .sort_values(ascending=False).to_csv(out_dir / "feature_importance_xgboost.csv", index_label="feature")

    preds = []
    for k in sorted(fold_of.unique()):
        test_sites = fold_of.index[fold_of == k]
        other = table[~table.site.isin(test_sites)]
        model = fit(cfg, other[other.role.isin(["train", "gap", "test"])], other[other.role == "val"], features)
        held = table[table.site.isin(test_sites)]
        preds.append(pd.DataFrame({"site": held.site, "date": held.date, "pred": model.predict(held[features])}))
        print(f"fold {k}: {len(test_sites)} sites held out, best iteration {model.best_iteration}")
    pd.concat(preds).to_parquet(out_dir / "predictions_xgboost_spatial.parquet", index=False)


if __name__ == "__main__":
    main()
