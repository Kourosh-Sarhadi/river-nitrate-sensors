"""Step 12 (question 2): skill of WRTDS, XGBoost and the LSTM in the three tests, and figures.

Tests: temporal (last three years of each record), gap filling (hidden 2-8 week blocks) and sites
without sensors (site-held-out folds; regional models only). Within a test, every model is scored
on the same days: those for which all the models compared have a prediction.

Output:
    results/models/metrics.csv          one row per site, test and model
    results/models/metrics_summary.csv  medians over sites
    results/figures/models_skill.png, models_example.png

Usage:
    python scripts/evaluate_models.py
"""

import numpy as np
import pandas as pd

from river_nitrate import metrics
from river_nitrate.config import PROJECT_ROOT, load_config, resolve
from river_nitrate.dataset import TARGET, load_frames
from river_nitrate.plotting import MODEL_COLORS, TEXT, TEXT2, plt, top_legend

TESTS = {
    "temporal": {"roles": ["test"], "models": {"WRTDS": "wrtds", "XGBoost": "xgboost", "LSTM": "lstm"}},
    "gap filling": {"roles": ["gap"], "models": {"WRTDS": "wrtds", "XGBoost": "xgboost", "LSTM": "lstm"}},
    "sites without sensors": {"roles": ["train", "val", "gap", "test"],
                              "models": {"XGBoost": "xgboost_spatial", "LSTM": "lstm_spatial"}},
}


def score(splits, frames, preds) -> pd.DataFrame:
    rows = []
    for test, spec in TESTS.items():
        for site, g in splits[splits.role.isin(spec["roles"])].groupby("site"):
            df = frames[site]
            sims = {m: preds[f].get(site, pd.Series(dtype=float)).reindex(g.date) for m, f in spec["models"].items()}
            common = pd.concat(sims, axis=1).dropna().index
            if len(common) < 30:
                continue
            for model, sim in sims.items():
                r = metrics.evaluate(df[TARGET].loc[common], sim.loc[common], df.q_m3s.loc[common])
                rows.append({"site": site, "test": test, "model": model, **r})
    return pd.DataFrame(rows)


def fig_skill(m, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, test in zip(axes, TESTS):
        d = m[m.test == test]
        models = list(TESTS[test]["models"])
        for i, model in enumerate(models):
            v = d.loc[d.model == model, "KGE"].clip(lower=-1).dropna()
            ax.boxplot([v], positions=[i], widths=0.5, showfliers=False,
                       medianprops=dict(color=TEXT, lw=1.5), boxprops=dict(color=TEXT2),
                       whiskerprops=dict(color=TEXT2), capprops=dict(color=TEXT2))
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=16, color=MODEL_COLORS[model],
                       edgecolor="white", linewidth=0.6, zorder=3, label=model)
            ax.text(i, 1.04, f"{v.median():.2f}", ha="center", fontsize=9, color=TEXT)
        ax.set_xticks(range(len(models)), models)
        ax.set_ylim(-1.05, 1.12)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{test.capitalize()} ({d.site.nunique()} sites)", fontsize=10, pad=14)
    axes[0].set_ylabel("KGE per site (values below -1 shown at -1)")
    fig.tight_layout()
    fig.savefig(out / "models_skill.png")
    plt.close(fig)


def fig_example(site, splits, frames, preds, names, out):
    days = splits.date[(splits.site == site) & (splits.role == "test")]
    start, end = days.min(), days.max()
    df = frames[site].loc[start:end]
    fig, (ax_q, ax) = plt.subplots(2, 1, figsize=(11, 5), sharex=True, gridspec_kw={"height_ratios": [1, 2.2]})
    ax_q.fill_between(df.index, df.q_m3s, color="#cce3fd", lw=0)
    ax_q.set_ylabel("Q (m³/s)")
    ax.plot(df.index, df[TARGET], color=TEXT, lw=1.4, label="Sensor")
    for model in ("WRTDS", "XGBoost", "LSTM"):
        p = preds[{"WRTDS": "wrtds", "XGBoost": "xgboost", "LSTM": "lstm"}[model]].get(site)
        if p is not None:
            ax.plot(p.loc[start:end], color=MODEL_COLORS[model], lw=1.2, label=model)
    ax.set_ylabel("Nitrate (mg/L as N)")
    top_legend(ax, ncol=4)
    ax_q.set_title(f"{names[site]}: temporal test period", fontsize=10, pad=6)
    fig.tight_layout()
    fig.savefig(out / "models_example.png")
    plt.close(fig)


def main() -> None:
    data_cfg = load_config("configs/data.yaml")
    processed = resolve(data_cfg["paths"]["processed"])
    res = PROJECT_ROOT / "results" / "models"
    out = resolve(PROJECT_ROOT / "results" / "figures")
    splits = pd.read_csv(processed / "splits.csv", parse_dates=["date"])
    frames = load_frames(processed / "daily", sorted(splits.site.unique()))
    preds = {}
    for f in ("wrtds", "xgboost", "lstm", "xgboost_spatial", "lstm_spatial"):
        p = pd.read_parquet(res / f"predictions_{f}.parquet")
        preds[f] = {s: g.set_index("date").pred for s, g in p.groupby("site")}

    m = score(splits, frames, preds)
    m.round(4).to_csv(res / "metrics.csv", index=False)
    summary = m.groupby(["test", "model"])[["NSE", "KGE", "PBIAS", "monthly_error_pct", "KGE_high_flow"]].median()
    summary["sites"] = m.groupby(["test", "model"]).site.nunique()
    summary.round(3).to_csv(res / "metrics_summary.csv")
    print(summary.round(2).to_string())

    fig_skill(m, out)
    names = pd.read_csv(processed / "sites.csv", index_col="site").monitoring_location_name.str.title()
    t = m[(m.test == "temporal") & (m.model == "XGBoost")].set_index("site").KGE
    fig_example(t.sort_values().index[len(t) // 2], splits, frames, preds, names, out)   # median site


if __name__ == "__main__":
    main()
