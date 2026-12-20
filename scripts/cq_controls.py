"""Step 7 (question 1): what controls C-Q behaviour, how it changes with season, and where.

For three site-level responses (long-term slope b, median HI, median FI):
- Spearman rank correlation with each StreamCat attribute;
- a random forest on the attributes, scored by leave-one-site-out R2, and the mean absolute SHAP
  value of each attribute from the forest fitted to all sites. With ~40 sites the forest is a way
  to rank attributes, not a predictive model.

Output:
    results/cq/controls_spearman.csv, results/cq/controls_shap.csv
    results/figures/cq_controls.png, cq_seasons.png, cq_map.png

Usage:
    python scripts/cq_controls.py
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from river_nitrate.config import PROJECT_ROOT, load_config, resolve
from river_nitrate.plotting import BLUE, DIVERGING, GRID, TEXT, TEXT2, plt

RESPONSES = {"b": "Long-term C-Q slope b", "hi_median": "Median hysteresis index",
             "fi_median": "Median flushing index"}
LABELS = {
    "pctcrop2019": "Cropland %", "pcturbhi2019": "Urban, high intensity %",
    "pcturbmd2019": "Urban, medium %", "pcturblo2019": "Urban, low %", "pcturbop2019": "Urban, open %",
    "pctwdwet2019": "Woody wetland %", "pcthbwet2019": "Herbaceous wetland %",
    "pctagdrainage": "Tile-drained %", "fert": "Fertiliser N", "manure": "Manure N",
    "cbnf": "Crop N fixation", "npdesdens": "Point sources (NPDES)", "bfi": "Baseflow index",
    "clay": "Soil clay %", "sand": "Soil sand %", "wtdep": "Water-table depth",
    "pctglactilclay": "Clayey glacial till %", "elev": "Elevation", "precip9120": "Precipitation",
    "tmean9120": "Mean temperature", "runoff": "Runoff", "precip_minus_evt": "Precipitation - ET",
}
SEED = 0


def forest_ranking(X: pd.DataFrame, y: pd.Series) -> tuple[float, pd.Series]:
    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.5, random_state=SEED)
    pred = cross_val_predict(rf, X, y, cv=LeaveOneOut())
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    rf.fit(X, y)
    values = shap.TreeExplainer(rf).shap_values(X)
    return float(r2), pd.Series(np.abs(values).mean(axis=0), index=X.columns)


def fig_controls(shap_table, r2, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=False)
    for ax, (resp, title) in zip(axes, RESPONSES.items()):
        s = shap_table[resp].sort_values().tail(8)
        y = np.arange(len(s))
        ax.hlines(y, 0, s.values, color=BLUE, lw=2)
        ax.scatter(s.values, y, color=BLUE, s=36, zorder=3, edgecolor="white", linewidth=1.5)
        ax.set_yticks(y, [LABELS.get(i, i) for i in s.index])
        ax.set_xlim(0, s.max() * 1.15)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{title}\nleave-one-site-out R² = {r2[resp]:.2f}", fontsize=10)
        ax.set_xlabel("Mean |SHAP value|")
    fig.tight_layout()
    fig.savefig(out / "cq_controls.png")
    plt.close(fig)


def fig_seasons(sites, out):
    ok = sites[sites.event_flag == "ok"]
    seasons = ["DJF", "MAM", "JJA", "SON"]
    names = {"DJF": "Winter", "MAM": "Spring", "JJA": "Summer", "SON": "Autumn"}
    panels = [("b", "Long-term C-Q slope b", sites[sites.group != "no_area"]),
              ("hi", "Median hysteresis index", ok), ("fi", "Median flushing index", ok)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    rng = np.random.default_rng(SEED)
    for ax, (key, title, df) in zip(axes, panels):
        data = [df[f"{key}_{s}"].dropna().to_numpy() for s in seasons]
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.boxplot(data, widths=0.5, showfliers=False, medianprops=dict(color=TEXT, lw=1.5),
                   boxprops=dict(color=TEXT2), whiskerprops=dict(color=TEXT2), capprops=dict(color=TEXT2))
        for i, d in enumerate(data, start=1):
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=14, color=BLUE, alpha=0.7,
                       edgecolor="white", linewidth=0.6, zorder=3)
        ax.set_xticks(range(1, 5), [f"{names[s]}\n(n = {len(d)})" for s, d in zip(seasons, data)])
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "cq_seasons.png")
    plt.close(fig)


def fig_map(sites, states, out):
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    states = states[~states.STUSPS.isin(["AK", "HI", "PR"])].to_crs(5070)
    pts = gpd.GeoDataFrame(sites, geometry=gpd.points_from_xy(sites.lon, sites.lat), crs=4326).to_crs(5070)
    panels = [("b", "Long-term C-Q slope b", pts, 1.0),
              ("fi_median", "Median storm flushing index", pts[pts.event_flag == "ok"], 1.0)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    xmin, ymin, xmax, ymax = pts.total_bounds
    for ax, (col, title, df, lim) in zip(axes, panels):
        states.plot(ax=ax, color="#f7f7f7", edgecolor="#bdbdbd", linewidth=0.6)
        sc = ax.scatter(df.geometry.x, df.geometry.y, c=df[col], cmap=cmap,
                        norm=TwoSlopeNorm(0, -lim, lim), s=42, edgecolor=TEXT2, linewidth=0.6, zorder=3)
        ax.set_xlim(xmin - 2e5, xmax + 2e5)
        ax.set_ylim(ymin - 2e5, ymax + 2e5)
        ax.set_axis_off()
        ax.set_title(f"{title} ({len(df)} sites)", fontsize=10)
        cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.01)
        cb.outline.set_edgecolor(GRID)
        cb.ax.tick_params(color=TEXT2, labelcolor=TEXT2)
    axes[0].text(0.02, 0.02, "orange: nitrate rises with flow\nblue: nitrate is diluted",
                 transform=axes[0].transAxes, fontsize=8.5, color=TEXT2)
    axes[1].text(0.02, 0.02, "orange: storms flush nitrate\nblue: storms dilute it",
                 transform=axes[1].transAxes, fontsize=8.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(out / "cq_map.png")
    plt.close(fig)


def main() -> None:
    cfg = load_config("configs/data.yaml")
    res = PROJECT_ROOT / "results" / "cq"
    out = resolve(PROJECT_ROOT / "results" / "figures")
    processed = resolve(cfg["paths"]["processed"])
    sites = pd.read_csv(res / "sites.csv", index_col="site")
    attrs = pd.read_csv(processed / "attributes.csv", index_col="site")[cfg["basins"]["streamcat_metrics"]]

    rho_rows, shap_cols, r2 = [], {}, {}
    for resp in RESPONSES:
        df = sites[[resp]].join(attrs, how="inner").dropna()
        if resp != "b":
            df = df[df.index.isin(sites.index[sites.event_flag == "ok"])]
        for col in attrs.columns:
            rho, p = spearmanr(df[col], df[resp])
            rho_rows.append({"response": resp, "attribute": col, "rho": rho, "p": p, "n": len(df)})
        r2[resp], shap_cols[resp] = forest_ranking(df[attrs.columns], df[resp])
        print(f"{resp}: n = {len(df)}, leave-one-site-out R2 = {r2[resp]:.2f}; top: "
              + ", ".join(shap_cols[resp].sort_values(ascending=False).index[:4]))

    pd.DataFrame(rho_rows).round(4).to_csv(res / "controls_spearman.csv", index=False)
    shap_table = pd.DataFrame(shap_cols)
    shap_table.loc["loo_r2"] = pd.Series(r2)
    shap_table.round(4).to_csv(res / "controls_shap.csv", index_label="attribute")
    fig_controls(shap_table.drop("loo_r2"), r2, out)
    fig_seasons(sites, out)
    states = gpd.read_file(resolve(cfg["paths"]["raw"]) / "boundaries" / "cb_2023_us_state_20m.zip")
    fig_map(sites, states, out)


if __name__ == "__main__":
    main()
