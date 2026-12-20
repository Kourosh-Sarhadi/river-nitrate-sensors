"""Figures for question 1 (C-Q behaviour), from the outputs of analyze_cq.py.

Output (results/figures/):
    cq_hysteresis_flushing.png  site median HI against FI (event behaviour)
    cq_slope_drainage.png       long-term C-Q slope b against tile-drained share of the basin
    cq_example_events.png       C-Q loops of typical events at two contrasting sites

Usage:
    python scripts/plot_cq.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from river_nitrate.cleaning import hourly  # noqa: E402
from river_nitrate.config import PROJECT_ROOT, resolve  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"Midwest (IA, IL, IN)": "#257de0", "Other rivers (MD, PA, KY, FL)": "#f47230",
          "Large rivers": "#00b894"}
MIDWEST = {"Iowa", "Illinois", "Indiana"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def region(row) -> str:
    if row.group == "large":
        return "Large rivers"
    return "Midwest (IA, IL, IN)" if row.state_name in MIDWEST else "Other rivers (MD, PA, KY, FL)"


def scatter(ax, df, x, y):
    for name, color in COLORS.items():
        d = df[df.region == name]
        ax.scatter(d[x], d[y], s=46, color=color, edgecolor="white", linewidth=1.5, label=name, zorder=3)


def fig_hysteresis_flushing(sites, out):
    df = sites[sites.event_flag == "ok"]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.axvline(0, color=TEXT2, lw=0.8)
    scatter(ax, df, "hi_median", "fi_median")
    ax.set(xlim=(-1, 1), ylim=(-1, 1), xlabel="Median hysteresis index HI",
           ylabel="Median flushing index FI")
    kw = dict(color=TEXT2, fontsize=9)
    ax.text(0.97, 0.6, "clockwise, flushing\n(source near the stream)", ha="right", va="top", **kw)
    ax.text(-0.97, 0.97, "anticlockwise, flushing\n(delayed source, e.g. tile drains)", ha="left", va="top", **kw)
    ax.text(-0.97, -0.97, "anticlockwise, diluting", ha="left", va="bottom", **kw)
    ax.text(0.97, -0.97, "clockwise, diluting", ha="right", va="bottom", **kw)
    labels = {"USGS-01493112": "Chesterville Branch, MD", "USGS-01575900": "Chiques Creek, PA",
              "USGS-05517500": "Kankakee River, IN (3 sites)"}
    for site, text in labels.items():
        if site in df.index:
            ax.annotate(text, (df.loc[site, "hi_median"], df.loc[site, "fi_median"]), xytext=(7, -3),
                        textcoords="offset points", fontsize=8, color=TEXT)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8.5,
              handletextpad=0.2, columnspacing=1.0)
    ax.set_title(f"Storm-event nitrate behaviour at {len(df)} rivers "
                 f"({int(df.events_usable.sum())} events)", color=TEXT, pad=28, fontsize=11)
    fig.savefig(out / "cq_hysteresis_flushing.png")
    plt.close(fig)


def fig_slope_drainage(sites, attrs, out):
    df = sites[sites.group != "no_area"].join(attrs[["pctagdrainage"]], how="inner").dropna(subset=["b"])
    rho, p = spearmanr(df.pctagdrainage, df.b)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.axhline(0, color=TEXT2, lw=0.8)
    scatter(ax, df, "pctagdrainage", "b")
    ax.set(xlabel="Tile-drained agricultural land in the basin (%)",
           ylabel="Long-term C-Q slope b (log C vs log Q)")
    p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    ax.set_title(f"Spearman ρ = {rho:.2f} ({p_text}, n = {len(df)} rivers)", color=TEXT, fontsize=10, pad=26)
    ax.text(0.98, 0.03, "b > 0: nitrate rises with flow\nb < 0: nitrate is diluted",
            transform=ax.transAxes, ha="right", va="bottom", color=TEXT2, fontsize=8.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8.5,
              handletextpad=0.2, columnspacing=1.0)
    fig.savefig(out / "cq_slope_drainage.png")
    plt.close(fig)


def fig_example_events(sites, events, processed, out, examples):
    fig, axes = plt.subplots(1, len(examples), figsize=(4.2 * len(examples), 4.0))
    for ax, site in zip(axes, examples):
        ev = events[(events.site == site) & events.usable]
        # the event whose HI and FI are closest to the site medians
        ev = ev[ev.coverage >= 0.95]
        d = np.hypot(ev.hi - ev.hi.median(), ev.fi - ev.fi.median())
        e = ev.loc[d.idxmin()]
        h = hourly(pd.read_parquet(processed / "continuous" / f"{site}.parquet")).loc[e.start:e.end]
        rise, fall = h.loc[:e.peak], h.loc[e.peak:]
        ax.plot(rise.q_m3s, rise.no3_mgl, color="#257de0", lw=2, label="rising limb")
        ax.plot(fall.q_m3s, fall.no3_mgl, color="#f47230", lw=2, label="falling limb")
        ax.scatter(rise.q_m3s.iloc[:1], rise.no3_mgl.iloc[:1], s=40, color=TEXT, zorder=3, label="start")
        name = sites.loc[site, "monitoring_location_name"].split(",")[0].title()
        ax.set_title(f"{name}\n{e.start:%d %b %Y}  HI = {e.hi:+.2f}, FI = {e.fi:+.2f}", fontsize=9.5, color=TEXT)
        ax.set(xlabel="Discharge (m³/s)", ylabel="Nitrate (mg/L as N)")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "cq_example_events.png")
    plt.close(fig)


def main() -> None:
    res = PROJECT_ROOT / "results" / "cq"
    out = resolve(PROJECT_ROOT / "results" / "figures")
    processed = PROJECT_ROOT / "data" / "processed"
    sites = pd.read_csv(res / "sites.csv", index_col="site")
    sites["region"] = sites.apply(region, axis=1)
    events = pd.read_csv(res / "events.csv", parse_dates=["start", "peak", "end"])
    attrs = pd.read_csv(processed / "attributes.csv", index_col="site")

    fig_hysteresis_flushing(sites, out)
    fig_slope_drainage(sites, attrs, out)
    fig_example_events(sites, events, processed, out, ["USGS-05447500", "USGS-01493112"])


if __name__ == "__main__":
    main()
