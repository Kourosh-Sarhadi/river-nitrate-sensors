"""Figures for question 3, from the outputs of run_loads.py.

Output (results/figures/):
    loads_error_methods.png   annual load error of each method (all site-years and replicates)
    loads_error_controls.png  site median error against basin size and load concentration

Usage:
    python scripts/plot_loads.py
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from river_nitrate.config import PROJECT_ROOT, resolve
from river_nitrate.plotting import AQUA, BLUE, ORANGE, TEXT, TEXT2, plt, top_legend

METHODS = {"interpolation": BLUE, "WRTDS": ORANGE, "regional model + samples": AQUA,
           "regional model": "#f2a600"}
LABELS = {"interpolation": "Interpolation", "WRTDS": "WRTDS", "regional model + samples": "Regional model\n+ samples",
          "regional model": "Regional model\n(no samples)"}


def fig_methods(errors, out):
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.axhline(0, color=TEXT2, lw=0.8)
    for i, (m, color) in enumerate(METHODS.items()):
        v = errors.loc[errors.method == m, "error_pct"].clip(-100, 100)
        parts = ax.violinplot([v], positions=[i], widths=0.8, showextrema=False)
        for b in parts["bodies"]:
            b.set_facecolor(color)
            b.set_alpha(0.35)
            b.set_edgecolor(color)
        q = np.percentile(v, [10, 25, 50, 75, 90])
        ax.vlines(i, q[0], q[4], color=color, lw=1.5)
        ax.vlines(i, q[1], q[3], color=color, lw=5)
        ax.scatter(i, q[2], color="white", edgecolor=TEXT, s=30, zorder=3)
    med = {m: errors.loc[errors.method == m, "error_pct"].abs().median() for m in METHODS}
    ax.set_xticks(range(len(METHODS)), [f"{LABELS[m]}\nmedian |error| {med[m]:.0f}%" for m in METHODS])
    ax.set_ylim(-100, 100)
    ax.set_ylabel("Annual load error (%)")
    ax.grid(axis="x", visible=False)
    n = errors[["site", "year"]].drop_duplicates().shape[0]
    ax.set_title(f"Annual nitrate loads from monthly samples vs sensor loads ({n} site-years)", fontsize=10)
    fig.savefig(out / "loads_error_methods.png")
    plt.close(fig)


def fig_controls(sites, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (col, xlabel, log) in zip(axes, [("area_km2", "Drainage area (km²)", True),
                                             ("top10_load_share", "Share of annual load in the top 10% of days", False)]):
        for m in ("interpolation", "WRTDS"):
            y = sites[f"median_abs_error|{m}"]
            ax.scatter(sites[col], y, s=36, color=METHODS[m], edgecolor="white", linewidth=1.2, label=LABELS[m], zorder=3)
            rho, p = spearmanr(sites[col], y, nan_policy="omit")
            ax.text(0.98, 0.04 + 0.07 * (m == "interpolation"), f"{LABELS[m]}: ρ = {rho:.2f} ({'p < 0.01' if p < 0.01 else f'p = {p:.2f}'})",
                    transform=ax.transAxes, fontsize=8.5, color=TEXT, ha="right", va="bottom")
        if log:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Median absolute annual load error (%)")
    top_legend(axes[0], ncol=2)
    fig.tight_layout()
    fig.savefig(out / "loads_error_controls.png")
    plt.close(fig)


def main() -> None:
    res = PROJECT_ROOT / "results" / "loads"
    out = resolve(PROJECT_ROOT / "results" / "figures")
    errors = pd.read_parquet(res / "errors.parquet")
    sites = pd.read_csv(res / "sites.csv", index_col="site")
    fig_methods(errors, out)
    fig_controls(sites, out)


if __name__ == "__main__":
    main()
