"""Shared figure style: colours, site regions and a light matplotlib theme."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
REGION_COLORS = {"Midwest (IA, IL, IN)": BLUE, "Other rivers (MD, PA, KY, FL)": ORANGE,
                 "Large rivers": AQUA}
MODEL_COLORS = {"WRTDS": BLUE, "XGBoost": ORANGE, "LSTM": AQUA}
# diverging pair (blue <-> orange around a grey midpoint), for signed quantities on maps
DIVERGING = ["#1757ac", "#6aabf1", "#efefef", "#f6a36f", "#c1440e"]
MIDWEST = {"Iowa", "Illinois", "Indiana"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlecolor": TEXT, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def region(row: pd.Series) -> str:
    """Region label of a site row with columns group and state_name."""
    if row["group"] == "large":
        return "Large rivers"
    return "Midwest (IA, IL, IN)" if row["state_name"] in MIDWEST else "Other rivers (MD, PA, KY, FL)"


def top_legend(ax, ncol: int = 3) -> None:
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False, fontsize=8.5,
              handletextpad=0.3, columnspacing=1.0)
