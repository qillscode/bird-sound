"""Shared matplotlib style so every figure in the project looks consistent."""
import matplotlib.pyplot as plt

# Single-series color, and categorical order (fixed, never cycled).
BLUE = "#257de0"
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Ordinal quality A > B > C: one hue, dark -> light.
QUALITY = {"A": "#0f4a96", "B": "#257de0", "C": "#84b9f3"}

TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
        "font.size": 9,
    })
