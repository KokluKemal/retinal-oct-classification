"""
plotstyle.py - one shared look for every figure in the report and the slides.

Colours: a colour-blind-safe categorical set used in a FIXED order
(1st series always blue, 2nd orange, 3rd aqua) and a single-hue blue ramp
for confusion matrices. Text stays grey/black, never the series colour.
"""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = [BLUE, ORANGE, AQUA]          # validated for colour-vision deficiency (all pairs)
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

# light -> dark, one hue: low values recede, high values stand out
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "legend.frameon": False,
    "lines.linewidth": 2,
})


def style_axes(ax, grid_axis="y"):
    """Recessive axes: no top/right frame, light grid behind the data."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    return ax
