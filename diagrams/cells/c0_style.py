# =============================================================================
# Diagrams.ipynb (LocalPM / DiffPM) -- shared style for the paper's concept diagrams.
#
# House PRD convention (hyppm/plotting/style.py, documentation/FIGURE_STYLE.md): serif text, Computer Modern
# mathematics, inward ticks on all four sides, black 1.2 pt axes, frameless legends, white surfaces.
# Layout follows ~/ATLAS/Diagrams.ipynb and ~/KALEIDO/Diagrams.ipynb: frameless panels on an axis-off canvas
# in INCH coordinates, labels drawn as text, minimal words.
# Colour: ONE sequential map, white -> red (the red half of cmocean:balance, the ATLAS red = balance(0.80)),
# plus grey and black, solid or dashed. No other hues.
#
# Data: diagrams/data/ (make_data_engine.py = the DiffPM model itself on a CPU tile; make_data_toy.py =
# BullFrog coefficients, a one-particle step and an ILLUSTRATION PM for particle paths). Figures: diagrams/.
# Run this cell once; every figure cell depends only on it.
# =============================================================================
import os
import sys
import json
import logging
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from cmap import Colormap

HERE = Path.cwd() if (Path.cwd() / "data").is_dir() else Path.cwd() / "diagrams"
REPO = HERE.parent
sys.path.insert(0, str(REPO))
DATA = HERE / "data"
from hyppm.plotting.style import prd_rc, INK

plt.rcParams.update(prd_rc())
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 600, "axes.formatter.use_mathtext": True})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# ---- colour: white -> red, grey, black ---------------------------------------------------------------
_bal = Colormap("cmocean:balance").to_mpl()
REDS = LinearSegmentedColormap.from_list("white_red", _bal(np.linspace(0.5, 0.97, 256)))   # balance's off-white centre -> deep red
RED = _bal(0.80)            # the ATLAS red
DARK_RED = _bal(0.92)
MID_RED = _bal(0.70)
LIGHT_RED = _bal(0.62)
PALE_RED = _bal(0.56)
BLACK = "black"
GREY = "#8c8c8c"            # KALEIDO / ATLAS secondary grey
DARK_GREY = "#666666"       # annotation arrows and their labels
LIGHT_GREY = "#d4d4d4"


def red(t):
    """t in [0, 1] -> a colour of the white -> red map (0 = near white, 1 = deep red)."""
    return REDS(float(np.clip(t, 0, 1)))


# ---- canvas helpers (ATLAS Diagrams.ipynb) -----------------------------------------------------------
def canvas(fig_w, fig_h):
    """Full-bleed axis-off axes in inch coordinates."""
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="white")
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def inset(fig, x0, y0, w, h):
    """A normal (PRD-styled) axes placed at inch coordinates on a canvas figure."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def image_axes(fig, x0, y0, w, h):
    a = inset(fig, x0, y0, w, h)
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_linewidth(0.8)
    return a


def arrow(ax, p0, p1, color=BLACK, lw=1.4, ls="-", ms=11, style="-|>", shrink=0.0, z=5, **kw):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, linestyle=ls,
                        shrinkA=shrink, shrinkB=shrink, zorder=z, **kw)
    ax.add_patch(a)
    return a


def content_bbox(fig, ax, pad=0.04):
    """Bbox (inches) of everything drawn on the canvas `ax` and its child axes, ignoring the invisible canvas rectangle."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    arts = ax.lines + ax.collections + ax.patches + ax.texts + ax.artists
    bbs = [a.get_window_extent(r) for a in arts if a.get_visible()]
    bbs += [a.get_tightbbox(r) for a in fig.axes if a is not ax]
    bb = matplotlib.transforms.Bbox.union([b for b in bbs if b is not None and (b.width > 0 or b.height > 0)])
    return bb.transformed(fig.dpi_scale_trans.inverted()).padded(pad)


def save(fig, ax, name, pad=0.04):
    """diagrams/<name>.pdf + .png, cropped to the drawn content."""
    bb = content_bbox(fig, ax, pad)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", bbox_inches=bb, facecolor="white")
    print(f"saved diagrams/{name}.pdf/.png  ({bb.width:.2f} x {bb.height:.2f} in)")


def label(ax, x, y, s, size=13, color=BLACK, ha="center", va="center", **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, **kw)


def panel_letter(ax, x, y, s):
    return ax.text(x, y, f"({s})", fontsize=13, ha="left", va="top")


# PRD figure widths: one column 3.4 in, two columns 7.0 in
COL, TWO = 3.4, 7.0
