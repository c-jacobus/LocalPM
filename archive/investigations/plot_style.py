"""Session-2 request: adopt KALEIDO's own plotting standards (`~/KALEIDO/Stat_Plots.ipynb`) as
this project's DEFAULT plotting style going forward, matching this project's own established
convention of reusing `~/KALEIDO/end_to_end_lightcone.py`'s "PRD STYLE SETTINGS" block verbatim
elsewhere. Import `apply_style()` at the top of any new plotting script in this project.
"""
import matplotlib.pyplot as plt
import numpy as onp

try:
    import cmocean
    PHASE_CMAP = cmocean.cm.phase
except ImportError:
    PHASE_CMAP = plt.get_cmap("twilight")


def apply_style():
    """Verbatim from `~/KALEIDO/Stat_Plots.ipynb` (repeated ~5x through that notebook)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "legend.fontsize": 11,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.linewidth": 1.2,
    })


def color_sequence(n, cmap=None):
    cmap = cmap or PHASE_CMAP
    return cmap(onp.linspace(0.1, 0.9, n))


def savefig_both(fig, path_no_ext, dpi=300):
    fig.savefig(f"{path_no_ext}.pdf", dpi=dpi, bbox_inches="tight")
    fig.savefig(f"{path_no_ext}.png", dpi=dpi, bbox_inches="tight")
