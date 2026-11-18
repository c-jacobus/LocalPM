"""The house figure style: the Physical Review D convention shared by LocalPM, ATLAS (`CG_Wiener_*_PRD`) and KALEIDO.

Serif text with Computer Modern mathematics, inward ticks on all four sides, black 1.2 pt axes, frameless legends,
white surfaces. The categorical hue order is FIXED, never cycled (one hue per entity: a panel that drops a series
never repaints the survivors); it is the ATLAS PRD assignment, and the leading blue/orange pair passes the dataviz
palette validator (adjacent CVD Delta E 24.7, normal-vision 33.6, contrast >= 3:1 on white).

    from hyppm.plotting.style import use_prd_style, SERIES
    use_prd_style()                      # global rcParams, the convention of every *_prd.py script
    with plt.rc_context(prd_rc()): ...   # or scoped
"""
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

# Text tokens (labels, legends, truth marks wear these -- never a series colour).
INK = "#1f1f1e"
MUTED = "#6b6a65"
GRID = "#e4e3de"
SURFACE = "white"
# Categorical series, in fixed order: blue, orange, green, yellow, pink, purple.
SERIES = ("#2a78d6", "#eb6834", "#1a9e77", "#e8a317", "#d95f9e", "#6b4fbb")
# Shared by `font.serif` across the three repositories: Times where installed, DejaVu Serif otherwise
# (Perlmutter has no Times; `Liberation Serif` is the metric-compatible substitute if the Times look is wanted).
FONT_SERIF = ["Times New Roman", "DejaVu Serif"]


def prd_rc(scale=1.0):
    """The PRD rcParams, font sizes multiplied by `scale` (1.0 = the 12 / 15 / 12 pt body / label / tick of the house scripts)."""
    s = float(scale)
    return {
        "font.family": "serif", "font.serif": FONT_SERIF, "mathtext.fontset": "cm",
        "font.size": 12 * s, "axes.labelsize": 15 * s, "axes.titlesize": 15 * s,
        "xtick.labelsize": 12 * s, "ytick.labelsize": 12 * s, "legend.fontsize": 11 * s, "legend.title_fontsize": 11.5 * s,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 5, "ytick.major.size": 5, "xtick.minor.size": 2.5, "ytick.minor.size": 2.5,
        "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.minor.width": 0.7, "ytick.minor.width": 0.7,
        "axes.edgecolor": "black", "axes.linewidth": 1.2, "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black",
        "legend.frameon": False, "legend.handlelength": 1.6,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    }


def use_prd_style(scale=1.0):
    """Apply the house style to the global rcParams (what every `*_prd` script does at import)."""
    plt.rcParams.update(prd_rc(scale))


def tint(color, alpha):
    """A series colour as a translucent RGBA tuple, for fills under its own bold outline."""
    return to_rgba(color, alpha)
