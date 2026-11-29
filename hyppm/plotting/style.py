"""The house figure style: the Physical Review D convention shared by LocalPM, ATLAS (`CG_Wiener_*_PRD`) and KALEIDO.

Computer Modern text AND mathematics (the LaTeX / JCAP face; user decision 2026-11-19), inward ticks on all four sides, black 1.2 pt axes, frameless legends,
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
# Computer Modern for text as well as mathematics (user, 2026-11-19: "Go for Computer modern ... use going forward in all
# figures"). Matplotlib ships the Bakoma CM faces (cmr10 / cmb10 / cmss10 / cmtt10 + the math cmmi10 / cmsy10 / cmex10) but
# the font cache of this environment lists only some of them, so `register_cm_fonts()` adds every one explicitly (the same
# cache gap left STIX without its italic). cmr10 has no U+2212 minus glyph: `axes.unicode_minus` is off and tick labels go
# through mathtext (`axes.formatter.use_mathtext`), where the minus is CM's own. Write minus signs in labels as math ($-1$).
FONT_SERIF = ["cmr10"]


def register_cm_fonts():
    """Add matplotlib's bundled Computer Modern (and STIX) faces to the font manager; idempotent, no-op if already known."""
    import glob
    import os
    import matplotlib
    from matplotlib import font_manager as fm
    known = {os.path.basename(f.fname) for f in fm.fontManager.ttflist}
    for f in sorted(glob.glob(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "*.ttf"))):
        if os.path.basename(f).startswith(("cm", "STIX")) and os.path.basename(f) not in known:
            fm.fontManager.addfont(f)
    # mathtext's Computer Modern table has no entry for \partial, so it fell back to STIX; the glyph IS in the bundled cmmi10
    # (0x40, "partialdiff"): map it there, so a derivative renders in Computer Modern like everything else.
    try:
        from matplotlib import _mathtext_data as _md
        _md.latex_to_bakoma.setdefault(r"\partial", ("cmmi10", 0x40))
    except Exception:                                    # a private table: if matplotlib moves it, \partial just falls back again
        pass


def prd_rc(scale=1.0):
    """Registers the CM faces (register_cm_fonts) as a side effect. The PRD rcParams, font sizes multiplied by `scale` (1.0 = the 12 / 15 / 12 pt body / label / tick of the house scripts)."""
    register_cm_fonts()
    s = float(scale)
    return {
        "font.family": "serif", "font.serif": FONT_SERIF, "mathtext.fontset": "cm",
        "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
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
