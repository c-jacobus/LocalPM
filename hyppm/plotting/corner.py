"""Corner (triangle) plots in the house PRD style.

Layout: a D x D grid of EXACTLY square cells with zero spacing. The figure is sized in inches from `cell`, `gap` and
the margins, so the squares hold by construction (never `tight_layout`, which would re-flow them). Lower triangle:
filled credible regions (the smoothed sample density enclosing 68 / 95 % of the mass) with bold outlines, one hue
per series in the fixed house order; their frames are drawn ABOVE the diagonal so a border is never covered by a
marginal. Diagonal: each 1-D marginal as a filled curve with no frame, growing out of the panels it is projected
from -- upward out of its column, and the LAST parameter's marginal rotated by 90 degrees so its parameter axis
reads off the bottom row's vertical axis and the curve grows rightward out of that row.

Ranges: every marginal reaches zero by the border. A given (or default) range is extended outward until each
series' smoothed density has fallen below 0.5 % of its peak (`extend_ranges`), then snapped outward to the major
tick step so each border sits on a tick (`snap="major"`; that border tick is never labelled). Tick marks stay on
the full step grid; labels sit only on the bottom row and left column and are blanked where they would straddle a
boundary shared with another labelled axis. Densities are histograms smoothed by Scott's (2-D) / Silverman's (1-D)
bandwidth times `smooth`. Truth: dotted ink lines, a black plus where two cross, and on a diagonal the dotted
indicator ends in a cap of the plus's own length and thickness.
Legend and title: one block in the empty upper triangle, its left edge on the right edge of the first column, its top on
the grid's top, never wider than the remaining columns (the fonts shrink together until the rendered block fits).

    from hyppm.plotting.corner import corner
    fig, axes = corner({"Abacus": S_A, "self-mocks": S_M}, names=[r"$\\omega_m$", r"$\\ln(10^{10}A_s)$", r"$h$"],
                       ranges=[(0.09, 0.24), (2.2, 3.9), (0.55, 0.85)], truth=[0.143, 2.984, 0.674],
                       title="HEFT $P(k)$, $k \\leq 0.3$")
    fig.savefig("figures/x.png"); fig.savefig("figures/x.pdf")

`samples` is an ordered dict {label: (N, D) array} (a bare array is one unlabelled series). Returns (fig, axes)
with `axes` a (D, D) object array, None above the diagonal.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
from scipy.ndimage import gaussian_filter

from .style import INK, SERIES, prd_rc

TRUTH_LS = (0, (1.0, 1.8))   # dotted, the house truth mark
TRUTH_LW = 1.1
PLUS = dict(ms=8.0, mew=1.3)   # the truth plus; the diagonal caps share its length (ms) and thickness (mew)
ZERO_FRAC = 0.005              # a marginal has "reached zero" below this fraction of its peak
LEGEND_PAD = 0.03              # the legend / title block keeps this fraction of the remaining columns' width free at its right


def _bw1(x, smooth):
    """Silverman's 1-D bandwidth x `smooth`."""
    return 1.06 * np.std(x) * len(x) ** (-0.2) * smooth


def density_1d(x, rng, bins=96, smooth=1.0):
    """Smoothed 1-D density on `bins` cells over `rng`: histogram + Gaussian of Silverman's bandwidth x `smooth`."""
    h, e = np.histogram(x, bins=bins, range=rng, density=True)
    h = gaussian_filter(h, _bw1(x, smooth) / ((rng[1] - rng[0]) / bins), mode="reflect")
    return 0.5 * (e[1:] + e[:-1]), h


def density_2d(x, y, rx, ry, bins=96, smooth=1.0):
    """Smoothed 2-D density (rows = y) on a `bins`^2 grid: histogram + Gaussian of Scott's bandwidth x `smooth`."""
    H, xe, ye = np.histogram2d(x, y, bins=bins, range=[rx, ry])
    f = len(x) ** (-1.0 / 6.0) * smooth
    sig = (f * np.std(x) / ((rx[1] - rx[0]) / bins), f * np.std(y) / ((ry[1] - ry[0]) / bins))
    H = gaussian_filter(H, sig, mode="reflect")
    return 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), H.T


def credible_levels(H, fracs):
    """Density thresholds enclosing each mass fraction of `H` (ascending in threshold for descending `fracs`)."""
    v = np.sort(H.ravel())[::-1]
    c = np.cumsum(v)
    c /= c[-1]
    return [v[min(np.searchsorted(c, f), len(v) - 1)] for f in fracs]


def support(x, smooth=1.0, frac=ZERO_FRAC):
    """The interval outside which the smoothed 1-D density of `x` is below `frac` of its peak, padded by one
    bandwidth: the range a marginal needs to reach zero by both ends (a hard prior edge gives a short smooth
    descent of a few bandwidths past it)."""
    bw = _bw1(x, smooth)
    lo, hi = x.min() - 4 * bw, x.max() + 4 * bw
    xc, h = density_1d(x, (lo, hi), bins=512, smooth=smooth)
    on = np.flatnonzero(h >= frac * h.max())
    return float(xc[on[0]] - bw), float(xc[on[-1]] + bw)


def _fmt(ticks, step):
    """Tick labels with the decimals the step needs ('0.10, 0.15, 0.20'; '2.5, 3.0'); no negative zero."""
    d = 0
    while d < 8 and abs(round(step * 10 ** d) - step * 10 ** d) > 1e-6:
        d += 1
    return [f"{(0.0 if abs(t) < 1e-12 else t):.{d}f}" for t in ticks]


def _ticks(rng, clear_lo, clear_hi, cell, snap="major", want=3, max_widen=0.4):
    """Range and ticks for one parameter: the coarsest round step (3, 4, 5, 6, 8 bins) whose interior ticks carry
    between `want` and cell/0.5in labels once those within `clear_lo` / `clear_hi` (fractions of the cell) of a
    shared boundary are blanked; a denser grid keeps its marks and labels every k-th tick, zero-aligned. With `snap` the range is widened outward to the step grid ("major") or its
    half ("minor"), by at most `max_widen` of itself. Returns (lo, hi, ticks, labels)."""
    lo, hi = rng
    span = hi - lo
    nmax = max(want, int(cell / 0.5))
    cands = []
    for nb in (3, 4, 5, 6, 8):
        t = MaxNLocator(nbins=nb, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
        step = t[1] - t[0]
        g = step if snap == "major" else 0.5 * step if snap == "minor" else None
        slo, shi = (np.floor(lo / g + 1e-9) * g, np.ceil(hi / g - 1e-9) * g) if g else (lo, hi)
        ticks = step * np.arange(np.ceil(slo / step - 1e-9), np.floor(shi / step + 1e-9) + 1)
        ticks = ticks[(ticks > slo + 1e-9 * step) & (ticks < shi - 1e-9 * step)]
        sspan = shi - slo
        keep = (ticks >= slo + clear_lo * sspan) & (ticks <= shi - clear_hi * sspan)
        if keep.sum() > nmax:                      # too dense: keep the marks, label every k-th (zero-aligned)
            k = int(np.ceil(keep.sum() / nmax))
            thin = keep & (np.abs(ticks / (k * step) - np.round(ticks / (k * step))) < 1e-6)
            if thin.sum() < min(want, keep.sum()):
                thin = np.zeros_like(keep)
                thin[np.flatnonzero(keep)[::k]] = True
            keep = thin
        labels = [s if k else "" for s, k in zip(_fmt(ticks, step), keep)]
        widen_ok = (sspan - span) <= max_widen * span
        cands.append((float(slo), float(shi), ticks, labels, int(keep.sum()), widen_ok))
        if want <= keep.sum() <= nmax and widen_ok:
            return cands[-1][:4]
    ok = [c for c in cands if c[5]] or cands
    return min(ok, key=lambda c: abs(c[4] - want))[:4]


def _on_white(color, alpha):
    """The opaque colour a translucent fill shows over the white surface (so legend swatches match the panels)."""
    r, g, b, _ = to_rgba(color)
    return (1 - alpha + alpha * r, 1 - alpha + alpha * g, 1 - alpha + alpha * b, 1.0)


class _RegionHandler(HandlerBase):
    """Legend swatch for a series: nested ellipses, outer to inner, in the same tints and outline widths as its panels."""

    def __init__(self, fill_a, line_w):
        super().__init__()
        self.fill_a, self.line_w = list(fill_a), list(line_w)

    def create_artists(self, legend, handle, xdescent, ydescent, width, height, fontsize, trans):
        c = handle.get_edgecolor()
        cx, cy = -xdescent + 0.5 * width, -ydescent + 0.5 * height
        arts = []
        for k, f in enumerate(np.linspace(1.0, 0.5, len(self.fill_a))):
            arts.append(Ellipse((cx, cy), f * width, f * 1.25 * height, facecolor=_on_white(c, self.fill_a[k]),
                                edgecolor=c, lw=self.line_w[k], transform=trans))
        return arts


def corner(samples, names, *, ranges=None, truth=None, colors=None, levels=(0.68, 0.95), cell=2.0, gap=0.0,
           smooth=1.0, bins=96, ticks=None, lw=2.2, legend=True, title=None, rotate_last=True, scale=1.0,
           extend_ranges=True, snap="major", margins=(0.95, 0.85, 0.2, 0.2), tick_clearance=(0.22, 0.12),
           peak=0.86, tip=0.95):
    """Corner plot of one or more sample sets. See the module docstring for the design.

    cell: side of every panel in inches; gap: the (equal) horizontal and vertical spacing between cells in inches.
    ranges: per-parameter (lo, hi); None = each parameter's own support. extend_ranges: widen a range outward until
    every series' marginal reaches zero at both ends. snap: "major" / "minor" / None -- widen outward so each border
    sits on the tick grid. ticks: explicit tick arrays per parameter (None entries automatic; an explicit set
    disables snapping for that parameter). margins: (left, bottom, right, top) inches, the labelled sides scaled
    with `scale`. tick_clearance: inches an x / y label keeps from a boundary shared with another labelled axis.
    peak: fraction of a diagonal cell the tallest marginal reaches; tip: fraction where a diagonal's truth
    indicator ends in its cap."""
    if not isinstance(samples, dict):
        samples = {"": np.asarray(samples)}
    samples = {k: np.asarray(v, dtype=float) for k, v in samples.items()}
    labels = list(samples)
    D = len(names)
    for k, v in samples.items():
        if v.ndim != 2 or v.shape[1] != D:
            raise ValueError(f"samples[{k!r}] has shape {v.shape}; expected (N, {D})")
    if colors is None:
        colors = dict(zip(labels, SERIES))
    elif not isinstance(colors, dict):
        colors = dict(zip(labels, colors))
    fracs = sorted(levels, reverse=True)                       # e.g. (0.95, 0.68) -> thresholds ascending
    nl = len(fracs)
    fill_a = np.linspace(0.18, 0.42, nl) if nl > 1 else [0.3]   # outer region lightest
    line_w = np.linspace(0.55 * lw, lw, nl) if nl > 1 else [lw]
    rotate = rotate_last and D > 1

    # --- ranges: reach zero, then land on the tick grid ----------------------------------------------------------
    has = {k: [bool(np.isfinite(v[:, p]).any()) for p in range(D)] for k, v in samples.items()}   # a series may leave a parameter out (all-NaN column): skipped in its panels
    sup = [(min(support(S[:, p], smooth)[0] for k, S in samples.items() if has[k][p]),
            max(support(S[:, p], smooth)[1] for k, S in samples.items() if has[k][p])) for p in range(D)]
    if ranges is None:
        ranges = sup
    elif extend_ranges:
        ranges = [(min(float(r[0]), s[0]), max(float(r[1]), s[1])) for r, s in zip(ranges, sup)]
    ranges = [tuple(map(float, r)) for r in ranges]

    # --- geometry: square cells by construction ------------------------------------------------------------
    s = float(scale)
    ml, mb, mr, mt = margins[0] * s, margins[1] * s, margins[2], margins[3]
    W, H = ml + D * cell + (D - 1) * gap + mr, mb + D * cell + (D - 1) * gap + mt
    x0, x1, y0, y1 = ml / W, 1 - mr / W, mb / H, 1 - mt / H

    # --- ticks per parameter; labels blanked where they would straddle a boundary shared with another labelled axis
    cx, cy = tick_clearance[0] * s / cell, tick_clearance[1] * s / cell   # fractions of a cell
    tk, tl = [], []
    for p in range(D):
        lo_c = hi_c = 0.0
        if p <= D - 2:                                   # an x-axis on the bottom row
            if p > 0:
                lo_c = max(lo_c, cx)
            if p < D - 2:
                hi_c = max(hi_c, cx)
        if p >= 1:                                       # a y-axis in the left column
            if p < D - 1:
                lo_c = max(lo_c, cy)
            if p > 1:
                hi_c = max(hi_c, cy)
        if ticks is not None and ticks[p] is not None:
            t = np.asarray(ticks[p], dtype=float)
            step = np.min(np.diff(t)) if len(t) > 1 else 1.0
            lo, hi = ranges[p]
            t = t[(t >= lo) & (t <= hi)]                # a tick outside the range makes set_xticks widen that panel's view, misaligning it from its marginal
            keep = (t >= lo + lo_c * (hi - lo)) & (t <= hi - hi_c * (hi - lo))
            lab = [u if k else "" for u, k in zip(_fmt(t, step), keep)]
        else:
            lo, hi, t, lab = _ticks(ranges[p], lo_c, hi_c, cell, snap)
            ranges[p] = (lo, hi)
        tk.append(t)
        tl.append(lab)

    with plt.rc_context(prd_rc(scale)):
        fig = plt.figure(figsize=(W, H))
        gs = fig.add_gridspec(D, D, left=x0, right=x1, bottom=y0, top=y1, wspace=gap / cell, hspace=gap / cell)
        axes = np.full((D, D), None, dtype=object)

        # --- lower triangle: credible regions. Fills first, then every outline, so lines stay crisp ---------
        for i in range(1, D):
            for j in range(i):
                ax = fig.add_subplot(gs[i, j])
                axes[i, j] = ax
                ax.set_zorder(1)                           # frames above the diagonal's fills and curves
                outlines = []
                for lab in labels:
                    S = samples[lab]
                    if not (has[lab][i] and has[lab][j]):
                        continue
                    xc, yc, Hd = density_2d(S[:, j], S[:, i], ranges[j], ranges[i], bins, smooth)
                    lv = credible_levels(Hd, fracs)
                    c = colors[lab]
                    ax.contourf(xc, yc, Hd, levels=[*lv, Hd.max() * 1.001], colors=[to_rgba(c, a) for a in fill_a])
                    outlines.append((xc, yc, Hd, lv, c))
                for xc, yc, Hd, lv, c in outlines:
                    ax.contour(xc, yc, Hd, levels=lv, colors=[c], linewidths=list(line_w), zorder=4)
                if truth is not None:
                    if truth[j] is not None:
                        ax.axvline(truth[j], color=INK, ls=TRUTH_LS, lw=TRUTH_LW, zorder=5)
                    if truth[i] is not None:
                        ax.axhline(truth[i], color=INK, ls=TRUTH_LS, lw=TRUTH_LW, zorder=5)
                    if truth[i] is not None and truth[j] is not None:
                        ax.plot(truth[j], truth[i], "+", color=INK, zorder=6, **PLUS)
                ax.set_xlim(ranges[j]); ax.set_ylim(ranges[i])
                ax.set_xticks(tk[j], labels=tl[j]); ax.set_yticks(tk[i], labels=tl[i])
                ax.xaxis.set_minor_locator(AutoMinorLocator(2)); ax.yaxis.set_minor_locator(AutoMinorLocator(2))
                ax.tick_params(labelbottom=(i == D - 1), labelleft=(j == 0))
                if i == D - 1:
                    ax.set_xlabel(names[j])
                if j == 0:
                    ax.set_ylabel(names[i])

        # --- diagonal: frameless filled marginals, projected out of their column (last one: out of its row) --
        for i in range(D):
            ax = fig.add_subplot(gs[i, i])
            axes[i, i] = ax
            ax.set_zorder(0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.tick_params(left=False, right=False, top=False, bottom=False, labelleft=False, labelbottom=False)
            ax.patch.set_visible(False)
            rot = rotate and i == D - 1
            top = 0.0
            curves = []
            for lab in labels:
                if not has[lab][i]:
                    continue
                xc, h = density_1d(samples[lab][:, i], ranges[i], bins, smooth)
                curves.append((xc, h, colors[lab]))
                top = max(top, h.max())
            for xc, h, c in curves:
                if rot:
                    ax.fill_betweenx(xc, 0, h, color=to_rgba(c, 0.28), lw=0)
                    ax.plot(h, xc, color=c, lw=lw, solid_capstyle="round", zorder=4)
                else:
                    ax.fill_between(xc, 0, h, color=to_rgba(c, 0.28), lw=0)
                    ax.plot(xc, h, color=c, lw=lw, solid_capstyle="round", zorder=4)
            ymax = top / peak
            if truth is not None and truth[i] is not None:
                t, end = truth[i], tip * ymax          # the indicator rises from the baseline to its capped tip
                if rot:
                    ax.plot([0, end], [t, t], color=INK, ls=TRUTH_LS, lw=TRUTH_LW, zorder=5)
                    ax.plot(end, t, "|", color=INK, zorder=6, **PLUS)
                else:
                    ax.plot([t, t], [0, end], color=INK, ls=TRUTH_LS, lw=TRUTH_LW, zorder=5)
                    ax.plot(t, end, "_", color=INK, zorder=6, **PLUS)
            if rot:
                ax.set_ylim(ranges[i]); ax.set_xlim(0, ymax)
            else:
                ax.set_xlim(ranges[i]); ax.set_ylim(0, ymax)
                if i == D - 1:                             # un-rotated last marginal: name it below
                    ax.set_xlabel(names[i])
        fig.align_ylabels([axes[i, 0] for i in range(1, D)])

        # --- legend / title in the empty triangle --------------------------------------------------------------
        # (user, 2026-11-03) The block's LEFT edge sits on the right edge of the first column and its top on the top of the
        # grid; it is never wider than the remaining D - 1 columns: the legend and title fonts are shrunk together until
        # the rendered block fits (measured with the figure's renderer, up to four passes).
        xL = (ml + cell) / W                                   # the right edge of column 0, figure fraction
        avail = (x1 - xL) * W * (1.0 - LEGEND_PAD)             # inches the block may occupy
        if legend and (len(labels) > 1 or labels[0] or truth is not None):
            hs = [Patch(facecolor="none", edgecolor=colors[l], label=l) for l in labels if l]
            hm = {h: _RegionHandler(fill_a, line_w) for h in hs}
            if truth is not None:
                hs.append(Line2D([], [], color=INK, ls=TRUTH_LS, lw=TRUTH_LW, marker="+", label="truth", **PLUS))
            fs = float(plt.rcParams["legend.fontsize"]); tfs = float(plt.rcParams["legend.title_fontsize"] or fs)
            leg = None
            for _ in range(4):
                if leg is not None:
                    leg.remove()
                leg = fig.legend(handles=hs, handler_map=hm, loc="upper left", bbox_to_anchor=(xL, y1),
                                 bbox_transform=fig.transFigure, title=title, alignment="left", borderaxespad=0.0, borderpad=0.0,
                                 handlelength=2.0, handleheight=1.1, labelspacing=0.55, fontsize=fs, title_fontsize=tfs)
                wd = leg.get_window_extent(_renderer(fig)).width / fig.dpi
                if wd <= avail:
                    break
                k = max(0.5, 0.98 * avail / wd); fs, tfs = fs * k, tfs * k
        elif title:
            tfs = float(plt.rcParams["legend.title_fontsize"] or plt.rcParams["legend.fontsize"]); txt = None
            for _ in range(4):
                if txt is not None:
                    txt.remove()
                txt = fig.text(xL, y1, title, ha="left", va="top", fontsize=tfs)
                wd = txt.get_window_extent(_renderer(fig)).width / fig.dpi
                if wd <= avail:
                    break
                tfs *= max(0.5, 0.98 * avail / wd)
    return fig, axes


def _renderer(fig):
    """the figure's renderer without a full draw where the backend offers one (Agg), else after one draw."""
    if hasattr(fig.canvas, "get_renderer"):
        return fig.canvas.get_renderer()
    fig.canvas.draw()
    return fig.canvas.renderer
