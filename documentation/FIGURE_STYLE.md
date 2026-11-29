# Figure style: the PRD house convention and the corner plot (2026-10-31)

**Code:** `hyppm/plotting/style.py` (rcParams + palette), `hyppm/plotting/corner.py` (triangle plots);
smoke test `tests/test_plotting_corner.py`. Nothing in `hyppm/plotting` imports JAX.

## The house style, and where it comes from

Every paper figure in this repository, ATLAS and KALEIDO uses the same Physical Review D block, copied by hand into
each script (`~/ATLAS/cg_wiener/scripts/*_prd_*_figure.py`, `~/KALEIDO/end_to_end_lightcone.py` "PRD STYLE SETTINGS",
`investigations/hs_plot_spectra.py`, `heft_map_convergence_render.py`). `style.prd_rc()` is that block, once:
**Computer Modern for text AND mathematics** (`font.serif = cmr10`, `mathtext.fontset = cm`; user decision 2026-11-19,
for every figure from then on -- it replaced the old `Times New Roman` request, which silently fell back to `DejaVu Serif` on
Perlmutter because Times is not installed). `prd_rc()` calls `register_cm_fonts()`, which adds matplotlib's bundled CM (and
STIX) faces to the font manager: this environment's font cache lists only some of them, and a face missing from the cache
falls back silently. cmr10 has no U+2212 minus, so `axes.unicode_minus = False` and tick labels go through mathtext
(`axes.formatter.use_mathtext = True`); write minus signs in labels as math (`$-1$`). cmr10 has no italic or bold text
face: use math (`$\mathit{...}$`, `$\mathbf{...}$`) where one is needed. Two CM gaps in matplotlib's mathtext, handled: `\partial` had no CM entry and fell back to
STIX -- `register_cm_fonts()` maps it to the bundled cmmi10 glyph (0x40, `partialdiff`), so `$\partial$` is CM; `\circledast`
exists in no bundled CM face -- draw it (circle + three spokes, as the diagrams do) rather than typeset it. Check a PDF with
`strings f.pdf | grep BaseFont`: only `Cmr10` / `Cmmi10` / `Cmsy10` / `Cmex10` (and STIX for a symbol CM lacks, e.g.
`\circledast`) may appear, never DejaVu. Then: inward major + minor ticks on all four sides, black `1.2` pt axes,
frameless legends, white surfaces, body / label / tick / legend `12 / 15 / 12 / 11` pt (`scale=` multiplies them),
`pdf.fonttype 42` so the PDF embeds editable text. `use_prd_style()` applies it globally; `corner()` applies it
inside an `rc_context` so it never leaks.

Palette (`style.SERIES`, FIXED order, never cycled -- one hue per entity so a panel that drops a series never
repaints the survivors): blue `#2a78d6`, orange `#eb6834`, green `#1a9e77`, yellow `#e8a317`, pink `#d95f9e`,
purple `#6b4fbb` -- the ATLAS PRD assignment. The blue/orange pair passes the dataviz palette validator (adjacent
CVD Delta E 24.7, normal-vision 33.6, contrast >= 3:1 on white). Text wears the ink tokens (`INK`, `MUTED`), never a
series colour. Density-slice colormaps are a separate convention (`hyppm/balance_cmaps.py`).

## The corner plot (user specification, 2026-10-31)

`corner(samples, names, ranges=, truth=, colors=, levels=(0.68, 0.95), cell=2.0, gap=0.0, smooth=1.0, bins=96,
ticks=, lw=2.2, legend=True, title=, rotate_last=True, scale=1.0)` -> `(fig, axes)`; `samples` is an ordered dict
`{label: (N, D)}`.

* **Square cells by construction.** The figure is sized in inches from `cell`, `gap` and the margins and the
  gridspec is placed in those fractions; `tight_layout` is never called (it re-flows the squares). The driver
  and the test assert every cell's rendered width equals its height to `< 0.5` px. `gap` is one knob for the
  (equal) horizontal and vertical spacing; the design is `0`.
* **Ranges (user notes, 2026-10-31 second round): every marginal reaches zero by the border, and every border
  sits on a tick.** A given (or default) range is first extended outward until each series' smoothed 1-D density
  has fallen below 0.5 % of its peak plus one bandwidth (`extend_ranges=True`; `support()`), then snapped outward
  to the major tick step (`snap="major"`; `"minor"` = the half step, `None` = exact). A hard prior edge (h in the
  cosmo3 corner, prior 0.55-0.85) therefore shows as a short smooth descent to zero just past the edge, and the
  2-D contours close with rounded ends hugging it instead of running off the panel. The border tick is never
  labelled; the cosmo3 ranges become 0.05-0.25, 2.0-4.0, 0.5-0.9. Snapping widens by at most 40 % of the range
  (else a finer step is tried); an explicit `ticks=` entry disables snapping for that parameter.
* **Lower triangle:** the smoothed sample density's credible regions (thresholds enclosing 68 / 95 % of the mass,
  the standard definition) filled in two tints of the series hue (alpha `0.18` outer, `0.42` inner, so overlapping
  series blend) with bold outlines (`lw` for the inner region, `0.55 lw` outer). All fills are drawn before any
  outline so lines stay crisp across series. The 2-D axes carry `zorder 1` and the diagonal `0`, so a frame is
  always drawn ABOVE the marginal whose baseline sits on it. Truth: dotted ink lines (`lw 1.1`) and a black plus
  (`ms 8, mew 1.3`, no white ring) where two cross.
* **Diagonal:** each marginal is a filled curve (`0.28` tint under a `lw` outline) with NO frame -- no spines,
  ticks, labels or patch -- so it grows out of the panel it is projected from: upward out of its column, its
  baseline sitting on that column's top spine. The LAST parameter has no column below it, so its marginal is
  rotated by 90 degrees: parameter on the vertical axis aligned with the bottom row, baseline on the row's right
  spine, curve growing rightward (`rotate_last=False` keeps it upright and names it below). The tallest marginal
  reaches `peak = 0.86` of its cell. The truth indicator rises from the baseline to `tip = 0.95` of the cell and
  ends in a perpendicular cap of the plus's own length and thickness (`"_"` / `"|"` markers with `PLUS`).
* **Ticks and labels:** tick marks on the full step grid (plus `AutoMinorLocator(2)` minors); labels only on the
  bottom row and left column (`fig.align_ylabels`). Where two labelled axes meet across a zero-width boundary a
  centred label would straddle it, so labels within `tick_clearance = (0.22, 0.12)` inches of such a boundary
  (x / y; the outer figure edges are free) are blanked, the marks kept. The step is the coarsest of 3, 4, 5, 6, 8
  bins that leaves between three and `cell / 0.5 in` labels; a denser grid keeps its marks and labels every k-th
  tick, zero-aligned (ticks every 2.5 labelled at -5, 0, 5).
* **Smoothing:** histogram on `bins` cells smoothed by a Gaussian of Scott's bandwidth (2-D, `n^-1/6 sigma`) or
  Silverman's (1-D), times `smooth`; reflecting boundaries. Chains are autocorrelated, so `n` overstates the
  effective sample size: raise `smooth` for a rough pooled mixture rather than the bin count.
* **Legend** in the empty triangle, anchored to the grid's top-right corner, `title=` as its heading: each series'
  swatch is a pair of nested ellipses in the panels' own tints and outline widths (a miniature of a panel), the
  truth entry its dotted line and plus.

**Recreation of `figures/cosmo3_pk_corner_free_k0.3.png` with the pooled posteriors only:**
`investigations/plot_cosmo3_corner_prd.py [free|held] [0.3|0.2]` -> `figures/cosmo3_pk_corner_{fr}_k{kc}_prd.{png,pdf}`
(SAMPLING_RESULTS 9.47; same chains, burn-in and ln A_s emulator via `plot_cosmo3_corner.samples`, whose rendering
loop is now behind `main()`).

* **Legend and title block (user, 2026-11-03):** one block in the empty upper triangle whose LEFT edge sits on the right
  edge of the first column (`x = ml + cell`) and whose top sits on the grid's top (`y1`), `loc="upper left"`, no border
  padding. It is never wider than the remaining `D - 1` columns: after placement the block is measured with the figure's
  renderer and, if it exceeds `(1 - LEGEND_PAD)` of that width (`LEGEND_PAD = 0.03`), the legend and title fonts are
  scaled down together (never below half size) and the block re-laid, up to four passes. Long titles therefore shrink
  rather than run over the right edge; keep titles to two lines. The title-only case (`legend=False`) follows the same rule.
