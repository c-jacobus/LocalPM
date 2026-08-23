"""Shared fix for a real bug found via direct code inspection of DISCO-DJ's own `scatter()`
(`np.mod(pos, boxsize)` inside `discodj/core/scatter_and_gather.py`'s coordinate conversion,
confirmed by grep of the actual source, not assumed): `scatter()` unconditionally treats its
target mesh as PERIODIC, wrapping any input position via modulo into `[0, boxsize)` before
deposit. That is the correct convention for a genuinely periodic simulation box, but the tiled
2x2x2 assembly is a NON-PERIODIC, OPEN [0,1000)^3 window carved out of a much larger (2000 Mpc/h)
periodic super-box -- every one of the 8 sub-chunks touches the tiled volume's own outer boundary
(there is no "interior" chunk in a 2x2x2 layout), so real particle outflow (the same missing-
particle mechanism this project has documented many times) sends some particles' own FINAL global
position slightly outside [0, boxsize_total) at those true edges. Passing those raw, unfiltered
positions straight to `scatter()` silently wraps them to the OPPOSITE face of the tiled volume via
modulo -- a spurious density feature at the outer border, not present at the internal (Lagrangian-
ownership-protected) chunk-to-chunk seams. This affected every prior tiled comparison that called
`scatter()` directly on unfiltered `pos_raw_final` values (`abacus_tiled_density_slices.py`,
`abacus_tiled_assemble_compare.py`, `abacus_tiled_windowed_compare.py`).

Fix: match the ALREADY-established convention `abacus_windowed_crop_reduction.py` uses for the
Abacus REFERENCE side of this same comparison -- particles outside the crop window are DROPPED,
never wrapped (`in_crop = onp.all((pos>=0)&(pos<BOXSIZE_CROP), axis=-1)`). Applying the identical
convention to the tiled side makes both sides of the ratio share the same window treatment (the
whole point of the windowed-crop methodology), and removes the spurious edge feature.
"""
import numpy as onp


def filter_to_window(pos, boxsize):
    """Drop (not wrap) any particle whose position falls outside [0, boxsize)^3 on any axis.
    Returns the filtered position array and how many were dropped (for a visible sanity print --
    a real, physical missing-mass fraction at the tiled volume's own open outer boundary, expected
    to be small, same order as this project's other already-documented buffer/outflow deficits)."""
    pos = onp.asarray(pos)
    in_window = onp.all((pos >= 0) & (pos < boxsize), axis=-1)
    n_total = pos.shape[0]
    n_kept = int(in_window.sum())
    n_dropped = n_total - n_kept
    return pos[in_window], n_dropped, n_total
