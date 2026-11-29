"""Phase-sheet (Lagrangian-sheet) density of a 2-D particle sheet, for rendering (visualizations/Visualizations.ipynb).

A 2-D Lagrangian sheet of particles x(q) on a regular lattice (spacing dx) is a continuous map q -> x. Its density is estimated by
filling every Lagrangian cell [q_a, q_a + dx] x [q_b, q_b + dx] with n_r x n_r sub-particles placed by interpolating the lattice
positions, each of mass (dx / n_r)^2 (the sheet's mean density is 1), and depositing them with CIC on the output grid.
order="cubic" (default): Catmull-Rom on the 4 x 4 neighbouring particles -- a C^1 map, so the density is continuous across Lagrangian
cells (bilinear, order="linear", gives a density constant per cell whose cell edges show as blocks in expanded voids). Choose n_r so
that the sub-spacing dx / n_r stays below the pixel even where voids have stretched the sheet (~2-3x).
Unlike a particle deposit this resolves the sheet between particles (voids have no shot noise; caustics stay sharp). The resampling
in q is local -- no FFT, and no periodicity is assumed: the sheet is used exactly as given (an open, non-periodic sheet such as a
light cone is fine). Rendering only: the model's own density estimator is CIC (CLAUDE.md; the phase-sheet deposit was measured to add
no information for inference, auto-memory hyppm_phase_sheet_painting).

    rho = sheet_density(X, valid, extent=(x0, x1, y0, y1), npix=(nx, ny), n_r=4, dx=1.953)
        X: (N_i, N_j, 2) Eulerian positions of the sheet in lattice order; valid: (N_i, N_j) bool (cells with an invalid corner are
        skipped); returns rho / rho_bar on an (nx, ny) grid, axis 0 = x.
"""
import numpy as np


def sheet_density(X, valid, extent, npix, n_r=4, dx=1.0, rows=32, order="cubic"):
    x0, x1, y0, y1 = extent
    nx, ny = npix
    hx, hy = (x1 - x0) / nx, (y1 - y0) / ny
    out = np.zeros(nx * ny, np.float64)
    u = (np.arange(n_r) + 0.5) / n_r
    if order == "cubic":                                                   # Catmull-Rom weights at offsets -1, 0, 1, 2
        wu = np.stack([(-u ** 3 + 2 * u ** 2 - u) / 2, (3 * u ** 3 - 5 * u ** 2 + 2) / 2, (-3 * u ** 3 + 4 * u ** 2 + u) / 2,
                       (u ** 3 - u ** 2) / 2])
        offs = (-1, 0, 1, 2)
    else:
        wu = np.stack([1 - u, u])
        offs = (0, 1)
    W2 = np.einsum("an,bm->abnm", wu, wu).reshape(len(offs), len(offs), n_r * n_r)   # (a, b, sub-point)
    mass = dx * dx / (n_r * n_r) / (hx * hy)                               # each sub-point's contribution to rho / rho_bar
    Ni, Nj = X.shape[:2]
    lo_o, hi_o = offs[0], offs[-1]
    ci = np.arange(-lo_o, Ni - hi_o)                                       # cells whose whole stencil lies on the sheet
    cj = np.arange(-lo_o, Nj - hi_o)
    for a0 in range(0, len(ci), rows):
        I = ci[a0:a0 + rows]
        ok = np.ones((len(I), len(cj)), bool)
        lo = np.full((len(I), len(cj), 2), np.inf)
        hi = -lo
        for da in offs:
            for db in offs:
                ok &= valid[I + da][:, cj + db]
                P = X[I + da][:, cj + db]
                lo, hi = np.minimum(lo, P), np.maximum(hi, P)
        ok &= (hi[..., 0] >= x0 - hx) & (lo[..., 0] <= x1 + hx) & (hi[..., 1] >= y0 - hy) & (lo[..., 1] <= y1 + hy)
        if not ok.any():
            continue
        ii, jj = np.nonzero(ok)
        ii, jj = I[ii], cj[jj]
        px = np.zeros((len(ii), n_r * n_r))
        py = np.zeros_like(px)
        for ka, da in enumerate(offs):
            for kb, db in enumerate(offs):
                P = X[ii + da, jj + db]
                px += P[:, 0:1] * W2[ka, kb]
                py += P[:, 1:2] * W2[ka, kb]
        fx = (px.reshape(-1) - x0) / hx - 0.5
        fy = (py.reshape(-1) - y0) / hy - 0.5
        ix, iy = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
        tx, ty = fx - ix, fy - iy
        for dx_, wx in ((0, 1 - tx), (1, tx)):
            for dy_, wy in ((0, 1 - ty), (1, ty)):
                jx, jy = ix + dx_, iy + dy_
                m = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
                out += np.bincount(jx[m] * ny + jy[m], weights=(wx * wy)[m], minlength=nx * ny)
    return (out * mass).reshape(nx, ny)


def lattice_window(extent, dx, n, pad):
    """Lagrangian index range [i0, i1) x [j0, j1) of an n x n sheet (spacing dx, q = i dx) covering `extent` with `pad` Mpc/h of
    margin on every side (particles that move into the window from outside it), clipped to the sheet (no wrap)."""
    x0, x1, y0, y1 = extent
    c = lambda v: int(np.clip(v, 0, n))
    return c(np.floor((x0 - pad) / dx)), c(np.ceil((x1 + pad) / dx) + 1), c(np.floor((y0 - pad) / dx)), c(np.ceil((y1 + pad) / dx) + 1)
