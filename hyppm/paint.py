"""DESIGN_ladder_and_painting.md sec 6.1-6.2: redshift-space deposit with a spatially varying
line-of-sight dispersion kernel, via Gauss-Hermite quadrature (the design's option (c), primary).

    int f(x + s n) N(s; 0, sig^2) ds  ~=  sum_i (w_i/sqrt(pi)) f(x + sqrt(2) sig t_i n)

`t_i, w_i` are physicists'-convention Gauss-Hermite nodes/weights. This reuses the existing,
already-differentiable CIC/TSC `scatter` -- nothing new to differentiate -- and because `sig` and
`n` are both PER PARTICLE, wide-angle geometry is free: `los_hat` may be a constant `(3,)` axis
(plane-parallel, the right choice for a periodic box, which has no observer) or an `(n,3)` field
of local radial directions.

GH nodes are symmetric about zero and the weights are even, so the deposit conserves the centroid
exactly -- which is what keeps the kernel from biasing the dipole/quadrupole. Gate G1 measures
that directly rather than taking it on trust.

Known risk the design flags: CIC/TSC is piecewise polynomial, not smooth, so GH convergence is
NOT spectral. `n_q` must be chosen by measurement (Gate G1.2), not by the default.
"""
from hyppm._optional import optional as _optional  # DISCO-DJ is optional: legacy paths only (hyppm/_optional.py)
import numpy as onp
import jax
import jax.numpy as jnp

scatter = _optional('discodj.core.scatter_and_gather', 'scatter')


def gauss_hermite(n_q):
    """Physicists' convention: `int exp(-x^2) f(x) dx ~= sum_i w_i f(t_i)`."""
    t, w = onp.polynomial.hermite.hermgauss(n_q)
    return jnp.asarray(t), jnp.asarray(w / onp.sqrt(onp.pi))


def deposit_los_dispersion(pos, weight, los_hat, sigma_x, res, boxsize, n_q=7, worder=3,
                           mesh=None):
    """Deposit `weight` at `pos`, smeared by a Gaussian of width `sigma_x` along `los_hat`.

    pos      (n,3) Eulerian (already redshift-space-shifted) positions, Mpc/h
    weight   (n,1) per-particle deposit weight
    los_hat  (3,) or (n,3) unit line-of-sight
    sigma_x  (n,) or scalar, COMOVING dispersion length in Mpc/h (not km/s)
    """
    n = pos.shape[0]
    t, w = gauss_hermite(n_q)
    if mesh is None:
        mesh = jnp.zeros((res,) * 3, dtype=jnp.float64)
    los = jnp.broadcast_to(jnp.asarray(los_hat, dtype=jnp.float64).reshape(-1, 3), (n, 3)) \
        if jnp.ndim(los_hat) == 1 else jnp.asarray(los_hat, dtype=jnp.float64)
    sx = jnp.reshape(jnp.asarray(sigma_x, dtype=jnp.float64), (-1, 1))
    for i in range(n_q):
        shifted = pos + (onp.sqrt(2.0) * t[i]) * sx * los
        mesh = scatter(mesh, shifted, n, res, boxsize, dtype_num=64, worder=worder,
                       weight=weight * w[i])
    return mesh


def deposit_plain(pos, weight, res, boxsize, worder=3, mesh=None, chunk_size=None, dtype=None):
    """No dispersion -- the `sigma_v -> 0` limit, and the reference arm for Gate G1. `chunk_size` (default None = all
    particles at once, as before) bounds the scatter's (and its adjoint's) working memory: TSC touches 27 cells.
    dtype (2026-10-27): None = float64 (unchanged); jnp.float32 for a float32 forward (omega_hmc_open OM_F32)."""
    n = pos.shape[0]
    dt = jnp.float64 if dtype is None else dtype
    if mesh is None:
        mesh = jnp.zeros((res,) * 3, dtype=dt)
    return scatter(mesh, pos, n, res, boxsize, dtype_num=32 if dt == jnp.float32 else 64, worder=worder, weight=weight,
                   chunk_size=chunk_size)


def fourier_damp_reference(mesh, sigma_x, boxsize, axis=2):
    """sec 6.2 option (b): plane-parallel FFT-convolution reference. VALIDATION ONLY -- it needs
    a single global LOS axis and a single global `sigma_x`, which is exactly the limitation the
    per-particle deposit exists to remove."""
    res = mesh.shape[0]
    k1 = 2 * onp.pi * onp.fft.fftfreq(res, d=boxsize / res)
    kz = 2 * onp.pi * onp.fft.rfftfreq(res, d=boxsize / res)
    shp = [1, 1, 1]
    if axis == 2:
        kpar = kz.reshape(1, 1, -1)
    else:
        shp[axis] = res
        kpar = k1.reshape(shp)
    damp = jnp.asarray(onp.exp(-0.5 * (kpar * sigma_x) ** 2))
    return jnp.fft.irfftn(jnp.fft.rfftn(mesh) * damp, s=(res,) * 3)


def deposit_los_gauss_exact(pos, weight, los_hat, sigma_x, res, boxsize, n_cells=20, worder=3,
                            mesh=None):
    """DESIGN_ladder_and_painting.md sec 6.2 option (a): a direct LOS stencil deposit.

    WHY THIS REPLACES GAUSS-HERMITE AS THE PRODUCTION PATH. GH quadrature reproduces the
    Gaussian's MOMENTS to high order -- which is why Gate G1's `P(k,mu)` test passes it at the
    1e-6 level -- but the real-space kernel it actually applies is a sum of `n_q` DELTA FUNCTIONS.
    At this configuration (`sigma_x` median 2.606 Mpc/h, `dx` = 1.953) the three dominant `n_q=7`
    nodes carry 93.7% of the mass at offsets `0` and `+-1.54` cells, so every wall and filament
    is deposited as ONE UNMOVED IMAGE PLUS A SYMMETRIC PAIR -- visible triple imaging, reported
    directly off the rendered slices. Raising `n_q` does not cure it: GH node spacing near zero
    goes as `pi sigma / sqrt(n_q)`, so even `n_q = 31` still leaves 3.4-cell spacing for the
    large-`sigma` tail (`sigma_x` reaches 11.7 Mpc/h = 6.0 cells here).

    THE FIX is to put the nodes on the MESH instead of on the quadrature's own abscissae: offsets
    at exact integer multiples of `dx`, with each node's weight the exact Gaussian mass in that
    cell,

        w_j(sigma) = 1/2 [ erf((j dx + dx/2)/(sqrt2 sigma)) - erf((j dx - dx/2)/(sqrt2 sigma)) ]

    renormalized per particle so mass is conserved exactly under truncation. Consecutive nodes
    are then one cell apart, the TSC kernel (support ~1.5 cells) overlaps them, and the deposited
    profile is the cell-binned Gaussian convolved with TSC -- smooth by construction, with no
    images possible at any `sigma`. It also degrades correctly: as `sigma -> 0` the erf difference
    goes to 1 at `j=0` and 0 elsewhere, recovering the plain deposit exactly.

    `erf` is smooth, so this is differentiable in `sigma_x` -- which sec 6.3 requires, since
    `sigma_v` carries free nuisance parameters.

    Cost is `2 n_cells + 1` scatters instead of `n_q`. `n_cells=20` spans `+-39` Mpc/h, i.e.
    `3.3 sigma` at the largest `sigma` in this run and far beyond it for typical particles.
    """
    n = pos.shape[0]
    dx = boxsize / res
    offs = onp.arange(-n_cells, n_cells + 1, dtype=float) * dx
    if mesh is None:
        mesh = jnp.zeros((res,) * 3, dtype=jnp.float64)
    los = jnp.broadcast_to(jnp.asarray(los_hat, dtype=jnp.float64).reshape(-1, 3), (n, 3)) \
        if jnp.ndim(los_hat) == 1 else jnp.asarray(los_hat, dtype=jnp.float64)
    sx = jnp.reshape(jnp.asarray(sigma_x, dtype=jnp.float64), (-1, 1))
    # DECONVOLVE THE CELL BINNING. Binning the Gaussian into cells of width `dx` convolves it
    # with a top-hat, so the deposited kernel has width `sigma_eff^2 = sigma^2 + dx^2/12` rather
    # than `sigma^2` -- a real systematic, and measurable: it put this stencil 1.3e-2 off the
    # exact Fourier Gaussian damping in Gate G1's `P(k,mu)` test, against GH's 3e-5, and the
    # predicted size `1 - exp(-k^2 mu^2 dx^2/24)` at `k_max` is 1.3e-2 exactly. Using a narrowed
    # `sigma^2 - dx^2/12` inside the erf makes the BINNED result carry the requested width.
    # Floored at `(dx/2)^2/12` because below `sigma ~ dx/sqrt(12)` the kernel is narrower than
    # one cell and the binning cannot be undone -- there the deposit is sub-cell anyway and the
    # plain TSC kernel dominates the profile.
    sx_eff = jnp.sqrt(jnp.maximum(sx ** 2 - dx ** 2 / 12.0, (dx / 2.0) ** 2 / 12.0))
    den = onp.sqrt(2.0) * jnp.maximum(sx_eff, 1e-12)
    e_hi = jax.scipy.special.erf((jnp.asarray(offs) + dx / 2.0) / den)
    e_lo = jax.scipy.special.erf((jnp.asarray(offs) - dx / 2.0) / den)
    Wj = 0.5 * (e_hi - e_lo)
    Wj = Wj / jnp.sum(Wj, axis=1, keepdims=True)
    for j in range(offs.size):
        shifted = pos + offs[j] * los
        mesh = scatter(mesh, shifted, n, res, boxsize, dtype_num=64, worder=worder,
                       weight=weight * Wj[:, j:j + 1])
    return mesh


def _los_gauss_kernel(sigma, dx, n_sigma=4.0, deconv=True):
    """Cell-binned Gaussian taps along one mesh axis, with the binning deconvolved.

    Returns `(offsets_int, taps)`. `deconv` narrows by `dx^2/12` so that the BINNED kernel has
    the requested variance -- the same correction `deposit_los_gauss_exact` documents."""
    s2 = sigma ** 2 - (dx ** 2 / 12.0 if deconv else 0.0)
    s = onp.sqrt(max(s2, (dx / 2.0) ** 2 / 12.0))
    n = int(max(1, onp.ceil(n_sigma * sigma / dx)))
    j = onp.arange(-n, n + 1)
    from scipy.special import erf
    w = 0.5 * (erf((j * dx + dx / 2.0) / (onp.sqrt(2.0) * s))
               - erf((j * dx - dx / 2.0) / (onp.sqrt(2.0) * s)))
    return j, w / w.sum()


def _conv_axis(mesh, offsets, taps, axis=2):
    """Periodic 1-D convolution of a mesh along one axis, by roll-and-add.

    A LOCAL stencil, not a spectral operation -- the same `jnp.roll` shift-and-add form
    `hyppm.operators` already uses for the Laplacian, so it carries no FFT and no global
    coupling. Its VJP is another convolution of the same width, which is the whole point: it
    replaces `2n+1` SCATTER-VJPs with one cheap mesh pass."""
    out = 0.0
    for j, w in zip(offsets, taps):
        out = out + w * jnp.roll(mesh, int(j), axis=axis)
    return out


def deposit_los_binned(pos, weight, sigma_x, res, boxsize, sigma_bins, worder=3, axis=2,
                       n_sigma=4.0, mesh=None):
    """Fast LOS-dispersion deposit: bin in `sigma`, deposit once per bin, smooth on the MESH.

    `deposit_los_gauss_exact` is correct but pays `2 n_cells + 1` scatters -- and measured by
    ablation, the deposit is **81.5% of the cost of a gradient** of the full RSD forward model at
    RES=128 (16.16 s -> 2.98 s when it is replaced by a single plain scatter). Almost all of that
    is scatter VJPs.

    The structure that fixes it: for a GRID-ALIGNED line of sight the smearing is a 1-D
    convolution along one mesh axis, so it can be applied AFTER the deposit, on the mesh, where
    it costs one cheap stencil pass instead of `2 n_cells + 1` particle scatters. The only thing
    blocking that is that `sigma` varies per particle. So bin it: `B` bins, one scatter each,
    each mesh convolved with its own bin kernel, summed. Cost drops from `2 n_cells + 1` scatters
    to `B`.

    INTERPOLATION IS IN `sigma^2`, NOT `sigma`, and that choice is what makes few bins enough. A
    particle split with weights `(1-t, t)` between bins `b, b+1` receives a MIXTURE of two
    Gaussians, whose variance is `(1-t) sigma_b^2 + t sigma_{b+1}^2`. Interpolating in `sigma^2`
    therefore reproduces the requested variance EXACTLY, leaving only 4th-and-higher moments
    mis-set -- and FoG damping at the k of interest is a variance effect
    (`D ~ 1 - k^2 mu^2 sigma^2/2`). Interpolating in `sigma` instead would leave a first-order
    variance error. The weights are smooth in `sigma^2`, so this stays differentiable in the
    `sigma_v` nuisance parameters, which sec 6.3 requires.

    `sigma_bins`: ascending representative sigma values (Mpc/h). Particles outside the range are
    clamped to the end bins.
    """
    n = pos.shape[0]
    dx = boxsize / res
    B = len(sigma_bins)
    vb = jnp.asarray(onp.asarray(sigma_bins, dtype=float) ** 2)
    v = jnp.reshape(jnp.asarray(sigma_x, dtype=jnp.float64), (-1,)) ** 2
    idx = jnp.clip(jnp.searchsorted(vb, v), 1, B - 1)
    v_lo, v_hi = vb[idx - 1], vb[idx]
    t = jnp.clip((v - v_lo) / (v_hi - v_lo), 0.0, 1.0)
    oh = jnp.arange(B)
    lam = ((oh[None, :] == (idx - 1)[:, None]) * (1.0 - t)[:, None]
           + (oh[None, :] == idx[:, None]) * t[:, None])
    if mesh is None:
        mesh = jnp.zeros((res,) * 3, dtype=jnp.float64)
    total = mesh
    for b in range(B):
        m_b = scatter(jnp.zeros((res,) * 3, dtype=jnp.float64), pos, n, res, boxsize,
                      dtype_num=64, worder=worder, weight=weight * lam[:, b:b + 1])
        off, tap = _los_gauss_kernel(float(sigma_bins[b]), dx, n_sigma=n_sigma)
        total = total + _conv_axis(m_b, off, tap, axis=axis)
    return total


def build_los_svd_basis(sigma_samples, dx, n_cells=20, n_modes=3, n_grid=160, n_sigma=4.0):
    """Optimal low-rank factorization of the LOS dispersion kernel over a sigma population.

    THE STRUCTURE THIS EXPLOITS. Because the stencil offsets are exact integer multiples of `dx`,
    every one of the `2 n_cells + 1` deposits of a given particle carries the SAME transverse TSC
    weights and the SAME z sub-cell phase -- only the integer z index differs. So the whole
    operation is

        field(x) = sum_j  roll_j[ scatter(w_i * K_j(sigma_i)) ]

    i.e. it is entirely determined by the matrix `K[j, sigma]`, taps by particle-sigma. Any rank-M
    factorization of that matrix turns `2 n_cells + 1` scatters into `M` scatters plus `M` cheap
    mesh convolutions. `deposit_los_binned` is one such factorization -- piecewise-linear
    interpolation between B bin kernels -- and it is a poor one: measured, it needs 12 bins to
    reach 2.5e-3 because a two-bin mixture has the right variance but excess kurtosis. **The
    optimal rank-M factorization is the SVD of `K`**, and it is what this builds.

    MASS CONSERVATION IS BUILT IN, not corrected afterwards. `sum_j K_j(sigma) = 1` for every
    sigma, so the expansion is taken around the population-mean kernel `K0` and the SVD is of the
    RESIDUAL `K - K0`, whose columns sum to zero by construction -- hence so do the left singular
    vectors. Every mode therefore adds zero net mass and the deposit conserves mass exactly for
    any `n_modes`.

    Returns `(K0_offsets, K0_taps, mode_offsets, mode_taps, sigma_table, coeff_table)`:
    `coeff_table[m]` is tabulated against `sigma_table` and is interpolated per particle with
    `jnp.interp`, which is smooth -- so this stays differentiable in the `sigma_v` nuisances.
    """
    s = onp.asarray(sigma_samples, dtype=float).ravel()
    # FULL range, not a 0.05-99.95 percentile clip. `jnp.interp` clamps outside the table, so
    # any particle beyond the grid gets the end kernel -- and measured at RES=128 the clipped
    # version floored the rank-7/9 error at 1.3e-3 while the same construction reached 1.5e-4 on
    # a synthetic population that happened to fall inside the range. A few thousand extreme-sigma
    # particles carrying the wrong kernel is enough to set that floor.
    lo, hi = s.min(), s.max()
    sg = onp.geomspace(max(lo * 0.98, dx * 0.02), hi * 1.02, n_grid)
    # population weight for each grid sigma, so the SVD minimizes the error actually incurred
    hist, _ = onp.histogram(s, bins=onp.concatenate(
        [[0.0], onp.sqrt(sg[1:] * sg[:-1]), [onp.inf]]))
    pw = onp.sqrt(onp.maximum(hist.astype(float), 1e-8))
    # Taps built directly on the FIXED offset range, not via `_los_gauss_kernel` (whose own
    # `n_sigma` sets an adaptive, sigma-dependent support -- useful per-particle, wrong here,
    # where every column of K must share one offset grid).
    from scipy.special import erf as _erf
    j = onp.arange(-n_cells, n_cells + 1)
    K = onp.zeros((j.size, sg.size))
    for c, sv in enumerate(sg):
        s2 = sv ** 2 - dx ** 2 / 12.0
        ss = onp.sqrt(max(s2, (dx / 2.0) ** 2 / 12.0))
        col = 0.5 * (_erf((j * dx + dx / 2.0) / (onp.sqrt(2.0) * ss))
                     - _erf((j * dx - dx / 2.0) / (onp.sqrt(2.0) * ss)))
        K[:, c] = col / col.sum()
    K0 = (K * pw).sum(1) / pw.sum()
    D = (K - K0[:, None]) * pw[None, :]
    U, S, Vt = onp.linalg.svd(D, full_matrices=False)
    modes = U[:, :n_modes]
    # Coefficients by ORTHOGONAL PROJECTION onto the (orthonormal) left singular vectors, NOT by
    # dividing the population weighting back out of `S V^T`. The weighting belongs in the choice
    # of BASIS -- it makes the SVD minimize the error actually incurred -- but recovering
    # coefficients as `S V^T / pw` amplifies every mode by `1/pw`, which blows up in sparsely
    # populated sigma bins and gets worse with rank because the higher singular values are
    # smaller. Measured: with that form, rank 5 converged WORSE than rank 3 end to end
    # (`r[unw]` 0.043 vs 0.187 after 20 L-BFGS iterations) and tripped a line-search failure --
    # a rank-5 approximation being worse than rank-3 was the tell. Projection has no such factor
    # and is the optimal rank-M reconstruction at every sigma.
    coeff = modes.T @ (K - K0[:, None])
    return j, K0, j, modes, sg, coeff, S


def deposit_los_svd(pos, weight, sigma_x, res, boxsize, basis, worder=3, axis=2, mesh=None):
    """LOS dispersion deposit via the rank-M SVD factorization. `M+1` scatters, exact mass."""
    j0, K0, jm, modes, sg, coeff, _S = basis
    n = pos.shape[0]
    sx = jnp.reshape(jnp.asarray(sigma_x, dtype=jnp.float64), (-1,))
    sgj = jnp.asarray(sg)
    base = scatter(jnp.zeros((res,) * 3, dtype=jnp.float64), pos, n, res, boxsize,
                   dtype_num=64, worder=worder, weight=weight)
    total = _conv_axis(base, j0, K0, axis=axis)
    for m in range(modes.shape[1]):
        cm = jnp.interp(sx, sgj, jnp.asarray(coeff[m]))
        m_b = scatter(jnp.zeros((res,) * 3, dtype=jnp.float64), pos, n, res, boxsize,
                      dtype_num=64, worder=worder, weight=weight * cm[:, None])
        total = total + _conv_axis(m_b, jm, modes[:, m], axis=axis)
    return total if mesh is None else mesh + total


def deposit_los_svd_multi(pos, weight, sigma_x, res, boxsize, basis, worder=3, axis=2,
                          chunk=None, mesh=None, use_custom_vjp=False):
    """`deposit_los_svd`, but with ONE shared-stencil multi-channel scatter.

    The SVD factorization already reduced the deposit from `2 n_cells + 1` scatters to `M + 1`.
    Those remaining scatters all deposit the SAME positions with different weights, and a direct
    measurement (see `paint_scatter_multi`) shows the backward pass is dominated by rebuilding
    the stencil indices and TSC weights rather than by gather traffic -- so issuing them as one
    multi-channel scatter, which builds the stencil once and lets autodiff share it across every
    channel and both VJPs, is nearly free per extra channel.

    Measured at RES=128 / 2.1M particles, 6 channels: 4.63x faster forward and **6.80x faster
    gradient** than six separate DISCO-DJ scatters, with the forward agreeing to 1.4e-14 and the
    position/weight gradients to 9.8e-11 / 1.4e-14.

    `worder` is accepted for signature compatibility; the shared-stencil path implements TSC
    (worder=3) only, which is this program's own deposit convention (H0.4).
    """
    if worder != 3:
        raise ValueError("deposit_los_svd_multi implements TSC (worder=3) only")
    if use_custom_vjp:
        # the hand-derived rule takes an ARRAY of channel weights (a callable cannot be a
        # custom_vjp argument), so build them here instead of per chunk
        from hyppm.paint_scatter_vjp import scatter_multi_vjp
    else:
        from hyppm.paint_scatter import scatter_multi_flat
    j0, K0, jm, modes, sg, coeff, _S = basis
    M = modes.shape[1]
    sx = jnp.reshape(jnp.asarray(sigma_x, dtype=jnp.float64), (-1,))
    sgj = jnp.asarray(sg)
    w0 = jnp.reshape(weight, (-1,))
    cj = [jnp.asarray(coeff[m]) for m in range(M)]

    def chans(lo, hi):
        """Build this chunk's (m, M+1) channel weights on demand.

        Materialising all M+1 full-length channels up front costs (M+1) n float64 for the list
        plus the same again for the stack -- 12.8 GiB at RES=512 -- which `chunk` cannot bound
        and which is what made the RES=512 deposit OOM at 22.08 GiB. Built per chunk, it is
        (M+1) * chunk instead.
        """
        w = w0[lo:hi]
        sxc = sx[lo:hi] if sx.shape[0] > 1 else sx
        return jnp.stack([w] + [w * jnp.interp(sxc, sgj, cj[m]) for m in range(M)], axis=-1)

    if use_custom_vjp:
        # NOTE, measured not assumed: the hand-derived rule cannot take the callable weight
        # form (a callable is not a valid custom_vjp argument), so this path materialises all
        # M+1 full-length channels -- 12.8 GiB at RES=512, which is exactly the residency the
        # callable form was introduced to remove, and it makes the FORWARD fail there (13.03
        # GiB) even though the autodiff path runs in 2.5 s. Use it only where the channels fit.
        meshes = scatter_multi_vjp(pos, chans(0, w0.shape[0]), res, boxsize, chunk)
    else:
        meshes = scatter_multi_flat(pos, chans, res, boxsize, chunk=chunk, n_channels=M + 1,
                                    dtype=w0.dtype)
    total = _conv_axis(meshes[0], j0, K0, axis=axis)
    for m in range(M):
        total = total + _conv_axis(meshes[m + 1], jm, modes[:, m], axis=axis)
    return total if mesh is None else mesh + total
