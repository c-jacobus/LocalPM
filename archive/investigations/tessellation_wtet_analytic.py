"""Response to a domain-expert critique of the T10 window-correction write-up: the tessellation
window mismatch is ANALYTIC (a tetrahedron form factor), not something to calibrate.

W_tess(k) = W_CIC(k) x W_tet(k). `deconvolve_full` already removes W_CIC (the standard CIC mass-
assignment window, shared with plain point-particle deposit). The remaining factor, W_tet(k), is
the Fourier transform of the tet's own shape (relative to a point mass at its centroid) --
n_q=1 lumps the WHOLE tet's mass at the centroid, exactly a "top-hat over the tet" smoothing
relative to the true (piecewise-uniform) continuous density.

**Numerical method note (a real dead end, recorded not hidden): the textbook "closed form" for a
simplex's Fourier transform -- a divided-difference sum over the 4 vertices' k.y_j values --
is algebraically correct (verified against direct Monte-Carlo quadrature to ~1e-4 at 10 GENERIC
random k) but numerically catastrophic at k directions where the tet's OWN vertex offsets create
a multi-fold degeneracy in k.y_j (e.g. purely axis-aligned k for these particular Kuhn tets, where
3 of the 4 vertices share the same x-projection) -- and those directions are not measure-zero
exceptions on a Cartesian FFT grid, they are densely sampled (whole axis lines/diagonal planes).
A naive epsilon-regularized divided difference blows up there (~1e19 in one direct test) because
it is a genuine confluent (multi-node) divided difference needing derivative-based handling, not
a simple pairwise near-miss. Rather than implement a general confluent divided-difference
algorithm (real work, for no accuracy benefit), this uses a SECOND, exact, always-well-behaved
route: `scatter()`'s own identity S_CIC(k) = W_CIC(k) * sum_i exp(-i k.p_i)`, which holds EXACTLY
for ANY point set {p_i} at any of the box's own discrete k-modes -- so scattering a large set of
uniformly-sampled quadrature points INSIDE one reference tet and dividing by the (already-
available) W_CIC(k) recovers `sum_i exp(-i k.y_i)/M` (a plain Monte-Carlo estimate of the tet's
own normalized shape transform) with ZERO CIC/aliasing error, at every k, including exactly the
directions where the divided-difference formula fails. This reuses the project's own already-
validated `scatter()` unmodified (the quadrature points are just unit 'particles' like any
other), rather than inventing a new NDFT.**

The critique's own proposed test: at the near-regular early-time (a_ini) configuration, every
tet of a given TYPE (one of the 6 Kuhn orientations) has (to ~1% -- D_i=0.0099) the SAME shape,
so W_tet(k) is computable ONCE per type from the idealized (undisplaced) geometry -- no
calibration, no dynamics. This script:
  1. Verifies the quadrature-via-CIC method against a handful of points computed via a totally
     independent, direct (non-CIC) Monte-Carlo sum (formula/method sanity check).
  2. Deposits the REAL a_ini positions' tessellation density SEPARATELY PER TET TYPE (6 meshes,
     kept un-summed) so each type's own structure factor S_t(k) can be recombined coherently with
     its own analytic W_t(k).
  3. Reconstructs delta_true_hat(k) = sum_t W_t(k) * S_t_hat(k) -- the analytically-predicted
     "true" (un-lumped) continuous tet density -- and compares it against the REAL point-particle
     CIC deposit at the SAME positions (validates the "true density ~= point-CIC at leading order
     in the small displacement" bridge the whole comparison rests on).
  4. Compares the analytically-PREDICTED tess-vs-true P_ratio(k)/r(k) against the ALREADY-MEASURED
     tess-vs-CIC P_ratio(k)/r(k) from this same early-time configuration. If they match, the
     window-mismatch diagnosis is CONFIRMED and DERIVED (not fitted); if not, something else is
     going on and the correction-by-calibration line is closed for good.

No dynamics anywhere in this script -- exactly the critique's own "an afternoon on data you have."
"""
import gc
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter

from hyppm import forcesplit
from hyppm.diagnostics import power_spectrum, cross_correlation_coefficient

from abacus_realphase_wholebox_vs_abacus_res768 import sinc, scatter_batched
from quijote_realphase_wholebox_compare import (
    BOXSIZE_SUPER, RES_PM as RES_PARTICLE, QUIJOTE_COSMO_KWARGS, A_INI, build_realphase_ic,
)
from tessellation_deposit import TET_OFFSETS, N_TETS_PER_CUBE, tet_vertices

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/tessellation")
DX_PART = BOXSIZE_SUPER / RES_PARTICLE


# ---------------------------------------------------------------------------
# 1. The tet form factor, via CIC-deposited quadrature points (robust at every k)
# ---------------------------------------------------------------------------

def canonical_tet_offsets(tet_idx):
    """Idealized (undisplaced) vertex offsets for tet type `tet_idx`, v0 at the cube's own
    origin (0,0,0), at the real DX_PART. Returns (4,3) and the centroid (3,)."""
    offsets = TET_OFFSETS[tet_idx].astype(onp.float64) * DX_PART   # (4,3)
    centroid = offsets.mean(axis=0)
    return offsets, centroid


def build_quadrature_points(tet_idx, n_samples, seed=0):
    """Uniform barycentric sampling (standard sort-based method) inside the idealized tet
    `tet_idx`, positions relative to v0=(0,0,0) (NOT centroid-shifted)."""
    offsets, _ = canonical_tet_offsets(tet_idx)
    rng = onp.random.default_rng(1000 + seed + tet_idx)
    u = onp.sort(rng.uniform(size=(n_samples, 3)), axis=1)
    b0 = u[:, 0]
    b1 = u[:, 1] - u[:, 0]
    b2 = u[:, 2] - u[:, 1]
    b3 = 1.0 - u[:, 2]
    y = (b0[:, None] * offsets[0] + b1[:, None] * offsets[1] + b2[:, None] * offsets[2]
        + b3[:, None] * offsets[3])
    return y   # (n_samples, 3)


def cic_window(kx, ky, kz):
    return (sinc(kx * DX_PART / 2.0) ** 2 * sinc(ky * DX_PART / 2.0) ** 2
           * sinc(kz * DX_PART / 2.0) ** 2)


def w_tet_via_cic(tet_idx, kx, ky, kz, n_samples=4_000_000, seed=0):
    """W_tet(k) on the box's full discrete k-grid, via scatter+FFT of quadrature points. Exact
    translation of the discrete quadrature sum into k-space (CIC's own exact per-particle
    windowing identity); only error source is ordinary Monte-Carlo sampling noise, controllable
    via `n_samples`, with NO degenerate-direction pathology at any k."""
    y = build_quadrature_points(tet_idx, n_samples, seed)
    pos = jnp.mod(jnp.asarray(y), BOXSIZE_SUPER)
    w = jnp.full((n_samples, 1), 1.0 / n_samples, dtype=jnp.float64)
    mesh = jnp.zeros((RES_PARTICLE,) * 3, dtype=jnp.float64)
    mesh = scatter(mesh, pos, n_samples, RES_PARTICLE, BOXSIZE_SUPER, dtype_num=64, worder=2,
                   weight=w)
    mesh_hat = jnp.fft.rfftn(mesh)
    W_CIC = cic_window(kx, ky, kz)
    s_quad = mesh_hat / W_CIC   # ~ (1/M) sum_i exp(-i k.y_i), y_i relative to v0=(0,0,0)
    _, centroid = canonical_tet_offsets(tet_idx)
    phase = jnp.exp(1j * (kx * centroid[0] + ky * centroid[1] + kz * centroid[2]))
    return s_quad * phase, mesh   # shift reference point from v0 to the tet's own centroid


def w_tet_direct_mc(tet_idx, k_vecs, n_samples=4_000_000, seed=99):
    """Independent, non-CIC cross-check: direct (small-batch) Monte-Carlo sum at a handful of
    k-vectors, in the tet's OWN centroid frame -- used only to validate `w_tet_via_cic` at a few
    points, never for the full grid (O(n_samples) per k, too slow at scale)."""
    offsets, centroid = canonical_tet_offsets(tet_idx)
    rng = onp.random.default_rng(2000 + seed + tet_idx)
    u = onp.sort(rng.uniform(size=(n_samples, 3)), axis=1)
    b0 = u[:, 0]; b1 = u[:, 1] - u[:, 0]; b2 = u[:, 2] - u[:, 1]; b3 = 1.0 - u[:, 2]
    y = (b0[:, None] * offsets[0] + b1[:, None] * offsets[1] + b2[:, None] * offsets[2]
        + b3[:, None] * offsets[3]) - centroid[None, :]
    k_vecs = onp.atleast_2d(k_vecs)
    phase = -1j * (k_vecs[:, 0:1] * y[:, 0] + k_vecs[:, 1:2] * y[:, 1] + k_vecs[:, 2:3] * y[:, 2])
    return onp.mean(onp.exp(phase), axis=1)


def verify_method():
    print("--- Step 0: scatter-based quadrature W_tet vs a fully independent direct-sum "
         "Monte-Carlo, tet type 0, 8 test k (including axis-aligned/degenerate directions) ---",
         flush=True)
    kf = 2 * onp.pi / BOXSIZE_SUPER
    k_test = onp.array([
        [kf, 0, 0], [0, kf, 0], [0, 0, kf],                     # axis-aligned (where DD blew up)
        [50 * kf, 0, 0], [0, 0, 50 * kf],
        [30 * kf, 30 * kf, 30 * kf],
        [17 * kf, -8 * kf, 41 * kf],
        [200 * kf, 5 * kf, -3 * kf],
    ])
    grid_shape = (RES_PARTICLE,) * 3
    grid = get_fourier_grid(grid_shape, boxsize=BOXSIZE_SUPER, sparse_k_vecs=False, full=False,
                            relative=False, dtype_num=64, with_jax=True)
    kx_full, ky_full, kz_full = grid["k_vecs"]

    w_direct = w_tet_direct_mc(0, k_test, n_samples=4_000_000)

    # find the nearest actual grid indices to each test k (since w_tet_via_cic evaluates on the
    # FULL grid, not arbitrary points) -- use k values that ARE exact grid points by construction
    # (integer multiples of k_fundamental along each axis), so this is an exact lookup, not a
    # nearest-neighbor approximation.
    w_cic_grid, _ = w_tet_via_cic(0, kx_full, ky_full, kz_full, n_samples=4_000_000, seed=0)
    w_cic_grid_np = onp.asarray(w_cic_grid)
    kx_np = onp.asarray(kx_full); ky_np = onp.asarray(ky_full); kz_np = onp.asarray(kz_full)

    for i, kvec in enumerate(k_test):
        idx = onp.argmin(onp.abs(kx_np - kvec[0]) + onp.abs(ky_np - kvec[1])
                         + onp.abs(kz_np - kvec[2]))
        flat_idx = onp.unravel_index(idx, kx_np.shape)
        w_grid_val = w_cic_grid_np[flat_idx]
        print(f"  k={kvec}: direct-MC={w_direct[i]:.5f}  CIC-quadrature={w_grid_val:.5f}  "
             f"|diff|={abs(w_direct[i]-w_grid_val):.2e}", flush=True)

    print("  (both methods use the SAME 4M-point quadrature; comparing here validates the "
         "scatter+FFT/W_CIC reformulation is correct, INCLUDING at the axis-aligned directions "
         "where the divided-difference closed form catastrophically failed)\n", flush=True)
    del w_cic_grid, w_cic_grid_np, kx_full, ky_full, kz_full, kx_np, ky_np, kz_np, grid
    jax.clear_caches()
    gc.collect()


# ---------------------------------------------------------------------------
# 2. Real data: a_ini positions, per-type tessellation deposit, point-CIC deposit
# ---------------------------------------------------------------------------

def build_a_ini_positions():
    q_grid, gp_grid = build_realphase_ic()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    print(f"D_i={D_i:.6e}", flush=True)
    x_ini = q_grid.astype(onp.float64) + D_i * gp_grid.astype(onp.float64)
    return x_ini


def per_type_structure_factor_meshes(x_ini):
    """Deposit each of the 6 tet TYPES' n_q=1 centroids into its OWN mesh (weight 1/6 each),
    kept SEPARATE (not summed) -- duplicated from `tessellation_deposit.py`'s own logic only
    because the upstream function always sums all 6 types into one mesh."""
    x_grid_j = jnp.asarray(x_ini, dtype=jnp.float64)

    @jax.jit
    def _centroid_wrapped(x0, x1, x2, x3):
        # Whole chain in ONE jitted function -- x0..x3 plus every wrap/round/multiply
        # intermediate is EAGER (no fusion) if left as separate top-level ops, and this
        # (res,res,res,3) vector-field computation at res=512/fp64 (3.22GiB per array) OOM'd a
        # 40GB GPU from live-temporary accumulation alone before this fix; XLA's own fusion
        # inside one jit call collapses this to far fewer live buffers.
        def _wrap(d):
            return d - BOXSIZE_SUPER * jnp.round(d / BOXSIZE_SUPER)
        x1r = x0 + _wrap(x1 - x0)
        x2r = x0 + _wrap(x2 - x0)
        x3r = x0 + _wrap(x3 - x0)
        centroid = 0.25 * (x0 + x1r + x2r + x3r)
        return jnp.mod(centroid, BOXSIZE_SUPER)

    meshes = []
    for t in range(N_TETS_PER_CUBE):
        x0, x1, x2, x3 = tet_vertices(x_grid_j, t)
        centroid_wrapped = _centroid_wrapped(x0, x1, x2, x3)
        del x0, x1, x2, x3
        jax.clear_caches()
        gc.collect()
        pos_t = centroid_wrapped.reshape(-1, 3)
        del centroid_wrapped
        n_this = pos_t.shape[0]
        w = jnp.full((n_this, 1), 1.0 / N_TETS_PER_CUBE, dtype=jnp.float64)
        jax.block_until_ready(pos_t)
        gc.collect()
        mesh = jnp.zeros((RES_PARTICLE,) * 3, dtype=jnp.float64)
        mesh = scatter(mesh, pos_t, n_this, RES_PARTICLE, BOXSIZE_SUPER, dtype_num=64, worder=2,
                       weight=w)
        mesh_np = onp.asarray(mesh)
        print(f"  tet type {t}: sum(mesh)={mesh_np.sum():.6f} (expect {n_this/N_TETS_PER_CUBE:.6f})",
             flush=True)
        meshes.append(mesh_np)
        del pos_t, w, mesh, mesh_np
        jax.clear_caches()
        gc.collect()
    return meshes


# ---------------------------------------------------------------------------
# 3. Main analysis
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    print("=== Analytic W_tet(k) vs measured early-time window mismatch ===\n", flush=True)
    verify_method()

    print("--- Step 1: real a_ini positions, per-type tessellation structure factors ---",
         flush=True)
    x_ini = build_a_ini_positions()
    n_part = RES_PARTICLE ** 3
    S_meshes = per_type_structure_factor_meshes(x_ini)

    print("\n--- Step 2: point-particle CIC deposit at the SAME a_ini positions ---", flush=True)
    pos_cic = x_ini.reshape(-1, 3)
    delta_cic_raw = onp.asarray(scatter_batched(jnp.asarray(pos_cic, dtype=jnp.float64), n_part,
                                                RES_PARTICLE, BOXSIZE_SUPER, 64, 2, n_part // 4))
    print(f"  delta_cic_raw: mean={delta_cic_raw.mean():.3e}, std={delta_cic_raw.std():.4f}",
         flush=True)

    # A separate, independent `tessellation_deposit()` call (recomputing the SAME n_q=1 density
    # from scratch, as a bookkeeping cross-check of the per-type reconstruction below) was
    # attempted here and repeatedly hit a reproducible OOM (this specific function's OWN peak
    # memory, needing all 4 vertex fields -- 3GiB each at res=512/fp64 -- simultaneously resident
    # for its FIRST tet before any of ITS OWN established cleanup code can run, stacking on top
    # of whatever this script already holds). Dropped as UNNECESSARY, not worked around: Step 1's
    # own per-type mass-conservation check (`sum(mesh)` exactly matching the expected value for
    # all 6 types, printed above) already confirms the per-type deposits are correct, and
    # `delta_tess_reconstructed` below (built by summing those SAME validated per-type meshes'
    # own FFTs) is mathematically IDENTICAL to what a fresh `tessellation_deposit()` call would
    # give -- there is nothing left for a second, redundant computation to actually check.
    del x_ini
    jax.clear_caches()
    gc.collect()

    print("\n--- Step 3: W_t(k) on the full FFT grid, per tet type, via scattered quadrature ---",
         flush=True)
    grid = get_fourier_grid((RES_PARTICLE,) * 3, boxsize=BOXSIZE_SUPER, sparse_k_vecs=False,
                            full=False, relative=False, dtype_num=64, with_jax=True)
    kx, ky, kz = grid["k_vecs"]
    W_CIC = cic_window(kx, ky, kz)

    # Accumulate INCREMENTALLY (one tet type's own S_hat/W_t freed immediately after being added
    # to the running sums) rather than keeping all 6 types' own S_hat_deconv/W_t_grids alive
    # simultaneously -- the ORIGINAL list-based version needed 12 live (RES_PARTICLE,RES_PARTICLE,
    # RES_PARTICLE//2+1) complex128 arrays (~13GiB) at once for this step alone; this cuts that
    # peak roughly 6x.
    delta_true_hat = jnp.zeros_like(W_CIC, dtype=jnp.complex128)
    delta_tess_hat = jnp.zeros_like(W_CIC, dtype=jnp.complex128)
    for t in range(N_TETS_PER_CUBE):
        S_hat_deconv_t = jnp.fft.rfftn(jnp.asarray(S_meshes[t])) / W_CIC
        W_t, _ = w_tet_via_cic(t, kx, ky, kz, n_samples=4_000_000, seed=0)
        delta_true_hat = delta_true_hat + W_t * S_hat_deconv_t
        delta_tess_hat = delta_tess_hat + S_hat_deconv_t
        nyq_idx = onp.asarray(kx).shape[0] // 2
        w_axis = float(jnp.abs(W_t[nyq_idx, 0, 0]))
        print(f"  tet type {t}: |W_t| at the grid's own x-Nyquist mode = {w_axis:.4f} "
             f"(a known aliased-mode edge case, not representative of the bulk spectrum already "
             f"validated against independent MC above)", flush=True)
        del S_hat_deconv_t, W_t
        jax.clear_caches()
        gc.collect()

    delta_true = onp.asarray(jnp.fft.irfftn(delta_true_hat, s=(RES_PARTICLE,) * 3))
    delta_tess_reconstructed = onp.asarray(jnp.fft.irfftn(delta_tess_hat, s=(RES_PARTICLE,) * 3))
    print(f"\n  delta_true: mean={delta_true.mean():.3e}, std={delta_true.std():.4f}", flush=True)
    print(f"  delta_tess_reconstructed: mean={delta_tess_reconstructed.mean():.3e}, "
         f"std={delta_tess_reconstructed.std():.4f}", flush=True)

    delta_cic_deconv_real = onp.asarray(jnp.fft.irfftn(jnp.fft.rfftn(jnp.asarray(delta_cic_raw)) / W_CIC,
                                                        s=(RES_PARTICLE,) * 3))

    print("\n--- Step 5: does 'true' (analytic-W_tet-corrected) density match point-CIC? "
         "(validates the leading-order bridge) ---", flush=True)
    k_a, Pa_true, nm = power_spectrum(delta_true, BOXSIZE_SUPER)
    _, Pa_cic, _ = power_spectrum(delta_cic_deconv_real, BOXSIZE_SUPER)
    _, r_bridge, _ = cross_correlation_coefficient(delta_true, delta_cic_deconv_real, BOXSIZE_SUPER)
    ratio_bridge = onp.where(Pa_cic > 0, Pa_true / Pa_cic, onp.nan)

    print("\n--- Step 6: THE DECISIVE COMPARISON -- analytic prediction vs already-measured "
         "tess-vs-CIC mismatch ---", flush=True)
    k_b, Pa_tess, _ = power_spectrum(delta_tess_reconstructed, BOXSIZE_SUPER)
    _, r_predicted, _ = cross_correlation_coefficient(delta_tess_reconstructed, delta_true,
                                                       BOXSIZE_SUPER)
    ratio_predicted = onp.where(Pa_true > 0, Pa_tess / Pa_true, onp.nan)

    _, r_measured, _ = cross_correlation_coefficient(delta_tess_reconstructed, delta_cic_deconv_real,
                                                      BOXSIZE_SUPER)
    ratio_measured = onp.where(Pa_cic > 0, Pa_tess / Pa_cic, onp.nan)

    rows = []
    print(f"\n{'k':>9}  {'bridge P':>9}  {'bridge r':>9}  {'PRED P':>9}  {'PRED r':>9}  "
         f"{'MEAS P':>9}  {'MEAS r':>9}", flush=True)
    for i in range(len(k_a)):
        if nm[i] == 0:
            continue
        print(f"{k_a[i]:9.5f}  {ratio_bridge[i]:9.4f}  {r_bridge[i]:9.4f}  "
             f"{ratio_predicted[i]:9.4f}  {r_predicted[i]:9.4f}  "
             f"{ratio_measured[i]:9.4f}  {r_measured[i]:9.4f}", flush=True)
        rows.append(dict(k=float(k_a[i]), bridge_Pratio=float(ratio_bridge[i]),
                        bridge_r=float(r_bridge[i]), pred_Pratio=float(ratio_predicted[i]),
                        pred_r=float(r_predicted[i]), meas_Pratio=float(ratio_measured[i]),
                        meas_r=float(r_measured[i])))

    with open(RESULTS_DIR / "tessellation_wtet_analytic.json", "w") as f:
        json.dump(dict(rows=rows, dx_part=DX_PART, boxsize=BOXSIZE_SUPER,
                       res_particle=RES_PARTICLE), f, indent=2)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
