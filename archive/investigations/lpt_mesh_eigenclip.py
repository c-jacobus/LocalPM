"""SMOOTHED_LPT_MESH.md, real eigenvalue-clipping + Helmholtz-projection attempt for the §4.6/§4.7
last-step (2LPT, step 6) failure -- the design brief's own regularization item 2, done properly
this time (§4.7's cheap spatial-blend proxy was decisively ruled out: it introduces a spurious
Jacobian contribution from the blend weight's own gradient).

Construction: symmetrize the deformation gradient `H = 0.5*(M+M^T)`, `M[...,i,a]=d_a(Psi_s^i)`
(same convention as `lpt_mesh_viability_v2.lambda1_distribution`); eigendecompose POINTWISE via
`onp.linalg.eigh` on CPU (GPU-batched `jnp.linalg.eigh` hits the SAME cuSolver
"gpusolverDnDsyevjBatched...invalid value" failure the earlier `jnp.linalg.det`/`solve` batched
calls hit this session -- confirmed directly, not assumed; CPU eigh was already proven to work at
this exact array size in `lambda1_distribution`, ~6s for (192,192,192,3,3)); clip every eigenvalue
at a floor `lambda_min_floor > -1` (so `1+lambda>epsilon`, i.e. J's own per-eigenvalue factor stays
bounded away from 0); reconstruct `H' = sum_k lambda_k_clipped * v_k v_k^T`; PROJECT H' back onto
a genuine gradient field via a vector Poisson solve, `laplacian(Psi_s'^i) = d_j(H'^ij)` (divergence
of each row as the source, standard Helmholtz-decomposition-style projection -- the step §4.7's
cheap blend skipped, which is exactly why it failed).
"""
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid

from hyppm.ic.local_2lpt import fft_2lpt
from hyppm import forcesplit
from hyppm.driver import bullfrog_schedule

from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial, lowpass_filter

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def grad_axis(field_component, dx, axis):
    return (jnp.roll(field_component, -1, axis=axis) - jnp.roll(field_component, 1, axis=axis)) / (2.0 * dx)


def min_js_field(Psi_s, dx):
    F = [[(1.0 if i == a else 0.0) + grad_axis(Psi_s[..., i], dx, a) for a in range(3)] for i in range(3)]
    (F00, F01, F02), (F10, F11, F12), (F20, F21, F22) = F
    return (F00 * (F11 * F22 - F12 * F21) - F01 * (F10 * F22 - F12 * F20)
           + F02 * (F10 * F21 - F11 * F20))


def eigenclip_project(Psi_s, dx, boxsize, lambda_min_floor=-0.85):
    """Symmetrize -> CPU eigh -> clip -> reconstruct -> Helmholtz-project back to a gradient
    field. Returns the corrected displacement Psi_s_clipped."""
    res = Psi_s.shape[0]
    t0 = time.time()
    M = onp.zeros((res, res, res, 3, 3))
    for i in range(3):
        for a in range(3):
            M[..., i, a] = onp.asarray(grad_axis(Psi_s[..., i], dx, a))
    H = 0.5 * (M + onp.swapaxes(M, -1, -2))
    print(f"    Hessian built, {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    w, v = onp.linalg.eigh(H)  # ascending eigenvalues, CPU -- avoids the GPU batched-eigh failure
    print(f"    eigh done, {time.time()-t0:.1f}s, lambda range=[{w.min():.4f},{w.max():.4f}]", flush=True)

    n_clipped = int(onp.sum(w < lambda_min_floor))
    w_clipped = onp.maximum(w, lambda_min_floor)

    # Reconstruct H' = V diag(w_clipped) V^T. NOTE (found via lpt_mesh_eigenclip_diagnose{,2}.py):
    # `onp.linalg.eigh` returns eigenvectors as COLUMNS of `v` (v[...,:,k] is the k-th eigenvector,
    # standard LAPACK convention) -- the correct reconstruction sums over k as the LAST index of
    # each v factor, "...ik,...k,...jk->...ij". An earlier version of this line used
    # "...ki,...k,...kj->...ij" (summing over k as the FIRST index, i.e. silently using v^T's ROWS
    # as if they were eigenvectors) -- verified on a random symmetric-matrix batch that this wrong
    # convention reconstructs A with rel_diff=1.26 (not even close), vs the correct convention's
    # 5.5e-16. This was the actual root cause of the "eigenclip zero-clip round-trip changes the
    # field by 57% RMS" discrepancy reported in LPT_MESH_RESULTS.md sec 4.8 -- NOT the irrotationality
    # of Psi_s under grad_axis (that effect is real but tiny, ~1.4% of the pipeline's own div+solve
    # step alone, confirmed by an independent hand-derived closed-form transfer function matching
    # the no-eigh pipeline to 5.9e-16).
    t0 = time.time()
    H_prime = onp.einsum("...ik,...k,...jk->...ij", v, w_clipped, v)
    print(f"    reconstructed, {time.time()-t0:.1f}s, n_clipped_eigs={n_clipped} "
         f"({n_clipped/res**3*100:.4f}% of cells' worst eigenvalue)", flush=True)

    # Helmholtz projection: source_i = d_j(H'_ij), then laplacian(Psi'^i) = source_i.
    # MATCHED discretization, not a continuum/standard-stencil solve: `d_j(H_ij)` here is built by
    # composing `grad_axis` (central difference) WITH ITSELF (once for M, once for the divergence)
    # -- exactly the "checkerboard" wide-stencil operator `lpt_mesh_operator.py`'s own M3 gate
    # already found (grad_axis twice != `operators.apply_laplacian`'s compact stencil). A real bug
    # was caught here directly: using the continuum `-k^2` (or the standard `lambda_disc`) inverse
    # kernel is a genuine operator-pair mismatch (this project's own standing lesson, credited into
    # CLAUDE.md this session) -- verified by a zero-clip sanity check (no eigenvalues actually
    # clipped, so the round-trip should be a near-identity): the continuum-kernel version gave
    # `rel_change_RMS=0.57` on a NO-OP, decisively wrong. Derived the correct matched symbol by hand
    # (Fourier symbol of `grad_axis` is `i*sin(k*dx)/dx`; composing it with itself along the same
    # axis and summing, for an irrotational Psi, gives `div_i_hat = Psi_i_hat * (-(1/dx^2)*sum_a
    # sin^2(k_a*dx))` -- NOT `-k^2` and NOT `lambda_disc`'s own `(4/dx^2)*sin^2(k_a*dx/2)`).
    H_prime = jnp.asarray(H_prime)
    source = jnp.zeros((res, res, res, 3), dtype=jnp.float64)
    for i in range(3):
        div_i = sum(grad_axis(H_prime[..., i, j], dx, j) for j in range(3))
        source = source.at[..., i].set(div_i)

    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    lambda_matched = -(1.0 / dx ** 2) * onp.asarray(sum(onp.sin(kv * dx) ** 2 for kv in k_vecs))
    # A real, distinct bug caught here: guarding only the LITERALLY-zero modes (`!=0`) is not
    # enough -- 7 modes at this res have `|lambda_matched|` as small as 5.5e-34 (floating-point
    # residue near a simultaneous zero-crossing on multiple axes, not exact zero), and dividing by
    # these gave a catastrophic `rel_change_RMS~1e12` blowup, measured directly before this fix.
    # Zero (or negligibly-small) modes carry no informative source content anyway -- setting them
    # to exactly zero in the solution is the correct, standard treatment (same convention as the
    # k=0 mean-mode handling already used throughout this project's own Poisson solves).
    eps = 1e-8 * float(onp.max(onp.abs(lambda_matched)))
    small_mode = onp.abs(lambda_matched) < eps
    lambda_safe = onp.where(small_mode, 1.0, lambda_matched)
    Psi_s_clipped_components = []
    for i in range(3):
        fsource = jnp.fft.rfftn(source[..., i])
        fpsi = jnp.where(jnp.asarray(small_mode), 0.0, fsource * (1.0 / lambda_safe))
        fpsi = fpsi.at[0, 0, 0].set(0.0)
        Psi_s_clipped_components.append(jnp.fft.irfftn(fpsi, s=(res, res, res)))
    Psi_s_clipped = jnp.stack(Psi_s_clipped_components, axis=-1)
    return Psi_s_clipped, n_clipped


def main():
    res, boxsize = 192, 1000.0
    dx = boxsize / res
    delta_ini = build_delta_ini_fiducial(res, boxsize, DEFAULT_COSMO_KWARGS, seed=0)
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)
    sched = bullfrog_schedule(dj_cosmo.cosmo, a_ini, 1.0, 6)
    all_a = sched["all_a"]
    D_nodes = onp.array([forcesplit.growth_D(dj_cosmo.cosmo, a) for a in all_a])
    E_nodes = onp.array([forcesplit.growth_E(dj_cosmo.cosmo, a) for a in all_a])

    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = jnp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))
    k_nyq = onp.pi / dx
    psi_1_hat = jnp.fft.rfftn(psi_1, axes=(0, 1, 2))
    psi_2_hat = jnp.fft.rfftn(psi_2_ex, axes=(0, 1, 2))

    k_s_fracs_accepted = [2.0, 0.26867986651978004, 0.05788532249433504, 0.05788532249433504,
                         0.03609443533654341]
    Psi_s_cum = jnp.zeros_like(psi_1)
    for n in range(5):
        dD = float(D_nodes[n + 1] - D_nodes[n])
        dE = float(E_nodes[n + 1] - E_nodes[n])
        k_s = k_s_fracs_accepted[n] * k_nyq
        d1_s = jnp.fft.irfftn(lowpass_filter(psi_1_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
        d2_s = jnp.fft.irfftn(lowpass_filter(psi_2_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
        Psi_s_cum = Psi_s_cum + dD * d1_s + dE * d2_s
    print(f"cumulative min_Js through step 5: {float(min_js_field(Psi_s_cum, dx).min()):.4f} "
         f"(sanity check vs sec 4.6: 0.1002)", flush=True)

    dD6 = float(D_nodes[6] - D_nodes[5])
    dE6 = float(E_nodes[6] - E_nodes[5])
    k_s_light = 0.02 * k_nyq
    d1_light = jnp.fft.irfftn(lowpass_filter(psi_1_hat, kmag, k_s_light, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
    d2_light = jnp.fft.irfftn(lowpass_filter(psi_2_hat, kmag, k_s_light, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
    Delta_light = dD6 * d1_light + dE6 * d2_light
    Psi_s_step6_light = Psi_s_cum + Delta_light
    print(f"step 6 (light k_s/kNyq=0.02) min_Js BEFORE clipping: "
         f"{float(min_js_field(Psi_s_step6_light, dx).min()):.4f} (sanity check vs sec 4.6: 0.0985/0.0989)",
         flush=True)

    for lambda_floor in [-1.0, -0.65, -0.55]:
        print(f"\n=== eigenvalue-clip + Helmholtz projection, lambda_min_floor={lambda_floor} ===", flush=True)
        Psi_s_clipped, n_clipped = eigenclip_project(Psi_s_step6_light, dx, boxsize, lambda_floor)
        min_js_after = float(min_js_field(Psi_s_clipped, dx).min())
        # How much did the projection change the field overall (RMS relative to the pre-clip field)?
        rel_change = float(jnp.linalg.norm(Psi_s_clipped - Psi_s_step6_light)
                          / jnp.linalg.norm(Psi_s_step6_light))
        print(f"  min_Js AFTER clip+project: {min_js_after:.4f}  rel_change_RMS={rel_change:.5f}  "
             f"n_clipped_eigs={n_clipped}", flush=True)


if __name__ == "__main__":
    main()
