"""SMOOTHED_LPT_MESH.md Phase 1, M2 gate -- CORRECTED per the scoping gap flagged in
LPT_MESH_RESULTS.md sec 5.1: the RHS must be the mass-conservation-derived, Js-weighted source
(sec 3.1/3.2), not an arbitrary external density.

Resolved algebra (this session, after the first M2 attempt's "residual does not decrease as
k_s->infinity" result flagged a real gap): at eta=0 (the k_s->infinity limit, Psi_s=Psi_full
exactly), the design brief's own field equation

    d_a( Js K^ab d_b phi ) = Js delta = 1/J_eta - Js  --(sec 3.1/3.2)--

reduces, at eta=0 (J_eta=1), to `d_a(Js K^ab d_b phi) = 1 - Js` -- and this is NOT an
approximation, it is algebraically EXACT: the standard coordinate transformation of the Laplacian,
`laplacian_x(phi) = (1/J) d_a(J K^ab d_b phi)`, at J=Js (eta=0) gives `Js*laplacian_x(phi) =
d_a(Js K^ab d_b phi)`. Setting the RHS `1-Js` equal to `Js*laplacian_x(phi)` gives
`laplacian_x(phi) = (1-Js)/Js = 1/Js - 1`, EXACTLY the mass-conservation density `delta_true =
1/J-1` at J=Js. So `source=1-Js` (mesh-frame) and `delta_true=1/Js-1` (Eulerian reference,
deposited at the TRUE positions X_s(q)) are the SAME physical equation, exactly, in this limit --
the correct pair to test M2's own "residual decreases as k_s->infinity" consistency check.

At finite k_s (eta != 0) this needs the full `1/J_eta - Js` (requiring J_eta, eta's own further
Jacobian) -- NOT built here; this script tests specifically the eta=0 special case's own trend
across k_s, i.e. does the corrected mesh-frame solve converge to the correct Eulerian answer as
smoothing is relaxed toward the exact (unsmoothed) limit.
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
from discodj.core.scatter_and_gather import scatter as discodj_scatter

from hyppm.ic.local_2lpt import fft_2lpt
from hyppm import forcesplit

from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, build_delta_ini_fiducial, lowpass_filter
from lpt_mesh_operator import build_Js_K, solve_cg
from lpt_mesh_phase1_gates import kbinned_1mr_Pratio, remap_mesh_to_eulerian

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DX_TARGET = 1000.0 / 48.0


def run_m2_v2(res=48, k_s_fracs=(0.05, 0.10, 0.15, 0.20, 0.25, 0.28)):
    dx = DX_TARGET
    boxsize = res * dx
    delta_ini = build_delta_ini_fiducial(res, boxsize, DEFAULT_COSMO_KWARGS, seed=0)
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    D_end = float(forcesplit.growth_D(dj_cosmo.cosmo, 1.0))
    E_end = float(forcesplit.growth_E(dj_cosmo.cosmo, 1.0))

    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = jnp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))
    k_nyq = onp.pi / dx
    psi_1_hat = jnp.fft.rfftn(psi_1, axes=(0, 1, 2))
    psi_2_hat = jnp.fft.rfftn(psi_2_ex, axes=(0, 1, 2))

    idx = onp.arange(res) * dx
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q_grid = jnp.asarray(onp.stack([qx, qy, qz], axis=-1))

    print(f"=== M2 v2 (corrected, Js-weighted source): res={res} dx={dx:.4f} ===", flush=True)
    out = []
    for k_s_frac in k_s_fracs:
        t0 = time.time()
        k_s = k_s_frac * k_nyq
        psi_1_s = jnp.fft.irfftn(lowpass_filter(psi_1_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
        psi_2_s = jnp.fft.irfftn(lowpass_filter(psi_2_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
        Psi_s = D_end * psi_1_s + E_end * psi_2_s
        Js, K = build_Js_K(Psi_s, dx)

        # Mesh-frame solve: source = 1 - Js (exact at eta=0; the leading-order/k_s->infinity limit).
        # Explicit zero-mean projection: the operator's own null space is the constant mode (M1:
        # eig_max~0), so CG has NO restoring force along that direction -- a source mean that is
        # merely floating-point-close to zero (not exactly) lets phi drift unboundedly over many
        # iterations (measured directly: mean(source)~1.2e-11 alone caused CG to diverge to
        # phi~-2e25 with residual/source ~5.6e8, not a caustic/conditioning issue). Same fix this
        # project's own periodic solver already uses (`hyperbolic._project_zero_mode`).
        source_mesh = (1.0 - Js) - jnp.mean(1.0 - Js)
        phi_mesh, info = solve_cg(Js, K, dx, source_mesh, tol=1e-10, maxiter=3000)
        phi_mesh_eulerian = remap_mesh_to_eulerian(phi_mesh, Psi_s, dx, boxsize)

        # Eulerian reference: delta_true = 1/Js - 1, deposited at the TRUE positions X_s(q) (the
        # SAME physical density this source represents, at eta=0), then a plain FFT Poisson solve.
        X_s = jnp.mod(q_grid + Psi_s, boxsize)
        delta_true_at_X = (1.0 / jnp.where(Js != 0, Js, 1.0)) - 1.0
        n_part_tot = res ** 3
        zeros = jnp.zeros((res, res, res))
        raw_num = discodj_scatter(zeros, X_s.reshape(-1, 3), n_part_tot=n_part_tot, res=res, boxsize=boxsize,
                                  dtype_num=64, weight=delta_true_at_X.ravel()[:, None], worder=2, with_jax=True)
        raw_den = discodj_scatter(zeros, X_s.reshape(-1, 3), n_part_tot=n_part_tot, res=res, boxsize=boxsize,
                                  dtype_num=64, weight=jnp.ones((n_part_tot, 1)), worder=2, with_jax=True)
        den_safe = jnp.where(raw_den > 0, raw_den, 1.0)
        delta_true_eulerian = jnp.where(raw_den > 0, raw_num / den_safe, 0.0)

        fdelta = jnp.fft.rfftn(delta_true_eulerian)
        k2 = onp.asarray(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
        k2_safe = onp.where(k2 != 0, k2, 1.0)
        fphi_ref = jnp.asarray(-fdelta * (1.0 / k2_safe)).at[0, 0, 0].set(0.0)
        phi_fft_ref = jnp.fft.irfftn(fphi_ref, s=(res, res, res))

        rows = kbinned_1mr_Pratio(phi_mesh_eulerian, phi_fft_ref, boxsize, n_bins=8, kmax=0.1)
        worst_1mr = max(r["one_minus_r"] for r in rows)
        worst_Pdev = max(abs(r["P_ratio"] - 1) for r in rows)
        print(f"  k_s/kNyq={k_s_frac:.3f} (Js range [{float(Js.min()):.3f},{float(Js.max()):.3f}]): "
             f"CG info={info}  max(1-r)={worst_1mr:.3e} max|P_ratio-1|={worst_Pdev:.3e}  "
             f"({time.time()-t0:.1f}s)", flush=True)
        out.append(dict(k_s_frac=float(k_s_frac), cg_info=(int(info) if info is not None else None),
                       rows=rows, worst_1mr=worst_1mr, worst_Pdev=worst_Pdev,
                       Js_min=float(Js.min()), Js_max=float(Js.max())))
    return out


def main():
    out = run_m2_v2()
    with open(RESULTS_DIR / "lpt_mesh_m2_v2.json", "w") as f:
        json.dump(out, f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
