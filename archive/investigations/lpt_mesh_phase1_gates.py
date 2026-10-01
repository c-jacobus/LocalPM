"""SMOOTHED_LPT_MESH.md Phase 1, M1 + M2 gates.

Retargeted per LPT_MESH_RESULTS.md sec 4.3: Phase 0 found NO-GO at the fine production dx
(~5.2 Mpc/h) at any z down to z~1.5-2.3, but a genuine GO window at the ACTUAL target epoch
(z=0) once dx is coarsened past ~15.6-17.9 Mpc/h -- matching the design brief's own sec 4.5
"buffer collapses to the ~60 Mpc/h field domain of dependence" economics framing (a coarse
buffer/ghost mesh, not a fine production mesh). Phase 1 here targets exactly that regime:
dx=20.8333 Mpc/h (comfortably inside the confirmed-GO window, res=48 in the original res=1000
box), z_end=0, fiducial cosmology -- built directly at whatever small resolution each gate needs
(16^3/24^3 for M1's dense assembly, per the design brief's own sec 5 M1 spec), each its own
periodic box at the SAME dx so results are directly comparable across resolutions.

M1 -- operator symmetry: dense-assemble `apply_operator` at 16^3 and 24^3, check ||A-A^T||_inf
and the sign of its eigenvalues (should be <=0, negative-semidefinite).

M2 -- agreement with an FFT reference: solve the SAME source two ways -- (a) the mesh-frame
variable-coefficient solve via matrix-free CG (`solve_cg`); (b) a standard FFT Poisson solve
on the same (Eulerian, since M1/M2 do not move any particles -- Phase 1 is solve-only, per the
brief's own scoping) mesh. Report k-resolved 1-r(k)/P_ratio(k) at k<0.1, and confirm the
residual DECREASES as k_s -> infinity (mesh -> uniform, Js->1, K->I), the consistency check
that the metric terms are right.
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
from hyppm.operators import apply_laplacian

from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial, lowpass_filter
from lpt_mesh_operator import build_Js_K, apply_operator, m1_symmetry_check, solve_cg
from discodj.core.scatter_and_gather import scatter as discodj_scatter

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DX_TARGET = 1000.0 / 48.0  # 20.8333 Mpc/h -- inside the confirmed-GO window (sec 4.3)
K_S_FRAC_TARGET = 0.30  # fraction of k_Nyq at THIS dx, well inside the sec 4.3 GO window


def build_Psi_s(res, dx, cosmo_kwargs, z_init, z_end, k_s_frac, seed=0):
    boxsize = res * dx
    delta_ini = build_delta_ini_fiducial(res, boxsize, cosmo_kwargs, seed=seed)
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=cosmo_kwargs, precision="double").with_timetables()
    a_end = 1.0 / (1.0 + z_end)
    D_end = float(forcesplit.growth_D(dj_cosmo.cosmo, a_end))
    E_end = float(forcesplit.growth_E(dj_cosmo.cosmo, a_end))

    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = jnp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))
    k_nyq = onp.pi / dx
    k_s = k_s_frac * k_nyq

    psi_1_hat = jnp.fft.rfftn(psi_1, axes=(0, 1, 2))
    psi_2_hat = jnp.fft.rfftn(psi_2_ex, axes=(0, 1, 2))
    psi_1_s = jnp.fft.irfftn(lowpass_filter(psi_1_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
    psi_2_s = jnp.fft.irfftn(lowpass_filter(psi_2_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
    Psi_s = D_end * psi_1_s + E_end * psi_2_s

    delta_true_at_zend = None  # for M2, need a SOURCE field: use delta_ini scaled by D_end (linear proxy)
    return Psi_s, delta_ini, D_end, dj_cosmo.cosmo, boxsize


def run_m1(res_list=(16, 24)):
    print("=== M1: operator symmetry ===", flush=True)
    out = []
    for res in res_list:
        t0 = time.time()
        Psi_s, delta_ini, D_end, cosmo, boxsize = build_Psi_s(
            res, DX_TARGET, DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, 0.0, K_S_FRAC_TARGET, seed=0)
        Js, K = build_Js_K(Psi_s, DX_TARGET)
        print(f"  res={res}: Js range=[{float(Js.min()):.4f},{float(Js.max()):.4f}] "
             f"({time.time()-t0:.1f}s to build)", flush=True)
        asym, eig_max, eig_min = m1_symmetry_check(res, Js, K, DX_TARGET)
        print(f"  res={res}: ||A-A^T||_inf={asym:.3e}  eig_max={eig_max:.4e}  eig_min={eig_min:.4e}  "
             f"({time.time()-t0:.1f}s total)", flush=True)
        out.append(dict(res=res, dx=DX_TARGET, Js_min=float(Js.min()), Js_max=float(Js.max()),
                       asym=asym, eig_max=eig_max, eig_min=eig_min))
    return out


def m2_fft_poisson_reference(source, dx):
    """Standard FFT Poisson solve: laplacian(phi) = source, periodic box."""
    res = source.shape[0]
    fsource = jnp.fft.rfftn(source)
    k_vecs = get_fourier_grid((res,) * 3, boxsize=res * dx, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    k2 = onp.asarray(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k2_safe = onp.where(k2 != 0, k2, 1.0)
    fphi = jnp.asarray(-fsource * (1.0 / k2_safe))
    fphi = fphi.at[0, 0, 0].set(0.0)
    return jnp.fft.irfftn(fphi, s=(res, res, res))


def remap_mesh_to_eulerian(field_mesh, Psi_s, dx, boxsize):
    """Pull a field known at MESH-frame grid points q_i back to the Eulerian grid at the same
    labels, by CIC-depositing its value at each point's own true physical position
    X_s(q_i)=q_i+Psi_s(q_i) -- the "mapped back to Eulerian coordinates" step M2 asks for
    (sec 5). Weighted-scatter mean (deposit value-weighted mass, deposit count, divide) --
    the same technique CLAUDE.md's Abacus density-reduction fix already established for exactly
    this "weighted, not normalized-as-contrast" scatter path."""
    res = field_mesh.shape[0]
    idx = onp.arange(res) * dx
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q_grid = jnp.asarray(onp.stack([qx, qy, qz], axis=-1))
    X_s = jnp.mod(q_grid + Psi_s, boxsize)
    n_part_tot = res ** 3
    zeros = jnp.zeros((res, res, res))
    num = discodj_scatter(zeros, X_s.reshape(-1, 3), n_part_tot=n_part_tot, res=res, boxsize=boxsize,
                          dtype_num=64, weight=field_mesh.ravel()[:, None], worder=2, with_jax=True)
    den = discodj_scatter(zeros, X_s.reshape(-1, 3), n_part_tot=n_part_tot, res=res, boxsize=boxsize,
                          dtype_num=64, weight=jnp.ones((n_part_tot, 1)), worder=2, with_jax=True)
    den_safe = jnp.where(den > 0, den, 1.0)
    return jnp.where(den > 0, num / den_safe, 0.0)


def kbinned_1mr_Pratio(a, b, boxsize, n_bins=10, kmax=0.1):
    res = a.shape[0]
    fa = jnp.fft.rfftn(a)
    fb = jnp.fft.rfftn(b)
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))
    fa, fb = onp.asarray(fa), onp.asarray(fb)
    Paa = (fa * onp.conj(fa)).real
    Pbb = (fb * onp.conj(fb)).real
    Pab = (fa * onp.conj(fb)).real
    kmag_flat, Paa_f, Pbb_f, Pab_f = kmag.ravel(), Paa.ravel(), Pbb.ravel(), Pab.ravel()
    mask = (kmag_flat > 0) & (kmag_flat <= kmax)
    bins = onp.linspace(0, kmax, n_bins + 1)
    idx = onp.digitize(kmag_flat[mask], bins) - 1
    rows = []
    for b_i in range(n_bins):
        sel = idx == b_i
        if not onp.any(sel):
            continue
        Paa_s, Pbb_s, Pab_s = Paa_f[mask][sel].sum(), Pbb_f[mask][sel].sum(), Pab_f[mask][sel].sum()
        r = Pab_s / onp.sqrt(Paa_s * Pbb_s)
        P_ratio = Paa_s / Pbb_s
        kmid = 0.5 * (bins[b_i] + bins[b_i + 1])
        rows.append(dict(k=float(kmid), one_minus_r=float(1 - r), P_ratio=float(P_ratio), n=int(sel.sum())))
    return rows


def run_m2(res=48, k_s_fracs=(0.15, 0.30, 0.60, 1.5, 4.0)):
    print("\n=== M2: agreement with FFT Poisson reference, vs k_s ===", flush=True)
    dx = DX_TARGET
    boxsize = res * dx
    delta_ini = build_delta_ini_fiducial(res, boxsize, DEFAULT_COSMO_KWARGS, seed=0)
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    D_end = float(forcesplit.growth_D(dj_cosmo.cosmo, 1.0))
    source = D_end * delta_ini  # linear-theory proxy density at a_end, same source for every k_s

    phi_fft = m2_fft_poisson_reference(source, dx)

    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = jnp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))
    k_nyq = onp.pi / dx
    E_end = float(forcesplit.growth_E(dj_cosmo.cosmo, 1.0))
    psi_1_hat = jnp.fft.rfftn(psi_1, axes=(0, 1, 2))
    psi_2_hat = jnp.fft.rfftn(psi_2_ex, axes=(0, 1, 2))

    out = []
    for k_s_frac in k_s_fracs:
        t0 = time.time()
        k_s = k_s_frac * k_nyq
        psi_1_s = jnp.fft.irfftn(lowpass_filter(psi_1_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
        psi_2_s = jnp.fft.irfftn(lowpass_filter(psi_2_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
        Psi_s = D_end * psi_1_s + E_end * psi_2_s
        Js, K = build_Js_K(Psi_s, dx)

        phi_mesh, info = solve_cg(Js, K, dx, source, tol=1e-10, maxiter=3000)

        # (a) naive: compare phi_mesh(q_i) directly against phi_fft(q_i) at the SAME grid index
        # (ignores that q_i's own true physical position is X_s(q_i)=q_i+Psi_s(q_i), not q_i).
        rows_naive = kbinned_1mr_Pratio(phi_mesh, phi_fft, boxsize, n_bins=8, kmax=0.1)
        # (b) remapped: pull phi_mesh back onto the Eulerian grid at each point's true physical
        # position first, THEN compare -- the literal M2 spec ("mapped back to Eulerian coords").
        phi_mesh_eulerian = remap_mesh_to_eulerian(phi_mesh, Psi_s, dx, boxsize)
        rows_remap = kbinned_1mr_Pratio(phi_mesh_eulerian, phi_fft, boxsize, n_bins=8, kmax=0.1)

        worst_1mr_naive = max(r["one_minus_r"] for r in rows_naive)
        worst_Pratio_dev_naive = max(abs(r["P_ratio"] - 1) for r in rows_naive)
        worst_1mr_remap = max(r["one_minus_r"] for r in rows_remap)
        worst_Pratio_dev_remap = max(abs(r["P_ratio"] - 1) for r in rows_remap)
        print(f"  k_s/kNyq={k_s_frac:.3f} (Js range [{float(Js.min()):.3f},{float(Js.max()):.3f}]): "
             f"CG info={info}  [naive] max(1-r)={worst_1mr_naive:.3e} max|P_ratio-1|={worst_Pratio_dev_naive:.3e}  "
             f"[remap] max(1-r)={worst_1mr_remap:.3e} max|P_ratio-1|={worst_Pratio_dev_remap:.3e}  "
             f"({time.time()-t0:.1f}s)", flush=True)
        out.append(dict(k_s_frac=float(k_s_frac), cg_info=(int(info) if info is not None else None), rows_naive=rows_naive,
                       rows_remap=rows_remap, worst_1mr_naive=worst_1mr_naive,
                       worst_Pratio_dev_naive=worst_Pratio_dev_naive, worst_1mr_remap=worst_1mr_remap,
                       worst_Pratio_dev_remap=worst_Pratio_dev_remap,
                       Js_min=float(Js.min()), Js_max=float(Js.max())))
    return out


def main():
    m1_out = run_m1()
    m2_out = run_m2()
    with open(RESULTS_DIR / "lpt_mesh_phase1_gates.json", "w") as f:
        json.dump(dict(m1=m1_out, m2=m2_out, dx_target=DX_TARGET, k_s_frac_target=K_S_FRAC_TARGET), f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
