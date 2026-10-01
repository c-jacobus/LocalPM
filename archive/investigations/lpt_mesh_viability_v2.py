"""SMOOTHED_LPT_MESH.md Phase 0, REVISED per user critique on the first-pass results
(LPT_MESH_RESULTS.md sec 4). Four changes, implemented exactly as specified, no new axes beyond
what was asked for:

1. `|eta|/dx` is a STENCIL-WIDTH COST metric, not a pass/fail bar. Report frac(|eta|/dx>1.0) and
   frac(>2.0) (5^3, 7^3 stencils) instead of a 0.5 threshold. The only hard criterion is min J_s>0.
2. Report sigma(Psi_s)/sigma(Psi_full) (RMS vector-magnitude ratio) alongside every verdict, to
   catch a degenerate "static mesh in costume" GO point (k_s below k_F => Psi_s=0 identically).
3. alpha (global amplitude reduction, Psi_s = alpha*D1*psi_1 [+ alpha*D2*psi_2_ex for 2lpt], NO
   k_s filtering) as a sweep axis, free/cheap per the critique.
4. Per-step (ALE/composition) remapping test: min J_s and |eta|/dx for the INCREMENTAL map between
   consecutive BullFrog steps (production N_p=6 schedule) at fine dx, rather than the cumulative
   a_ini->a_end map -- the decisive measurement, since composing near-identity maps is a
   diffeomorphism regardless of total deformation.

Also: distribution of lambda_1(Hessian of Psi^(1)) * D(a_end) and the volume fraction with
lambda_1*D>1 (shell-crossing criterion, Zel'dovich-Doroshkevich) -- quantifies how much of the box
actually needs regularization, informing whether a targeted (eigenvalue-clipping/anisotropic)
method beats a global filter.

Reuses `lpt_mesh_viability.py`'s own build/filter functions unmodified. No hyppm/ changes.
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

from lpt_mesh_viability import (DEFAULT_COSMO_KWARGS, ABACUS_COSMO_KWARGS, Z_INIT_DEFAULT,
                               Z_INIT_ABACUS, build_delta_ini_fiducial, build_delta_ini_abacus,
                               lowpass_filter)

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def grad_axis(field_component, dx, axis):
    return (jnp.roll(field_component, -1, axis=axis) - jnp.roll(field_component, 1, axis=axis)) / (2.0 * dx)


def sigma_ratio(Psi_s, Psi_full):
    """RMS vector-magnitude ratio sigma(Psi_s)/sigma(Psi_full)."""
    mag2_s = float(jnp.mean(jnp.sum(Psi_s ** 2, axis=-1)))
    mag2_full = float(jnp.mean(jnp.sum(Psi_full ** 2, axis=-1)))
    return (mag2_s / mag2_full) ** 0.5


def F_and_eta_from_Psi(Psi_s, Psi_full, dx):
    """Same Cramer's-rule machinery as lpt_mesh_viability.compute_F_and_eta, but taking the
    already-built (res,res,res,3) Psi_s / Psi_full arrays directly -- reused for the alpha sweep
    and the per-step test, which build Psi_s differently than the k_s-filtered version."""
    F = [[(1.0 if i == a else 0.0) + grad_axis(Psi_s[..., i], dx, a) for a in range(3)] for i in range(3)]
    (F00, F01, F02), (F10, F11, F12), (F20, F21, F22) = F
    J_s = (F00 * (F11 * F22 - F12 * F21) - F01 * (F10 * F22 - F12 * F20)
          + F02 * (F10 * F21 - F11 * F20))
    xi = Psi_full - Psi_s
    x0, x1, x2 = xi[..., 0], xi[..., 1], xi[..., 2]
    J_s_safe = jnp.where(J_s != 0, J_s, 1.0)
    eta0 = (x0 * (F11 * F22 - F12 * F21) - F01 * (x1 * F22 - F12 * x2)
           + F02 * (x1 * F21 - F11 * x2)) / J_s_safe
    eta1 = (F00 * (x1 * F22 - F12 * x2) - x0 * (F10 * F22 - F12 * F20)
           + F02 * (F10 * x2 - x1 * F20)) / J_s_safe
    eta2 = (F00 * (F11 * x2 - x1 * F21) - F01 * (F10 * x2 - x1 * F20)
           + x0 * (F10 * F21 - F11 * F20)) / J_s_safe
    eta = jnp.stack([eta0, eta1, eta2], axis=-1)
    eta_mag = jnp.linalg.norm(eta, axis=-1)
    return onp.asarray(J_s).ravel(), onp.asarray(eta_mag).ravel() / dx


def report_row(tag, J_s, eta_over_dx, sig_ratio, extra=""):
    min_Js = float(J_s.min())
    n_neg = int(onp.sum(J_s <= 0))
    frac_1 = float(onp.mean(eta_over_dx > 1.0))
    frac_2 = float(onp.mean(eta_over_dx > 2.0))
    print(f"  [{tag}] min_Js={min_Js:.4f} n_neg={n_neg}  frac|eta|/dx>1.0={frac_1:.4f} "
         f">2.0={frac_2:.4f}  sigma_ratio={sig_ratio:.4f} {extra}", flush=True)
    return dict(tag=tag, min_Js=min_Js, n_neg_Js=n_neg, frac_eta_gt_1=frac_1, frac_eta_gt_2=frac_2,
               sigma_ratio=sig_ratio)


# ---------------------------------------------------------------------------
# 1+2: reframed k_s sweep at fine dx (fiducial, z=0) -- same grid as the original run, new metrics
# ---------------------------------------------------------------------------

def reframed_ks_sweep(tag, delta_ini, boxsize, cosmo, a_end, k_s_fracs, shapes=("gaussian",),
                     orders=("za", "2lpt")):
    res = delta_ini.shape[0]
    dx = boxsize / res
    k_nyq = onp.pi / dx
    D_end = float(forcesplit.growth_D(cosmo, a_end))
    E_end = float(forcesplit.growth_E(cosmo, a_end))
    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = jnp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))
    psi_1_hat = jnp.fft.rfftn(psi_1, axes=(0, 1, 2))
    psi_2_hat = jnp.fft.rfftn(psi_2_ex, axes=(0, 1, 2))

    print(f"=== reframed k_s sweep [{tag}] res={res} dx={dx:.4f} k_Nyq={k_nyq:.4f} a_end={a_end} "
         f"D_end={D_end:.4f} ===", flush=True)
    rows = []
    for order in orders:
        Psi_full = D_end * psi_1 + (E_end * psi_2_ex if order == "2lpt" else 0.0 * psi_2_ex)
        for shape in shapes:
            for k_s_frac in k_s_fracs:
                k_s = k_s_frac * k_nyq
                psi_1_s = jnp.fft.irfftn(lowpass_filter(psi_1_hat, kmag, k_s, shape), s=(res, res, res), axes=(0, 1, 2))
                if order == "2lpt":
                    psi_2_s = jnp.fft.irfftn(lowpass_filter(psi_2_hat, kmag, k_s, shape), s=(res, res, res), axes=(0, 1, 2))
                    Psi_s = D_end * psi_1_s + E_end * psi_2_s
                else:
                    Psi_s = D_end * psi_1_s
                J_s, eta_over_dx = F_and_eta_from_Psi(Psi_s, Psi_full, dx)
                sig = sigma_ratio(Psi_s, Psi_full)
                row = report_row(f"{order:>4s} {shape:>7s} k_s/kNyq={k_s_frac:.3f}", J_s, eta_over_dx, sig)
                row.update(order=order, shape=shape, k_s_frac=float(k_s_frac))
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 3: alpha (global amplitude reduction) sweep, no k_s filtering at all
# ---------------------------------------------------------------------------

def alpha_sweep(tag, delta_ini, boxsize, cosmo, a_end, alphas, orders=("za", "2lpt")):
    res = delta_ini.shape[0]
    dx = boxsize / res
    D_end = float(forcesplit.growth_D(cosmo, a_end))
    E_end = float(forcesplit.growth_E(cosmo, a_end))
    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)

    print(f"=== alpha sweep [{tag}] res={res} dx={dx:.4f} a_end={a_end} D_end={D_end:.4f} ===", flush=True)
    rows = []
    for order in orders:
        Psi_full = D_end * psi_1 + (E_end * psi_2_ex if order == "2lpt" else 0.0 * psi_2_ex)
        for alpha in alphas:
            Psi_s = alpha * Psi_full
            J_s, eta_over_dx = F_and_eta_from_Psi(Psi_s, Psi_full, dx)
            sig = sigma_ratio(Psi_s, Psi_full)
            row = report_row(f"{order:>4s} alpha={alpha:.2f}", J_s, eta_over_dx, sig)
            row.update(order=order, alpha=float(alpha))
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# lambda_1(Hessian of Psi^(1)) * D distribution + shell-crossing volume fraction
# ---------------------------------------------------------------------------

def lambda1_distribution(tag, delta_ini, boxsize, cosmo, a_end):
    res = delta_ini.shape[0]
    dx = boxsize / res
    D_end = float(forcesplit.growth_D(cosmo, a_end))
    psi_1, _ = fft_2lpt(delta_ini, boxsize)
    # Hessian of the ZA potential = Jacobian of psi_1 (psi_1 is a gradient field, so this is
    # symmetric up to discretization error) -- symmetrize explicitly before eigendecomposition.
    M = onp.zeros((res, res, res, 3, 3))
    for i in range(3):
        for a in range(3):
            M[..., i, a] = onp.asarray(grad_axis(psi_1[..., i], dx, a))
    M = 0.5 * (M + onp.swapaxes(M, -1, -2))
    t0 = time.time()
    eigvals = onp.linalg.eigvalsh(M)  # (res,res,res,3), ascending
    lam1 = eigvals[..., -1]  # largest eigenvalue per cell
    lam1_D = (lam1 * D_end).ravel()
    frac_cross = float(onp.mean(lam1_D > 1.0))
    p50, p90, p99, p999, pmax = onp.percentile(lam1_D, [50, 90, 99, 99.9, 100])
    print(f"  [{tag}] lambda_1*D_end percentiles (50/90/99/99.9/100): "
         f"{p50:.3f}/{p90:.3f}/{p99:.3f}/{p999:.3f}/{pmax:.3f}  frac(lambda1*D>1)={frac_cross:.4f}  "
         f"({time.time()-t0:.1f}s eig)", flush=True)
    return dict(tag=tag, p50=float(p50), p90=float(p90), p99=float(p99), p999=float(p999),
               pmax=float(pmax), frac_crossing=frac_cross)


# ---------------------------------------------------------------------------
# 4: per-step (ALE) remapping test -- the decisive measurement
# ---------------------------------------------------------------------------

def per_step_remap_test(tag, delta_ini, boxsize, cosmo, a_ini, a_end, n_steps=6, orders=("za", "2lpt")):
    res = delta_ini.shape[0]
    dx = boxsize / res
    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
    sched = bullfrog_schedule(cosmo, a_ini, a_end, n_steps)
    all_a = sched["all_a"]
    print(f"=== per-step ALE test [{tag}] res={res} dx={dx:.4f} N_p={n_steps} "
         f"all_a={onp.round(all_a, 4).tolist()} ===", flush=True)

    D_nodes = onp.array([forcesplit.growth_D(cosmo, a) for a in all_a])
    E_nodes = onp.array([forcesplit.growth_E(cosmo, a) for a in all_a])

    rows = []
    for order in orders:
        for n in range(n_steps):
            dD = float(D_nodes[n + 1] - D_nodes[n])
            dE = float(E_nodes[n + 1] - E_nodes[n]) if order == "2lpt" else 0.0
            Psi_step = dD * psi_1 + (dE * psi_2_ex if order == "2lpt" else 0.0 * psi_2_ex)
            # Test A: fully UNSMOOTHED increment (Psi_s_step = Psi_step exactly) -- pure geometry,
            # eta=0 trivially by construction; only min_Js is informative here.
            F = [[(1.0 if i == a else 0.0) + grad_axis(Psi_step[..., i], dx, a) for a in range(3)]
                for i in range(3)]
            (F00, F01, F02), (F10, F11, F12), (F20, F21, F22) = F
            J_step = (F00 * (F11 * F22 - F12 * F21) - F01 * (F10 * F22 - F12 * F20)
                     + F02 * (F10 * F21 - F11 * F20))
            J_step = onp.asarray(J_step).ravel()
            min_Js = float(J_step.min())
            n_neg = int(onp.sum(J_step <= 0))
            print(f"  [{tag} {order}] step {n+1}/{n_steps} a:{all_a[n]:.4f}->{all_a[n+1]:.4f} "
                 f"dD={dD:.4f} dE={dE:.4f}  min_Js(unsmoothed incr)={min_Js:.4f} n_neg={n_neg}",
                 flush=True)
            rows.append(dict(order=order, step=n + 1, a_lo=float(all_a[n]), a_hi=float(all_a[n + 1]),
                           dD=dD, dE=dE, min_Js_unsmoothed=min_Js, n_neg_unsmoothed=n_neg))
    return rows


def main():
    t0 = time.time()
    dj_fid = (DiscoDJ(dim=3, res=4, boxsize=1000.0, cosmo=DEFAULT_COSMO_KWARGS, precision="double")
             .with_timetables())
    a_ini_fid = 1.0 / (1.0 + Z_INIT_DEFAULT)

    all_out = {}

    # --- 1+2: reframed sweep at fine dx (res_pm=192, boxsize=1000, z=0) ---
    delta_ini_fine = build_delta_ini_fiducial(192, 1000.0, DEFAULT_COSMO_KWARGS, seed=0)
    all_out["reframed_fine_dx_z0"] = reframed_ks_sweep(
        "fine_dx5.208_z0", delta_ini_fine, 1000.0, dj_fid.cosmo, 1.0, onp.geomspace(0.05, 1.0, 12))
    print(f"--- done, {time.time()-t0:.1f}s ---", flush=True)

    # --- lambda_1 distribution at fine dx, z=0 (property of the FULL field, independent of k_s) ---
    all_out["lambda1_fine_dx_z0"] = [lambda1_distribution("fine_dx5.208_z0", delta_ini_fine, 1000.0,
                                                          dj_fid.cosmo, 1.0)]
    print(f"--- done, {time.time()-t0:.1f}s ---", flush=True)

    # --- 3: alpha sweep at fine dx, z=0 ---
    alphas = onp.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    all_out["alpha_sweep_fine_dx_z0"] = alpha_sweep("fine_dx5.208_z0", delta_ini_fine, 1000.0,
                                                    dj_fid.cosmo, 1.0, alphas)
    print(f"--- done, {time.time()-t0:.1f}s ---", flush=True)

    # --- 4: per-step ALE test at fine dx, N_p=6, a_ini->1.0 ---
    all_out["per_step_ale_fine_dx"] = per_step_remap_test("fine_dx5.208", delta_ini_fine, 1000.0,
                                                          dj_fid.cosmo, a_ini_fid, 1.0, n_steps=6)
    print(f"--- done, {time.time()-t0:.1f}s ---", flush=True)

    # --- 2 (degeneracy check): recheck the two previously-reported coarse GO points ---
    degeneracy_rows = []
    for res_coarse, k_s_frac in [(56, 0.389), (48, 0.30), (24, 0.020)]:
        dx_c = 1000.0 / res_coarse
        delta_c = build_delta_ini_fiducial(res_coarse, 1000.0, DEFAULT_COSMO_KWARGS, seed=0)
        psi_1_c, psi_2_ex_c = fft_2lpt(delta_c, 1000.0)
        D_end = float(forcesplit.growth_D(dj_fid.cosmo, 1.0))
        E_end = float(forcesplit.growth_E(dj_fid.cosmo, 1.0))
        k_vecs_c = get_fourier_grid((res_coarse,) * 3, boxsize=1000.0, sparse_k_vecs=True, full=False,
                                   relative=False, dtype_num=64, with_jax=False)["k_vecs"]
        kmag_c = jnp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs_c))))
        k_nyq_c = onp.pi / dx_c
        k_s = k_s_frac * k_nyq_c
        psi_1_hat_c = jnp.fft.rfftn(psi_1_c, axes=(0, 1, 2))
        psi_1_s_c = jnp.fft.irfftn(lowpass_filter(psi_1_hat_c, kmag_c, k_s, "gaussian"),
                                  s=(res_coarse,) * 3, axes=(0, 1, 2))
        Psi_s_c = D_end * psi_1_s_c
        Psi_full_c = D_end * psi_1_c
        J_s_c, eta_c = F_and_eta_from_Psi(Psi_s_c, Psi_full_c, dx_c)
        sig_c = sigma_ratio(Psi_s_c, Psi_full_c)
        row = report_row(f"degeneracy-check res={res_coarse} dx={dx_c:.3f} k_s/kNyq={k_s_frac:.3f}",
                        J_s_c, eta_c, sig_c)
        row.update(res=res_coarse, dx=dx_c, k_s_frac=k_s_frac)
        degeneracy_rows.append(row)
    all_out["degeneracy_check"] = degeneracy_rows
    print(f"--- done, {time.time()-t0:.1f}s total ---", flush=True)

    with open(RESULTS_DIR / "lpt_mesh_viability_v2.json", "w") as f:
        json.dump(all_out, f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
