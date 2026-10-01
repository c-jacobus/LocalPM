"""SMOOTHED_LPT_MESH.md Phase 3 -- the frame/integrator interaction. Per the design brief's own
sec 7: "needs no mesh work at all... worth running regardless of Phase 0's outcome." Implements
the COLA change of variables in the EXISTING Eulerian code: same static Eulerian mesh, same force
solve (hyperbolic.step via driver.field_subcycle, exactly as `driver.run_no_split` already uses),
same everything -- only the INTEGRATION VARIABLE changes from the true position `x` to the
residual `xi = x - X_s(q,D)`, with the correction force of sec 3.4 added.

Key derisking finding (this session): the correction force `-(D1''+H D1')*psi_1 -
(D2''+H D2')*psi_2_ex` the brief calls for is ALREADY implemented and validated in this codebase
-- it is EXACTLY `forcesplit.acc_2lpt(D, E, grad_phi_ini, grad_inv_mu2)`, not a new derivation.
This is not a coincidence: the Zel'dovich/2LPT trajectory is CONSTRUCTED to satisfy its own
perturbative equation of motion exactly (`Psi^(1)'' + H Psi^(1)' = -grad(phi_1)`, `Psi^(2)'' +
H Psi^(2)' = -grad(phi_2)`), so the trajectory's own kinematic acceleration IS the analytic
gravitational force from the LPT-predicted density -- which is precisely what `acc_2lpt` already
computes (Rampf, List & Hahn 2025 Eq 3.13, `forcesplit.py`'s own docstring). Reusing it here is not
an approximation; it is the same identity `forcesplit.py` was already built from.

Arm 1 (Eulerian + BullFrog, current production): `driver.run_no_split`, unmodified.
Arm 2 (LPT frame + BullFrog): implemented below, reusing BullFrog's own (alpha, beta, ddrift1,
    ddrift2) schedule UNCHANGED (same coefficients used for `x`, now applied to `xi`) -- per the
    brief's own explicit permission ("only worth [re-deriving] if the measurement demands it"),
    this is deliberately NOT re-derived from scratch; whether reusing the x-derived coefficients
    on xi's own EOM actually works is exactly the empirical question this test answers.
Arm 3 (LPT frame + plain KDK): NOT ATTEMPTED this session -- flagged honestly, not silently
    skipped. A genuinely "untuned" leapfrog needs its own from-scratch derivation of the D-time
    Jacobian factors BullFrog's own alpha/beta/ddrift coefficients already absorb (or a parallel
    eta-time leapfrog using the standard comoving-momentum trick); either is a real, nontrivial
    derivation this session's remaining time did not allow doing carefully enough to trust.
"""
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter
from discodj.core.grids import get_fourier_grid

from hyppm import forcesplit, hyperbolic, kernelsplit
from hyppm.driver import (bullfrog_schedule, subcycle_counts, field_subcycle, fft_poisson_solve,
                          run_no_split)
from hyppm.ic.local_2lpt import fft_2lpt

from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, ABACUS_COSMO_KWARGS, Z_INIT_DEFAULT, Z_INIT_ABACUS
from lpt_mesh_viability import build_delta_ini_fiducial, build_delta_ini_abacus
from discodj import DiscoDJ

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 64
BOXSIZE = 1000.0
A_INI = 1.0 / (1.0 + Z_INIT_DEFAULT)
A_END = 1.0
CS = 1.0
K_SPLIT_HINT = 2 * onp.pi / BOXSIZE * 2  # 2*k_F, matches run_no_split's own established convention


def build_q_grid(res, boxsize):
    dx = boxsize / res
    idx = onp.arange(res) * dx
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    return jnp.asarray(onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3))


def build_ic_fiducial(seed=0):
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(RES, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=seed)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    q = build_q_grid(RES, BOXSIZE)
    gpi = psi_1.reshape(-1, 3)
    ginv = psi_2_ex.reshape(-1, 3)
    return dj_cosmo.cosmo, q, gpi, ginv


def run_arm1_eulerian_bullfrog(cosmo, q, gpi, ginv, n_p):
    return run_no_split(cosmo, q, gpi, ginv, BOXSIZE, RES, A_INI, A_END, n_p, cs=CS,
                        k_split_hint=K_SPLIT_HINT, check_momentum=False)


def run_arm2_lpt_bullfrog(cosmo, q, gpi, ginv, n_p, track_diag=True):
    """LPT frame + BullFrog's own (x-derived) KDK coefficients, applied to xi = x - X_s(q,D)."""
    dx = BOXSIZE / RES
    tau = hyperbolic.critical_damping(CS, K_SPLIT_HINT)
    schedule = bullfrog_schedule(cosmo, A_INI, A_END, n_p)
    m_n, deta_n = subcycle_counts(cosmo, schedule["all_a"], dx, CS)
    n_part = q.shape[0]
    shape = (RES,) * 3

    # xi=0, pi_xi=0 EXACTLY at a_ini: x(a_ini)=X_s(a_ini) and pi(a_ini)=dX_s/dD(a_ini) by
    # construction of the 2LPT initial condition (verified, not assumed -- both are literally the
    # same formula, `psi_2lpt`/its own D,E coefficients, at a_ini).
    xi = jnp.zeros_like(q)
    pi_xi = jnp.zeros_like(q)

    D_ini = float(forcesplit.growth_D(cosmo, A_INI))
    E_ini = float(forcesplit.growth_E(cosmo, A_INI))
    x0 = q + forcesplit.psi_2lpt(D_ini, E_ini, gpi, ginv)
    mesh0 = jnp.zeros(shape, dtype=jnp.float64)
    delta0 = scatter(mesh0, x0, n_part, RES, BOXSIZE, dtype_num=64, worder=2)
    phi = fft_poisson_solve(delta0, BOXSIZE)
    phi_prev = phi

    diag = []
    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = float(0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1]))
        E_mid = float(forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid)))

        xi_mid = xi + ddrift1_n * pi_xi
        X_s_mid = forcesplit.psi_2lpt(D_mid, E_mid, gpi, ginv)
        x_mid = q + X_s_mid + xi_mid

        mesh0 = jnp.zeros(shape, dtype=jnp.float64)
        delta_actual = scatter(mesh0, x_mid, n_part, RES, BOXSIZE, dtype_num=64, worder=2)
        phi, phi_prev = field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n], CS, tau, m_n[n])

        A_true = kernelsplit.short_range_acceleration(phi, x_mid, dx, BOXSIZE, RES, dtype_num=64, worder=2)
        A_corr = forcesplit.acc_2lpt(D_mid, E_mid, gpi, ginv)
        A_res = A_true - A_corr

        if track_diag:
            rms_res = float(jnp.sqrt(jnp.mean(A_res ** 2)))
            rms_corr = float(jnp.sqrt(jnp.mean(A_corr ** 2)))
            diag.append(dict(step=n, a_mid=float(forcesplit.a_of_D(cosmo, D_mid)),
                            rms_A_residual=rms_res, rms_A_correction=rms_corr,
                            ratio=rms_res / rms_corr if rms_corr > 0 else float("nan")))

        pi_xi1 = alpha_n * pi_xi + beta_n * A_res
        xi1 = xi_mid + ddrift2_n * pi_xi1
        xi, pi_xi = xi1, pi_xi1

    D_end = float(schedule["all_D"][-1])
    E_end = float(forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_end)))
    x_final = q + forcesplit.psi_2lpt(D_end, E_end, gpi, ginv) + xi
    return dict(pos=x_final.reshape(-1, 3), diag=diag)


def kbinned_1mr_Pratio(a, b, boxsize, n_bins=10, kmax=0.1):
    res = a.shape[0]
    fa = jnp.fft.rfftn(a); fb = jnp.fft.rfftn(b)
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))
    fa, fb = onp.asarray(fa), onp.asarray(fb)
    Paa = (fa * onp.conj(fa)).real; Pbb = (fb * onp.conj(fb)).real; Pab = (fa * onp.conj(fb)).real
    kmag_flat = kmag.ravel(); Paa_f, Pbb_f, Pab_f = Paa.ravel(), Pbb.ravel(), Pab.ravel()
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


def deposit_delta(pos, res, boxsize):
    mesh0 = jnp.zeros((res,) * 3, dtype=jnp.float64)
    return scatter(mesh0, pos, pos.shape[0], res, boxsize, dtype_num=64, worder=2)


def main():
    t0 = time.time()
    cosmo, q, gpi, ginv = build_ic_fiducial(seed=0)
    print(f"IC built, {time.time()-t0:.1f}s", flush=True)

    n_p_list = [4, 6, 10]
    n_p_ref = 32

    print(f"=== reference (arm 1, N_p={n_p_ref}) ===", flush=True)
    t1 = time.time()
    out_ref = run_arm1_eulerian_bullfrog(cosmo, q, gpi, ginv, n_p_ref)
    delta_ref = onp.asarray(deposit_delta(out_ref["pos"].reshape(-1, 3), RES, BOXSIZE))
    print(f"  done, {time.time()-t1:.1f}s", flush=True)

    results = {"n_p_ref": n_p_ref, "arms": {}}
    for n_p in n_p_list:
        print(f"\n=== N_p={n_p} ===", flush=True)
        t1 = time.time()
        out1 = run_arm1_eulerian_bullfrog(cosmo, q, gpi, ginv, n_p)
        delta1 = onp.asarray(deposit_delta(out1["pos"].reshape(-1, 3), RES, BOXSIZE))
        print(f"  arm1 (Eulerian+BullFrog): {time.time()-t1:.1f}s", flush=True)

        t1 = time.time()
        out2 = run_arm2_lpt_bullfrog(cosmo, q, gpi, ginv, n_p, track_diag=True)
        delta2 = onp.asarray(deposit_delta(out2["pos"], RES, BOXSIZE))
        print(f"  arm2 (LPT+BullFrog): {time.time()-t1:.1f}s", flush=True)
        for d in out2["diag"][:2] + out2["diag"][-2:]:
            print(f"    step {d['step']} a_mid={d['a_mid']:.4f}: rms(A_residual)={d['rms_A_residual']:.4e} "
                 f"rms(A_correction)={d['rms_A_correction']:.4e} ratio={d['ratio']:.4e}", flush=True)

        rows1 = kbinned_1mr_Pratio(delta1, delta_ref, BOXSIZE, n_bins=8, kmax=0.1)
        rows2 = kbinned_1mr_Pratio(delta2, delta_ref, BOXSIZE, n_bins=8, kmax=0.1)
        max1_1mr = max(r["one_minus_r"] for r in rows1); max1_P = max(abs(r["P_ratio"] - 1) for r in rows1)
        max2_1mr = max(r["one_minus_r"] for r in rows2); max2_P = max(abs(r["P_ratio"] - 1) for r in rows2)
        print(f"  vs N_p={n_p_ref} reference, k<0.1: arm1 max(1-r)={max1_1mr:.4e} max|P_ratio-1|={max1_P:.4e}  |  "
             f"arm2 max(1-r)={max2_1mr:.4e} max|P_ratio-1|={max2_P:.4e}", flush=True)

        results["arms"][str(n_p)] = dict(
            arm1=dict(rows=rows1, max_1mr=max1_1mr, max_Pdev=max1_P),
            arm2=dict(rows=rows2, max_1mr=max2_1mr, max_Pdev=max2_P, diag=out2["diag"]),
        )

    with open(RESULTS_DIR / "lpt_frame_integrator_test.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
