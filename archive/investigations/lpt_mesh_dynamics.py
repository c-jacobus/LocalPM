"""SMOOTHED_LPT_MESH.md -- the full per-step-composed dynamical loop, the "single most
consequential open question" named in LPT_MESH_RESULTS.md's own Overall Summary: does the ACTUAL
deformed-mesh machinery (Js/K varying per step, sourced by a per-step-composed, adaptively-smoothed
displacement, solved via the corrected Js-weighted variable-coefficient operator, force gathered
EXACTLY with zero interpolation) work in a real dynamical run, as opposed to each ingredient tested
in isolation?

Honest scope, decided explicitly (not silently): runs 5 of the 6 fiducial BullFrog steps (through
a=0.748), reusing §4.6's own already-validated k_s schedule
[2.0, 0.269, 0.058, 0.058, 0.036] (k_s/k_Nyq per step) which keeps composition-only min_Js safely
positive through step 5 with NO eigenclip needed. Step 6 needs the eigenclip late-time rescue
(§4.9, now fixed and validated) integrated into the dynamics -- a nontrivial follow-on (the
correction-force formula for an eigenclip-warped Psi_s is not simply "acc_2lpt with smoothed
kernels," since eigenclip's own s-parallel/s-perp projection is not a per-step-constant-shift
operation the way plain lowpass composition is) -- NOT attempted here, flagged as the natural next
step, not glossed over.

Per-step "particles" are literally the Lagrangian grid cells q (mesh-shaped (res,res,res,3)
throughout -- no separate flat particle set, matching the design's own "no interpolation" premise).
Reuses, unmodified: `lpt_mesh_operator.build_Js_K`/`apply_operator`/`solve_cg` (Phase 1, M1-gated
exact-symmetric operator), the V1 offset-CIC deposit convention (Phase 2, D1-gated exact mass
conservation), `forcesplit.acc_2lpt`/`psi_2lpt` (Phase 3, already validated to reproduce production
to noise level when unsmoothed), and BullFrog's own (alpha,beta,ddrift1,ddrift2) schedule (reused
on the residual variable `xi`, exactly as Phase 3's arm2 already validated).

Per-step-constant-shift argument for why `acc_2lpt` with THIS STEP's OWN smoothed kernels is the
correct correction force (derived, not assumed): within step n, the cumulative smoothed field is
`Psi_s_cum(a) = [Psi_s_cum(a_n) - D_n*psi1_s_n - E_n*psi2_s_n] + D(a)*psi1_s_n + E(a)*psi2_s_n` --
a standard 2-term LPT trajectory in (D(a),E(a)) built from THIS STEP's smoothed kernels, PLUS an
additive time-constant carried in from previous steps. A time-constant shift has zero acceleration,
so `Psi_s_cum`'s own kinematic acceleration within step n is exactly
`acc_2lpt(D_mid, E_mid, psi1_s_n_kernels, psi2_s_n_kernels)`, unchanged in form from Phase 3's own
already-validated formula, just with smoothed (not raw) kernels.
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
from discodj.core.scatter_and_gather import scatter as discodj_scatter, gather as discodj_gather

from hyppm import forcesplit
from hyppm.driver import bullfrog_schedule, run_no_split
from hyppm.ic.local_2lpt import fft_2lpt

from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial, lowpass_filter
from lpt_mesh_operator import build_Js_K, solve_cg

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 192
BOXSIZE = 1000.0
DX = BOXSIZE / RES
N_P = 6
N_STEPS_RUN = 5  # per §4.6/§4.9: composition alone is valid through step 5; step 6 needs eigenclip
                 # integrated into the dynamics, not attempted here.
K_S_FRACS_ACCEPTED = [2.0, 0.26867986651978004, 0.05788532249433504, 0.05788532249433504,
                     0.03609443533654341]
CS = 1.0
K_SPLIT_HINT = 2 * onp.pi / BOXSIZE * 2


def grad_axis(field_component, dx, axis):
    return (jnp.roll(field_component, -1, axis=axis) - jnp.roll(field_component, 1, axis=axis)) / (2.0 * dx)


def build_Finv(Psi_s, dx):
    """Same Cramer's-rule construction as `build_Js_K`, but also returning F^-1 (needed for the
    design's own exact force-gather formula, sec 3.3: F^i(q) = -(F^-1)^a_i d_a(phi)|_q)."""
    F = [[(1.0 if i == a else 0.0) + grad_axis(Psi_s[..., i], dx, a) for a in range(3)] for i in range(3)]
    (F00, F01, F02), (F10, F11, F12), (F20, F21, F22) = F
    Js = (F00 * (F11 * F22 - F12 * F21) - F01 * (F10 * F22 - F12 * F20)
         + F02 * (F10 * F21 - F11 * F20))
    Js_safe = jnp.where(Js != 0, Js, 1.0)
    adjT = [
        [F11 * F22 - F12 * F21, -(F01 * F22 - F02 * F21), F01 * F12 - F02 * F11],
        [-(F10 * F22 - F12 * F20), F00 * F22 - F02 * F20, -(F00 * F12 - F02 * F10)],
        [F10 * F21 - F11 * F20, -(F00 * F21 - F01 * F20), F00 * F11 - F01 * F10],
    ]
    Finv = jnp.stack([jnp.stack([adjT[a][i] / Js_safe for i in range(3)], axis=-1) for a in range(3)], axis=-2)
    return Js, Finv


def build_q_grid(res, boxsize):
    dx = boxsize / res
    idx = onp.arange(res) * dx
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    return jnp.asarray(onp.stack([qx, qy, qz], axis=-1))


def run_arm3_mesh_bullfrog(cosmo, q_grid, psi_1, psi_2_ex, n_steps_run, k_s_fracs, track_diag=True,
                           eigenclip_step=None, eigenclip_floor=-0.55, gather_at_offset=False,
                           zero_residual_force=False):
    """The new synthesis: mesh-frame Js*K CG solve + V1 deposit + exact gather, per BullFrog step,
    on top of a per-step-composed adaptively-smoothed Psi_s_cum.

    eigenclip_step (0-based step index, or None): if set, applies eigenclip_project (sec 4.9,
    validated) to `Psi_s_mid` BEFORE building Js/Finv at that ONE step -- a deliberately NARROW,
    explicit engineering choice: the clip regularizes ONLY the coordinate map used for the field
    solve (Js, K, Finv, eta, deposit) at that step, keeping it well-defined when composition alone
    cannot (§4.6's own step-6 failure). The correction force `A_corr` at that step still uses the
    NAIVE (unclipped) `acc_2lpt` with that step's own smoothed kernels, exactly as every other step
    -- deliberately NOT re-deriving a "clipped-trajectory" analytic acceleration (a real, harder,
    separate derivation problem, see LPT_MESH_RESULTS.md §8's own next-steps item 3). The resulting
    small physical inconsistency (field-solve geometry vs. correction-force's implicit trajectory)
    is bounded by the clip's own size, already measured (§4.9) to be small (~1.4-1.5% RMS field
    change, <1% of cells touched at reasonable floors) -- an honest, explicit approximation, not a
    hidden one.

    gather_at_offset (bool, default False -- the pre-existing behavior, kept for regression
    comparison): per direct user critique of §8/§9, the design brief's own sec 3.3 formula
    `F^i(q) = -(F^-1)^a_i d_a(phi)|_q` reads the potential gradient AT NODE q, but the particle
    this force is meant to act on is actually AT `s = q+eta` -- by step 5, `max|eta|/dx` reaches
    ~3.2 (§4.6), so the force is being read up to 3 cells away from the particle's own true
    position. The fix, exactly as the critique specifies: gather `d_a(phi)` (each Cartesian
    component, still computed via the same on-grid central difference as before -- only the READ-
    OUT location changes) at `s_pos` using `discodj.gather(..., worder=2)`, the SAME CIC kernel/
    weights the V1 deposit used to scatter mass onto the mesh at that exact position -- i.e. the
    gather becomes the adjoint of the deposit, not an independent, unpaired local read. This is
    also the critique's proposed explanation for the momentum residual (`~1e-4`, §8): a scatter/
    gather pair that isn't mutually adjoint is exactly the mechanism this project already flagged
    once before (the parked staggered-gradient force) as a real, non-machine-precision source of
    non-conservation."""
    res = q_grid.shape[0]
    n_part = res ** 3
    schedule = bullfrog_schedule(cosmo, 1.0 / (1.0 + Z_INIT_DEFAULT), 1.0, N_P)
    all_a = schedule["all_a"]
    all_D = schedule["all_D"]
    k_nyq = onp.pi / DX

    k_vecs = get_fourier_grid((res,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = jnp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))
    psi_1_hat = jnp.fft.rfftn(psi_1, axes=(0, 1, 2))
    psi_2_hat = jnp.fft.rfftn(psi_2_ex, axes=(0, 1, 2))

    xi = jnp.zeros_like(q_grid)
    pi_xi = jnp.zeros_like(q_grid)
    # cumulative smoothed field AT a_n (start of step n). MUST start at the standard 2LPT initial
    # condition (D_ini*psi_1 + E_ini*psi_2_ex, UNSMOOTHED -- matching arm1/arm2's own x0=q+psi_2lpt
    # convention), NOT zero: a real bug found and fixed here -- initializing to zero silently
    # dropped the true (small but nonzero) a_ini displacement, producing a flat, k-independent
    # ~47% power deficit already visible after just 1 step (the telltale signature of a missing
    # additive constant/initial condition, not a k-dependent smoothing or deposit-aliasing effect
    # -- both of which were directly tested and ruled out first: CG tightened 1000x with no change,
    # worder=2->4 deposit stencil with no change).
    D_ini = float(all_D[0]); a_ini = float(all_a[0])
    E_ini = float(forcesplit.growth_E(cosmo, a_ini))
    Psi_s_cum_start = D_ini * psi_1 + E_ini * psi_2_ex

    diag = []
    for n in range(n_steps_run):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_n = float(all_D[n]); a_n = float(all_a[n])
        E_n = float(forcesplit.growth_E(cosmo, a_n))
        D_mid = float(0.5 * (all_D[n] + all_D[n + 1]))
        a_mid = float(forcesplit.a_of_D(cosmo, D_mid))
        E_mid = float(forcesplit.growth_E(cosmo, a_mid))

        k_s = k_s_fracs[n] * k_nyq
        psi_1_s_n = jnp.fft.irfftn(lowpass_filter(psi_1_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))
        psi_2_s_n = jnp.fft.irfftn(lowpass_filter(psi_2_hat, kmag, k_s, "gaussian"), s=(res, res, res), axes=(0, 1, 2))

        # within-step trajectory piece (this step's own constant-of-integration + THIS step's
        # smoothed-kernel 2-term LPT form) evaluated at the BullFrog midpoint.
        Psi_s_mid = (Psi_s_cum_start + (D_mid - D_n) * psi_1_s_n + (E_mid - E_n) * psi_2_s_n)

        Psi_s_mid_for_mesh = Psi_s_mid
        n_clipped_this_step = 0
        if eigenclip_step is not None and n == eigenclip_step:
            from lpt_mesh_eigenclip import eigenclip_project
            Psi_s_mid_for_mesh, n_clipped_this_step = eigenclip_project(
                Psi_s_mid, DX, BOXSIZE, eigenclip_floor)

        Js, Finv = build_Finv(Psi_s_mid_for_mesh, DX)

        xi_mid = xi + ddrift1_n * pi_xi
        # eta = F^-1 @ xi_mid (design sec 3.2) -- Finv[a,i] convention matches build_Finv's own
        # `adjT[a][i]/Js` layout, i.e. eta^a = sum_i Finv[...,a,i] * xi_mid^i.
        eta = jnp.einsum("...ai,...i->...a", Finv, xi_mid)
        s_pos = jnp.mod((q_grid + eta).reshape(-1, 3), BOXSIZE)

        mesh0 = jnp.zeros((res, res, res), dtype=jnp.float64)
        raw_mass = discodj_scatter(mesh0, s_pos, n_part, res, BOXSIZE, dtype_num=64,
                                   weight=jnp.ones((n_part, 1)), worder=2)
        # raw_mass (V1, D1-gated exact mass conservation) is a direct proxy for 1/J_eta -- the
        # Jacobian of q->s=q+eta ALONE, not the total map q->x. Design sec 3.2: Js*delta =
        # 1/J_eta - Js, so source = raw_mass - Js (NOT Js*(raw_mass-1), a real bug found and fixed
        # here: at eta=0 the wrong formula gives Js*(1-1)=0 identically, silently suppressing a
        # real, nonzero source that should exist purely from Js's own spatial variation -- caught
        # by cross-checking against M2 v2's own already-validated eta=0 special case, source=1-Js).
        source = raw_mass - Js
        source = source - jnp.mean(source)  # CG null-space fix (M2's own already-diagnosed bug)
        # K^ab = sum_i Finv[...,a,i] * Finv[...,b,i] (Finv @ Finv^T), same convention as build_Js_K.
        K = jnp.stack([jnp.stack(
            [jnp.sum(Finv[..., a, :] * Finv[..., b, :], axis=-1) for b in range(3)], axis=-1)
            for a in range(3)], axis=-2)
        phi, cg_info = solve_cg(Js, K, DX, source, tol=1e-12, maxiter=8000)
        if track_diag:
            from lpt_mesh_operator import apply_operator
            resid = float(jnp.linalg.norm(apply_operator(phi, Js, K, DX) - source) / jnp.linalg.norm(source))
            print(f"    [CG residual check] step {n}: ||L(phi)-source||/||source|| = {resid:.3e}", flush=True)

        # Force gather (design sec 3.3): F^i(q) = -(F^-1)^a_i d_a(phi)|_q.
        # dphi_a itself is still a plain on-grid central difference (no change to how the gradient
        # ITSELF is computed) -- only where it is READ from changes.
        dphi_components = [grad_axis(phi, DX, a) for a in range(3)]
        if gather_at_offset:
            # per critique: read each gradient component at s=q+eta (where the particle actually
            # is), via the SAME worder=2 CIC kernel the V1 deposit used to write mass there -- the
            # gather becomes the deposit's adjoint, not an independent, mismatched local read.
            dphi_gathered = jnp.stack([
                discodj_gather(dphi_components[a], s_pos, n_part_tot=n_part, res=res,
                              boxsize=BOXSIZE, dtype_num=64, worder=2)
                for a in range(3)], axis=-1)
            dphi = dphi_gathered.reshape(res, res, res, 3)
        else:
            dphi = jnp.stack(dphi_components, axis=-1)
        A_mesh = -jnp.einsum("...ai,...a->...i", Finv, dphi)

        A_corr = forcesplit.acc_2lpt(D_mid, E_mid, psi_1_s_n, psi_2_s_n)
        A_res = A_mesh - A_corr

        if track_diag:
            rms_res = float(jnp.sqrt(jnp.mean(A_res ** 2)))
            rms_corr = float(jnp.sqrt(jnp.mean(A_corr ** 2)))
            # CLAUDE.md standing rule: "any new force computation should be checked with
            # assert_momentum_conserved before being trusted dynamically" -- applied here to the
            # ACTUAL applied force A_res (mean over all res^3 grid points / RMS).
            mean_Ares = jnp.mean(A_res.reshape(-1, 3), axis=0)
            mom_ratio = float(jnp.linalg.norm(mean_Ares) / (rms_res + 1e-300))
            # Per direct critique: does A_corr (kinematic accel. of the smoothed trajectory) cancel
            # A_mesh's own smoothed-scale content, as the COLA construction requires? Cross-correlate
            # the two force fields component-wise via FFT (shell-averaged, low-k only) -- near -1
            # means they're properly cancelling (leaving a small, intended residual); anything else
            # flags a double-count or a missing piece.
            fA_corr = jnp.fft.rfftn(A_corr, axes=(0, 1, 2))
            fA_mesh = jnp.fft.rfftn(A_mesh, axes=(0, 1, 2))
            cross = jnp.sum((fA_corr * jnp.conj(fA_mesh)).real)
            p_corr = jnp.sum(jnp.abs(fA_corr) ** 2)
            p_mesh = jnp.sum(jnp.abs(fA_mesh) ** 2)
            corr_coef = float(cross / (jnp.sqrt(p_corr * p_mesh) + 1e-300))
            diag.append(dict(step=n, a_mid=a_mid, cg_info=(int(cg_info) if cg_info is not None else None),
                            Js_min=float(Js.min()), Js_max=float(Js.max()),
                            n_clipped=int(n_clipped_this_step),
                            momentum_ratio=mom_ratio,
                            rms_A_mesh=float(jnp.sqrt(jnp.mean(A_mesh ** 2))),
                            rms_A_residual=rms_res, rms_A_correction=rms_corr,
                            ratio=rms_res / rms_corr if rms_corr > 0 else float("nan"),
                            corr_Acorr_Amesh=corr_coef))

        # Per direct critique: does the residual channel (A_res) contribute anything to the FINAL
        # field's amplitude at all, or is the deficit set entirely by the smoothed trajectory's own
        # sigma_ratio? zero_residual_force forces the APPLIED force to zero (xi/pi_xi then stay
        # EXACTLY zero throughout, since they start at zero and are never forced) while still
        # computing A_mesh/A_corr above for the same diagnostics -- a direct, decisive ablation.
        A_res_applied = jnp.zeros_like(A_res) if zero_residual_force else A_res
        pi_xi1 = alpha_n * pi_xi + beta_n * A_res_applied
        xi1 = xi_mid + ddrift2_n * pi_xi1
        xi, pi_xi = xi1, pi_xi1

        # roll the cumulative smoothed field forward to a_{n+1} for the next step.
        D_np1 = float(all_D[n + 1]); a_np1 = float(all_a[n + 1])
        E_np1 = float(forcesplit.growth_E(cosmo, a_np1))
        Psi_s_cum_start = Psi_s_cum_start + (D_np1 - D_n) * psi_1_s_n + (E_np1 - E_n) * psi_2_s_n

    x_final = jnp.mod((q_grid + Psi_s_cum_start + xi).reshape(-1, 3), BOXSIZE)
    return dict(pos=x_final, diag=diag, a_final=float(all_a[n_steps_run]),
               Psi_s_cum_final=onp.asarray(Psi_s_cum_start))


def kbinned_1mr_Pratio(a, b, boxsize, n_bins=8, kmax=0.1):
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
    return discodj_scatter(mesh0, pos, pos.shape[0], res, boxsize, dtype_num=64, worder=2)


def main():
    t0 = time.time()
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(RES, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=0)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    q_grid = build_q_grid(RES, BOXSIZE)
    print(f"IC built, {time.time()-t0:.1f}s", flush=True)

    print(f"\n=== arm3: mesh-frame Js*K CG solve + V1 deposit + exact gather, {N_STEPS_RUN} steps ===", flush=True)
    t1 = time.time()
    out3 = run_arm3_mesh_bullfrog(dj_cosmo.cosmo, q_grid, psi_1, psi_2_ex, N_STEPS_RUN, K_S_FRACS_ACCEPTED)
    print(f"  done, {time.time()-t1:.1f}s, a_final={out3['a_final']:.4f}", flush=True)
    for d in out3["diag"]:
        print(f"    step {d['step']} a_mid={d['a_mid']:.4f} cg_info={d['cg_info']} "
             f"Js=[{d['Js_min']:.3f},{d['Js_max']:.3f}] rms(A_mesh)={d['rms_A_mesh']:.4e} "
             f"rms(A_res)={d['rms_A_residual']:.4e} rms(A_corr)={d['rms_A_correction']:.4e} "
             f"ratio={d['ratio']:.4e} momentum_ratio={d['momentum_ratio']:.3e}", flush=True)

    a_end_match = out3["a_final"]
    print(f"\n=== reference (arm1, production run_no_split, a_end={a_end_match:.4f} to match) ===", flush=True)
    t1 = time.time()
    gpi_flat = psi_1.reshape(-1, 3); ginv_flat = psi_2_ex.reshape(-1, 3)
    q_flat = q_grid.reshape(-1, 3)
    out1 = run_no_split(dj_cosmo.cosmo, q_flat, gpi_flat, ginv_flat, BOXSIZE, RES,
                       1.0 / (1.0 + Z_INIT_DEFAULT), a_end_match, N_STEPS_RUN, cs=CS,
                       k_split_hint=K_SPLIT_HINT, check_momentum=False)
    print(f"  done, {time.time()-t1:.1f}s", flush=True)

    delta1 = onp.asarray(deposit_delta(out1["pos"].reshape(-1, 3), RES, BOXSIZE))
    delta3 = onp.asarray(deposit_delta(out3["pos"], RES, BOXSIZE))
    rows = kbinned_1mr_Pratio(delta3, delta1, BOXSIZE, n_bins=8, kmax=0.1)
    max_1mr = max(r["one_minus_r"] for r in rows)
    max_Pdev = max(abs(r["P_ratio"] - 1) for r in rows)
    print(f"\narm3 vs arm1 (production Eulerian, SAME a_end/N_steps), k<0.1: "
         f"max(1-r)={max_1mr:.4e} max|P_ratio-1|={max_Pdev:.4e}", flush=True)

    out = dict(a_final=a_end_match, diag=out3["diag"], rows=rows, max_1mr=max_1mr, max_Pdev=max_Pdev)
    with open(RESULTS_DIR / "lpt_mesh_dynamics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
