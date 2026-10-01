"""HEFT_FORWARD_MODEL.md Phase H4 sec 6.2 -- the 2x2 experiment (H4a/b/c1/c2/d). Per the doc's own
framing, this is "the cheapest high-information experiment in the whole program" and should run
BEFORE the fuller mu-wedge/multipole analysis (sec 6.4) -- scoped here to that core question
("is it positions or velocities") at ONE representative Lambda (0.75*k_Nyq,part) and the actual
redshift-space acceptance-gate k_fit (0.4 h/Mpc), halo_number target (primary), reusing every
field already computed by heft_forward_run.py/heft_h6_velocity_budget.py -- no new dynamics runs.

**Corrected per an explicit domain-expert critique of the first version (kept in git history):
BOTH the position AND velocity sources are now collapsed to their own halo's COM value
(`heft_operators.collapse_psi_to_halo_com`/`collapse_velocity_to_halo_mean`) before advection, for
the SAME reason `heft_h3_fit.py`'s own correction 3 gives.** The first version fed raw per-
particle Psi/v into the operator advection while the halo TARGET was already COM-only -- an
asymmetry that let a velocity source's own INTRA-HALO DISPERSION CONTENT (not its accuracy)
drive `alpha`: sorting the first version's own 5 rows by dispersion content (Zel'dovich=none <
Hyppm=partial < Quijote=full) reproduced their `alpha` ordering almost exactly, the signature of
a Fingers-of-God-type target/operator mismatch, not a real "velocity is the binding constraint"
physics result. Collapsing both sides the same way removes this confound; only THEN does H4's own
"is it positions or velocities" question and the H4b-vs-H4d differentiator comparison mean what
the design doc intends.

Psi_s(q) = Psi(q) + (v_z(q)/(a*H(a))) * z_hat, LOS fixed along the box z-axis (sec 6.1) -- applied
AFTER collapsing both Psi and v to their own halo's COM value.
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
from collapse_roc import build_fof_catalog
from heft_h3_fit import (build_delta_L, build_halo_target, metrics_for_kfit, N_MIN)

LAM_FRAC = 0.75
K_FIT = 0.4  # sec 6.4's own redshift-space acceptance-gate k_fit


def build_psi_s(psi, v, cosmo):
    """Psi_s = Psi + (v_z/(a*H(a))) * z_hat, at a=A_END=1 (z=0). v in km/s, physical peculiar."""
    aH = hc.A_END * 100.0 * float(cosmo.E(hc.A_END))  # km/s, numeric Mpc/h+km/s convention
    psi_s = psi.copy()
    psi_s[..., 2] = psi_s[..., 2] + v[..., 2] / aH
    return psi_s


def main():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    cosmo = hc.build_cosmo()
    group_id = build_fof_catalog()

    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    psi_hyppm = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_quijote = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)

    pi_final = onp.load(hc.CACHE_DIR / f"pi_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    v_hyppm = hc.pi_to_velocity(pi_final.reshape(res, res, res, 3), hc.A_END, cosmo)
    v_quijote = onp.load(hc.QUIJOTE_DIR / "vel_z0.0.npy").astype(onp.float64)

    gp_grid = hc.load_gp_grid().astype(onp.float64)
    v_za = hc.pi_to_velocity(gp_grid, hc.A_END, cosmo)  # H4d: Zel'dovich-order velocity (exact
                                                        # linear-theory pi=grad_phi_ini_grid),
                                                        # the baseline the snapshot-only HEFT-RSD
                                                        # literature is forced to fall back on

    print("CHEFT collapse: replacing halo-member Psi/v with their own halo's COM value "
         "before advection (both target and operator sides now consistent)", flush=True)
    psi_hyppm_c = ops.collapse_psi_to_halo_com(psi_hyppm, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_quijote_c = ops.collapse_psi_to_halo_com(psi_quijote, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    v_hyppm_c = ops.collapse_velocity_to_halo_mean(v_hyppm, group_id, n_min=N_MIN)
    v_quijote_c = ops.collapse_velocity_to_halo_mean(v_quijote, group_id, n_min=N_MIN)
    v_za_c = ops.collapse_velocity_to_halo_mean(v_za, group_id, n_min=N_MIN)

    rows_def = {
        "H4a_floor": (psi_quijote_c, v_quijote_c),
        "H4b_model": (psi_hyppm_c, v_hyppm_c),
        "H4c1_hyppmPos_quijoteVel": (psi_hyppm_c, v_quijote_c),
        "H4c2_quijotePos_hyppmVel": (psi_quijote_c, v_hyppm_c),
        "H4d_quijotePos_zaVel": (psi_quijote_c, v_za_c),
    }

    delta_L = build_delta_L()
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    n_part = res ** 3
    rho_bar_val = n_part / res ** 3
    batch_size = n_part // 4

    def to_contrast_and_meansub(mesh):
        field = mesh / rho_bar_val
        return field - field.mean()

    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)

    results = {}
    for name, (psi, v) in rows_def.items():
        psi_s = build_psi_s(psi, v, cosmo)
        op_advected = ops.advect_operators(op_fields, psi_s, q_grid, hc.BOXSIZE, res,
                                           worder=hc.WORDER, batch_size=batch_size)
        d_i_k = {n: onp.fft.rfftn(to_contrast_and_meansub(op_advected[n]))
                 for n in ops.OPERATOR_NAMES}

        delta_t, n_bar = build_halo_target(group_id, q_grid, psi_s, n_min=N_MIN,
                                           mass_weighted=False)
        d_t_k = onp.fft.rfftn(delta_t - delta_t.mean())

        m = metrics_for_kfit(d_i_k, d_t_k, kmag, hc.BOXSIZE, res, K_FIT, n_bar)
        results[name] = m
        print(f"{name:>28}: non_white={m['non_whiteness']:.4f}  alpha={m['alpha']:.4f}  "
             f"(alpha/shot={m['alpha_over_shot_noise']:.1f}x)  "
             f"max|P_ratio-1|={m['max_P_ratio_dev']}  max(1-r)={m['max_1_minus_r']:.4e}",
             flush=True)

    alpha_floor = results["H4a_floor"]["alpha"]
    print(f"\n{'row':>28}  {'alpha/alpha_floor':>18}  {'non_whiteness':>14}", flush=True)
    for name, m in results.items():
        print(f"{name:>28}  {m['alpha']/alpha_floor:18.4f}  {m['non_whiteness']:14.4f}", flush=True)

    print(f"\nH4c1 vs H4c2 (position error vs velocity error, isolated): "
         f"alpha_ratio(c1)={results['H4c1_hyppmPos_quijoteVel']['alpha']/alpha_floor:.4f} vs "
         f"alpha_ratio(c2)={results['H4c2_quijotePos_hyppmVel']['alpha']/alpha_floor:.4f}",
         flush=True)
    print(f"H4b vs H4d (exact nonlinear velocity vs Zel'dovich-only baseline): "
         f"alpha_ratio(b)={results['H4b_model']['alpha']/alpha_floor:.4f} vs "
         f"alpha_ratio(d)={results['H4d_quijotePos_zaVel']['alpha']/alpha_floor:.4f}",
         flush=True)

    with open(hc.RESULTS_DIR / "h4_rsd_2x2_v2.json", "w") as f:
        json.dump({"lambda_frac": LAM_FRAC, "k_fit": K_FIT, "rows": results}, f, indent=2,
                  default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 'h4_rsd_2x2_v2.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
