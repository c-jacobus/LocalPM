"""HEFT_FORWARD_MODEL.md Session 12 follow-up (per explicit user instruction): abundance-matched
z-dependence rerun, isolating the genuine z-dependence of the solver's own error from the
tracer-richness confound found in the raw fixed-N_part=50 z-dependence test (Item 4).

At fixed N_part>=50, the halo population becomes progressively rarer/more strongly biased at
higher z (n_bar drops 3x from z=0 to z=1), and Item 1 already showed richness alone can shift
Delta_ln_sigma8 by ~15-18%. This script holds n_bar FIXED at the z=0 reference value (n_bar=
1.5208e-4 (Mpc/h)^-3, N_MIN=50) by choosing an abundance-matched N_part threshold at each z
(determined directly from each z's own already-cached FoF catalog): N_min(z=0.5)=36 (n_bar=
1.5192e-4), N_min(z=1.0)=24 (n_bar=1.5251e-4) -- both within 0.3% of the z=0 target abundance.
The SAME numeric N_min(z) is applied uniformly to the fiducial catalog AND to s8_p/s8_m's own
catalogs at that z (mirroring how N_MIN=50 is applied uniformly across cosmologies everywhere
else in this program), reusing every already-cached field (no new BullFrog dynamics -- the
z=0.5/z=1.0 forward runs and FoF catalogs from Item 4 are reused unmodified).

Usage: python3 heft_s12_zdep_analysis_abundance.py <z> <n_min>
"""
import json
import sys

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from heft_h3_fit import build_delta_L, build_halo_target, fit_bi_pinned
from heft_s6_h5_pilot import build_delta_L_from_gp
from heft_s6_sigma8_precheck import SIGMA8
from heft_s8_sigma8_bias import project_orthogonal, NAMES, K_FIT, LAM_FRAC
from heft_s12_zdep_prep import ZDEP_DIR

RES = hc.RES_PARTICLE


def build_fiducial_d_i_k_at_z(z, n_min):
    q_grid = hc.load_q_grid().astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}_z{z:.1f}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(RES, RES, RES, 3) - q_grid)
    psi_floor = onp.load(hc.QUIJOTE_DIR / f"disp_z{z}.npy").astype(onp.float64)
    group_id = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
                        f"fof_group_id_quijote_true_z{z}_res512_blink0.2.npy")

    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=n_min)
    psi_model_c = ops.collapse_psi_to_halo_com(psi_model, q_grid, group_id, hc.BOXSIZE, n_min=n_min)

    delta_L = build_delta_L()
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = RES ** 3 // 4
    op_floor = ops.advect_operators(op_fields, psi_floor_c, q_grid, hc.BOXSIZE, RES,
                                    worder=hc.WORDER, batch_size=batch_size)
    op_model = ops.advect_operators(op_fields, psi_model_c, q_grid, hc.BOXSIZE, RES,
                                    worder=hc.WORDER, batch_size=batch_size)
    n_part = RES ** 3
    rho_bar_val = n_part / RES ** 3

    def to_cm(mesh):
        f = mesh / rho_bar_val
        return f - f.mean()

    d_floor_k = {n: onp.fft.rfftn(to_cm(op_floor[n])) for n in NAMES}
    d_model_k = {n: onp.fft.rfftn(to_cm(op_model[n])) for n in NAMES}

    delta_t_floor, n_bar = build_halo_target(group_id, q_grid, psi_floor, n_min=n_min,
                                             mass_weighted=False)
    d_t_floor_k = onp.fft.rfftn(delta_t_floor - delta_t_floor.mean())
    return d_floor_k, d_model_k, d_t_floor_k, n_bar


def build_cosmo_d_floor_k_at_z(cosmo_name, realization, z, n_min):
    tag = f"{cosmo_name}_{realization}"
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    gp_grid = onp.load(hc.CACHE_DIR / "h5_pilot" / f"gp_grid_{tag}.npy").astype(onp.float64)
    psi_floor = onp.load(ZDEP_DIR / f"disp_z{z}_{cosmo_name}_{realization}.npy").astype(onp.float64)
    group_id = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
                        f"fof_group_id_h5_{tag}_z{z}_res512_blink0.2.npy")
    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=n_min)

    delta_L = build_delta_L_from_gp(gp_grid, res, hc.BOXSIZE)
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = res ** 3 // 4
    op_floor = ops.advect_operators(op_fields, psi_floor_c, q_grid, hc.BOXSIZE, res,
                                    worder=hc.WORDER, batch_size=batch_size)
    n_part = res ** 3
    rho_bar_val = n_part / res ** 3

    def to_cm(mesh):
        f = mesh / rho_bar_val
        return f - f.mean()

    return {n: onp.fft.rfftn(to_cm(op_floor[n])) for n in NAMES}


def main(z, n_min):
    print(f"=== abundance-matched z-dependence: z={z}, N_min={n_min} ===", flush=True)
    d_floor_fid, d_model_fid, d_t_floor_fid, n_bar = build_fiducial_d_i_k_at_z(z, n_min)
    kx, ky, kz, k2 = ops._fourier_grid(RES, hc.BOXSIZE)
    kmag = onp.sqrt(k2)

    B = fit_bi_pinned(d_floor_fid, d_t_floor_fid, kmag, K_FIT)
    one_plus_b_delta = 1.0 + B["O_delta"]
    print(f"n_bar={n_bar:.4e}  fitted b_i={ {k: round(v,4) for k,v in B.items()} }  "
         f"1+b_delta={one_plus_b_delta:.4f}", flush=True)

    d_floor_p = build_cosmo_d_floor_k_at_z("s8_p", 0, z, n_min)
    d_floor_m = build_cosmo_d_floor_k_at_z("s8_m", 0, z, n_min)

    dlnsigma8 = onp.log(SIGMA8["s8_p"]) - onp.log(SIGMA8["s8_m"])
    norm = hc.BOXSIZE ** 3 / RES ** 6
    one_over_nbar = 1.0 / n_bar

    dg_floor_fid = sum(B[n] * d_floor_fid[n] for n in NAMES)
    dg_model_fid = sum(B[n] * d_model_fid[n] for n in NAMES)
    dg_floor_p = sum(B[n] * d_floor_p[n] for n in NAMES)
    dg_floor_m = sum(B[n] * d_floor_m[n] for n in NAMES)
    delta_M = (dg_model_fid - dg_floor_fid).ravel()
    S = ((dg_floor_p - dg_floor_m) / dlnsigma8).ravel()

    sel = (kmag.ravel() > 0) & (kmag.ravel() < K_FIT)
    basis_floor = [d_floor_fid[n].ravel() for n in NAMES]
    delta_M_perp, _ = project_orthogonal(delta_M, basis_floor, sel)
    S_perp, _ = project_orthogonal(S, basis_floor, sel)

    crows = ht.composite_transfer(d_floor_fid, d_model_fid, B, kmag, RES, hc.BOXSIZE, NAMES)
    Pn_by_bin = {row["k"]: row["P_n"] for row in crows}
    edges = ht.shell_bin_edges(kmag, RES)
    idx = ht._bin_index(kmag, edges)

    numerator = 0.0
    denom = 0.0
    for b in range(len(edges) - 1):
        bsel = (idx == b) & sel
        n_modes = int(bsel.sum())
        if n_modes < 1:
            continue
        k_mid = 0.5 * (edges[b] + edges[b + 1])
        Pn_k = Pn_by_bin.get(k_mid, ht.nearest_row(crows, k_mid)["P_n"])
        W_k = 1.0 / (Pn_k + one_over_nbar)
        dM = delta_M_perp[bsel]
        Sv = S_perp[bsel]
        cross_shell = onp.sum((dM * onp.conj(Sv)).real) * norm
        auto_S_shell = onp.sum(onp.abs(Sv) ** 2) * norm
        numerator += W_k * cross_shell
        denom += W_k * auto_S_shell

    dln = -numerator / denom if denom > 0 else onp.nan
    ratio = -numerator / onp.sqrt(denom) if denom > 0 else onp.nan
    r_unweighted = onp.sum((delta_M_perp[sel] * onp.conj(S_perp[sel])).real) / onp.sqrt(
        onp.sum(onp.abs(delta_M_perp[sel]) ** 2) * onp.sum(onp.abs(S_perp[sel]) ** 2))

    print(f"\nz={z} (abundance-matched N_min={n_min}): r={r_unweighted:.4f}  "
         f"ratio(=/sigma_stat)={ratio:.3f}  Delta_ln_sigma8={dln*100:.4f}%", flush=True)
    print(f"z=0 headline (N_min=50): Delta_ln_sigma8=1.2006%", flush=True)
    print(f"z={z} RAW (fixed N_min=50, Item 4): see s12_zdep_z{z}.json", flush=True)

    out = dict(z=z, n_min=n_min, r=float(r_unweighted), ratio=float(ratio),
              delta_lnsigma8=float(dln), n_bar=float(n_bar), fitted_b=B,
              one_plus_b_delta=float(one_plus_b_delta))
    with open(hc.RESULTS_DIR / f"s12_zdep_abundance_z{z}.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / f's12_zdep_abundance_z{z}.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]))
