"""HEFT_FORWARD_MODEL.md Session 7, items 1+3: recompute Delta_T with b_i FROZEN across the
sigma_8 pair (isolating the forward-model response from halo-bias response to sigma_8), and
dT_O_delta(k<0.05)/dlnsigma8 (the free, already-on-disk measurement of dC_delta/dlnsigma8) -- both
from the 4 already-cached H5 pilot runs, no new advection beyond what's needed to get d_i_k for
each cosmology (the composite/per-operator fits themselves are free re-analysis).
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from heft_h3_fit import build_halo_com, deposit_tsc, N_MIN
from heft_s6_sigma8_precheck import SIGMA8
from heft_s6_h5_pilot import H5_DIR, build_delta_L_from_gp, build_halo_target_generic, LAM_FRAC, K_FIT, NAMES

FIDUCIAL_B_FLOOR = {"O_1": 1.0, "O_delta": -0.6935609335591083, "O_delta2": -0.1329716459991774,
                    "O_s2": 0.13961477675437312, "O_lap": 1.196749689629588}


def build_d_i_k(cosmo_name, realization):
    tag = f"{cosmo_name}_{realization}"
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    gp_grid = onp.load(H5_DIR / f"gp_grid_{tag}.npy").astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_h5_{tag}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_floor = onp.load(hc.CACHE_DIR / f"disp_z0_h5_{tag}.npy").astype(onp.float64)
    group_id = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
                        f"fof_group_id_h5_{tag}_res512_blink0.2.npy")

    psi_floor_c = ops.collapse_psi_to_halo_com(psi_floor, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_model_c = ops.collapse_psi_to_halo_com(psi_model, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)

    delta_L = build_delta_L_from_gp(gp_grid, res, hc.BOXSIZE)
    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    batch_size = res ** 3 // 4
    op_floor = ops.advect_operators(op_fields, psi_floor_c, q_grid, hc.BOXSIZE, res,
                                    worder=hc.WORDER, batch_size=batch_size)
    op_model = ops.advect_operators(op_fields, psi_model_c, q_grid, hc.BOXSIZE, res,
                                    worder=hc.WORDER, batch_size=batch_size)
    n_part = res ** 3
    rho_bar_val = n_part / res ** 3

    def to_cm(mesh):
        f = mesh / rho_bar_val
        return f - f.mean()

    d_floor_k = {n: onp.fft.rfftn(to_cm(op_floor[n])) for n in NAMES}
    d_model_k = {n: onp.fft.rfftn(to_cm(op_model[n])) for n in NAMES}

    delta_t_floor, n_bar = build_halo_target_generic(group_id, q_grid, psi_floor, hc.BOXSIZE, res)
    d_t_floor_k = onp.fft.rfftn(delta_t_floor - delta_t_floor.mean())

    return d_floor_k, d_model_k, d_t_floor_k, n_bar


def main():
    res = hc.RES_PARTICLE
    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)

    cached = {}
    for cosmo in ("s8_p", "s8_m"):
        for real in (0, 1):
            print(f"building d_i_k for {cosmo}/{real}...", flush=True)
            cached[(cosmo, real)] = build_d_i_k(cosmo, real)

    dlnsigma8 = onp.log(SIGMA8["s8_p"]) - onp.log(SIGMA8["s8_m"])
    print(f"\ndlnsigma8 = {dlnsigma8:.6f}\n", flush=True)

    print("=== Item 1: Delta_T with b_i FROZEN at fiducial (Lambda=0.75, k_fit=0.6) vs "
         "b_i fit fresh per cosmology (Session 6) ===", flush=True)
    out = {"frozen": {}, "fresh": {}, "leakage": {}}
    T_frozen = {}
    T_fresh = {}
    for cosmo in ("s8_p", "s8_m"):
        for real in (0, 1):
            d_floor_k, d_model_k, d_t_floor_k, n_bar = cached[(cosmo, real)]

            # FROZEN: same fiducial b_i for every cosmology/realization.
            crows_frozen = ht.composite_transfer(d_floor_k, d_model_k, FIDUCIAL_B_FLOOR, kmag,
                                                 res, hc.BOXSIZE, NAMES)
            row_frozen = ht.nearest_row(crows_frozen, K_FIT)
            T_frozen[(cosmo, real)] = row_frozen["T"]

            # FRESH: b_i fit on this cosmology's own floor (Session 6's own convention).
            b_fresh = ht.fit_bi_floor_only(d_floor_k, d_t_floor_k, kmag, K_FIT, NAMES)
            crows_fresh = ht.composite_transfer(d_floor_k, d_model_k, b_fresh, kmag, res,
                                                hc.BOXSIZE, NAMES)
            row_fresh = ht.nearest_row(crows_fresh, K_FIT)
            T_fresh[(cosmo, real)] = row_fresh["T"]

            print(f"{cosmo}/{real}: T_frozen={row_frozen['T']:.6f}  T_fresh={row_fresh['T']:.6f}  "
                 f"b_fresh={ {k: round(v,4) for k,v in b_fresh.items()} }", flush=True)
            out["frozen"][f"{cosmo}_{real}"] = row_frozen["T"]
            out["fresh"][f"{cosmo}_{real}"] = row_fresh["T"]

    print("\n--- Delta_T and dT/dlnsigma8, both conventions ---", flush=True)
    for label, T in (("FROZEN", T_frozen), ("FRESH (Session 6)", T_fresh)):
        dT = {r: T[("s8_p", r)] - T[("s8_m", r)] for r in (0, 1)}
        dTdlns = {r: dT[r] / dlnsigma8 for r in (0, 1)}
        scatter = abs(dT[0] - dT[1])
        combined_dT = 0.5 * (dT[0] + dT[1])
        combined_dTdlns = combined_dT / dlnsigma8
        se = scatter / onp.sqrt(2) / onp.sqrt(2)  # SEM of the mean of 2 (rough, 1 dof caveat)
        print(f"{label}: Delta_T = {dT[0]:.6f} (real 0), {dT[1]:.6f} (real 1)  "
             f"scatter={scatter:.6f}  dT/dlnsigma8 = {dTdlns[0]:.5f}, {dTdlns[1]:.5f}  "
             f"combined = {combined_dTdlns:.5f} +/- {se/dlnsigma8:.5f} (rough, N=2)", flush=True)
        out[f"scatter_{label}"] = scatter

    print("\n=== Item 3: dT_O_delta(k<0.05)/dlnsigma8 -- the free dC_delta/dlnsigma8 probe ===",
         flush=True)
    T_odelta = {}
    for cosmo in ("s8_p", "s8_m"):
        for real in (0, 1):
            d_floor_k, d_model_k, _, _ = cached[(cosmo, real)]
            rows = ht.per_operator_transfer(d_floor_k, d_model_k, kmag, res, hc.BOXSIZE,
                                            ["O_delta", "O_lap"])
            lowk = [r for r in rows if r["k"] < 0.05]
            # aggregate (sum) numerator/denominator across the low-k shells before ratioing,
            # per sec 11's own rule -- reconstruct from the per-shell T_i/Pfloor_i already
            # returned (T_i = cross/Pfloor per shell; recover cross = T_i*Pfloor, sum both).
            cross_sum = sum(r["T_O_delta"] * r["Pfloor_O_delta"] for r in lowk)
            pfloor_sum = sum(r["Pfloor_O_delta"] for r in lowk)
            T_odelta[(cosmo, real)] = cross_sum / pfloor_sum
            print(f"{cosmo}/{real}: T_O_delta(k<0.05, aggregated) = {T_odelta[(cosmo,real)]:.5f}",
                 flush=True)

    for real in (0, 1):
        dT_od = T_odelta[("s8_p", real)] - T_odelta[("s8_m", real)]
        print(f"realization {real}: Delta_T_O_delta = {dT_od:.6f}  -> "
             f"dT_O_delta/dlnsigma8 = {dT_od/dlnsigma8:.5f}  "
             f"(= dC_delta/dlnsigma8, same object per the leakage identity)", flush=True)
        out["leakage"][f"real{real}"] = dict(dT_odelta=dT_od, dT_odelta_dlnsigma8=dT_od/dlnsigma8)

    with open(hc.RESULTS_DIR / "s7_frozen_b_and_leakage.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's7_frozen_b_and_leakage.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
