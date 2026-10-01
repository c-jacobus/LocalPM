"""HEFT_FORWARD_MODEL.md Session 6, item 3: H5 pilot. dT(k)/dlnsigma8 for the frozen-coefficient
composite, and d[std_i^w(T_i)]/dlnsigma8, at 2 realizations -- plus the realization-to-realization
scatter in Delta_T, per the explicit instruction to measure this BEFORE trusting any derivative.

Same headline real-space config as Sessions 4/5: Lambda=0.75*k_Nyq, k_fit=0.6, halo_number target.
b_i fit fresh (floor-only) AT EACH COSMOLOGY -- "frozen" means frozen against a model-side refit
(sec 0's own rule), not frozen across cosmologies; d(b_i^floor)/dlnsigma8 is reported separately,
per sec 7's own "for reference" instruction.
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from heft_h3_fit import build_halo_com, deposit_tsc, N_MIN
from heft_s6_sigma8_precheck import SIGMA8

H5_DIR = hc.CACHE_DIR / "h5_pilot"
LAM_FRAC = 0.75
K_FIT = 0.6
NAMES = ops.OPERATOR_NAMES
COSMOS = ("s8_p", "s8_m")
REALS = (0, 1)


def build_delta_L_from_gp(gp_grid, res, boxsize):
    """SESSION 8 FIX: was missing the minus sign (delta_L=-div(Psi), same bug and same fix as
    `heft_h3_fit.build_delta_L` -- see that function's own docstring for the full account. Does
    not change any already-reported composite T(k)/P_n(k)/r(k) result computed with a freshly-fit
    b_i per cosmology (self-consistency), only the sign of individual linear-operator coefficients
    (b_delta, b_lap) if this function is re-run."""
    kx, ky, kz, k2 = ops._fourier_grid(res, boxsize)
    fk = [onp.fft.rfftn(gp_grid[..., a].astype(onp.float64)) for a in range(3)]
    div_k = 1j * kx * fk[0] + 1j * ky * fk[1] + 1j * kz * fk[2]
    return -onp.fft.irfftn(div_k, s=(res, res, res))


def build_halo_target_generic(group_id, q_grid, psi, boxsize, res, n_min=N_MIN):
    pos_eulerian = (q_grid + psi).reshape(-1, 3)
    com, mass, sizes = build_halo_com(group_id, pos_eulerian, boxsize, n_min=n_min)
    weight = onp.ones(com.shape[0])
    raw = deposit_tsc(com, boxsize, res, weight=weight)
    n_bar = com.shape[0] / boxsize ** 3
    rho_bar = com.shape[0] / res ** 3
    return raw / rho_bar - 1.0, n_bar


def run_one(cosmo_name, realization):
    tag = f"{cosmo_name}_{realization}"
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    gp_grid = onp.load(H5_DIR / f"gp_grid_{tag}.npy").astype(onp.float64)
    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_h5_{tag}.npy").astype(onp.float64)
    psi_model = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_floor = onp.load(hc.CACHE_DIR / f"disp_z0_h5_{tag}.npy").astype(onp.float64)
    group_id = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
                        f"fof_group_id_h5_{tag}_res512_blink0.2.npy")

    n_halos = int((onp.bincount(group_id) >= N_MIN).sum())
    print(f"{tag}: n_halos(N_min={N_MIN})={n_halos}", flush=True)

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

    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)

    b_floor = ht.fit_bi_floor_only(d_floor_k, d_t_floor_k, kmag, K_FIT, NAMES)
    crows = ht.composite_transfer(d_floor_k, d_model_k, b_floor, kmag, res, hc.BOXSIZE, NAMES)
    row = ht.nearest_row(crows, K_FIT)

    op_rows = ht.per_operator_transfer(d_floor_k, d_model_k, kmag, res, hc.BOXSIZE, NAMES)
    op_row_kfit = ht.nearest_row(op_rows, K_FIT)
    Ts = onp.array([op_row_kfit[f"T_{n}"] for n in NAMES])
    weights = onp.array([b_floor[n] ** 2 * op_row_kfit[f"Pfloor_{n}"] for n in NAMES])
    w_norm = weights / weights.sum()
    mean_w = onp.sum(w_norm * Ts)
    std_w = float(onp.sqrt(onp.sum(w_norm * (Ts - mean_w) ** 2)))

    print(f"{tag}: T({row['k']:.3f})={row['T']:.4f}  r={row['r']:.4f}  P_n={row['P_n']:.3f}  "
         f"std_i^w={std_w:.4f}  b_floor={ {k: round(v,4) for k,v in b_floor.items()} }  "
         f"n_bar={n_bar:.3e}", flush=True)

    return dict(T=row["T"], r=row["r"], P_n=row["P_n"], n_bar=n_bar, std_i_w=std_w,
               b_floor=b_floor, n_halos=n_halos)


def main():
    results = {}
    for cosmo in COSMOS:
        results[cosmo] = {}
        for real in REALS:
            results[cosmo][real] = run_one(cosmo, real)

    dlnsigma8 = onp.log(SIGMA8["s8_p"]) - onp.log(SIGMA8["s8_m"])
    print(f"\ndlnsigma8 (s8_p - s8_m) = {dlnsigma8:.6f}", flush=True)

    delta_T = {}
    delta_std = {}
    for real in REALS:
        p, m = results["s8_p"][real], results["s8_m"][real]
        dT = p["T"] - m["T"]
        dstd = p["std_i_w"] - m["std_i_w"]
        delta_T[real] = dT
        delta_std[real] = dstd
        print(f"realization {real}: Delta_T = T(s8_p)-T(s8_m) = {dT:.5f}  "
             f"-> dT/dlnsigma8 = {dT/dlnsigma8:.5f}", flush=True)
        print(f"realization {real}: Delta_std_i^w = {dstd:.5f}  "
             f"-> d(std_i^w)/dlnsigma8 = {dstd/dlnsigma8:.5f}", flush=True)

    scatter_dT = abs(delta_T[0] - delta_T[1])
    scatter_dstd = abs(delta_std[0] - delta_std[1])
    print(f"\nREALIZATION SCATTER in Delta_T: {scatter_dT:.5f} "
         f"(precision target from the gate propagation: ~1e-4)", flush=True)
    print(f"REALIZATION SCATTER in Delta_std_i^w: {scatter_dstd:.5f}", flush=True)

    out = dict(results=results, dlnsigma8=float(dlnsigma8), delta_T=delta_T, delta_std=delta_std,
              scatter_dT=float(scatter_dT), scatter_dstd=float(scatter_dstd))
    with open(hc.RESULTS_DIR / "s6_h5_pilot.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's6_h5_pilot.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
