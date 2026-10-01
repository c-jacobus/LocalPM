"""HEFT_FORWARD_MODEL.md Session 7, item 5: repeat the H4a/H4b/H4d differentiator comparison
(sec 6.2) at fiducial realization 1, to bound whether the Session 6 margin (1-r: 0.0046 vs
0.0144, a 3.1x advantage for exact nonlinear velocity over Zel'dovich) generalizes beyond the
single realization it was measured on.
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops
import heft_transfer as ht
from heft_h3_fit import build_halo_target, N_MIN
from heft_h4_rsd import build_psi_s, LAM_FRAC, K_FIT

REAL1_DIR = "/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/1"
TAG = "fiducial_seed2"
NAMES = ops.OPERATOR_NAMES


def main():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    cosmo = hc.build_cosmo()
    group_id = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
                        f"fof_group_id_{TAG}_res512_blink0.2.npy")
    n_halos = int((onp.bincount(group_id) >= N_MIN).sum())
    print(f"realization 1: n_halos(N_min={N_MIN})={n_halos}", flush=True)

    pos_final = onp.load(hc.CACHE_DIR / f"pos_final_{TAG}.npy").astype(onp.float64)
    psi_hyppm = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
    psi_quijote = onp.load(f"{REAL1_DIR}/disp_z0.0.npy").astype(onp.float64)

    pi_final = onp.load(hc.CACHE_DIR / f"pi_final_{TAG}.npy").astype(onp.float64)
    v_hyppm = hc.pi_to_velocity(pi_final.reshape(res, res, res, 3), hc.A_END, cosmo)
    v_quijote = onp.load(f"{REAL1_DIR}/vel_z0.0.npy").astype(onp.float64)

    disp_IC = onp.load(f"{REAL1_DIR}/disp_IC.npy")
    D_ai = float(cosmo.Dplus(hc.A_INI))
    gp_grid = (disp_IC / D_ai).astype(onp.float64)
    v_za = hc.pi_to_velocity(gp_grid, hc.A_END, cosmo)

    print("CHEFT collapse (realization 1)...", flush=True)
    psi_hyppm_c = ops.collapse_psi_to_halo_com(psi_hyppm, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    psi_quijote_c = ops.collapse_psi_to_halo_com(psi_quijote, q_grid, group_id, hc.BOXSIZE, n_min=N_MIN)
    v_hyppm_c = ops.collapse_velocity_to_halo_mean(v_hyppm, group_id, n_min=N_MIN)
    v_quijote_c = ops.collapse_velocity_to_halo_mean(v_quijote, group_id, n_min=N_MIN)
    v_za_c = ops.collapse_velocity_to_halo_mean(v_za, group_id, n_min=N_MIN)

    rows_def = {
        "H4a": (psi_quijote_c, v_quijote_c),
        "H4b": (psi_hyppm_c, v_hyppm_c),
        "H4d": (psi_quijote_c, v_za_c),
    }

    # NOTE: `heft_h3_fit.build_delta_L()` loads `hc.load_gp_grid()` (realization 0's own field) --
    # wrong for realization 1. Build delta_L directly from THIS realization's own gp_grid instead.
    kx0, ky0, kz0, k20 = ops._fourier_grid(res, hc.BOXSIZE)
    fk = [onp.fft.rfftn(gp_grid[..., a].astype(onp.float64)) for a in range(3)]
    div_k = 1j * kx0 * fk[0] + 1j * ky0 * fk[1] + 1j * kz0 * fk[2]
    delta_L = onp.fft.irfftn(div_k, s=(res, res, res))  # realization-1-correct delta_L

    lam = LAM_FRAC * hc.K_NYQ_PART
    op_fields = ops.build_operators(delta_L, hc.BOXSIZE, lam)
    n_part = res ** 3
    rho_bar_val = n_part / res ** 3
    batch_size = n_part // 4

    def to_cm(mesh):
        f = mesh / rho_bar_val
        return f - f.mean()

    kx, ky, kz, k2 = ops._fourier_grid(res, hc.BOXSIZE)
    kmag = onp.sqrt(k2)

    d_i_k_by_row = {}
    d_t_a_k = None
    n_bar_a = None
    for name, (psi, v) in rows_def.items():
        psi_s = build_psi_s(psi, v, cosmo)
        op_advected = ops.advect_operators(op_fields, psi_s, q_grid, hc.BOXSIZE, res,
                                           worder=hc.WORDER, batch_size=batch_size)
        d_i_k_by_row[name] = {n: onp.fft.rfftn(to_cm(op_advected[n])) for n in NAMES}
        print(f"... advected {name}", flush=True)
        if name == "H4a":
            delta_t_a, n_bar_a = build_halo_target(group_id, q_grid, psi_s, n_min=N_MIN,
                                                    mass_weighted=False)
            d_t_a_k = onp.fft.rfftn(delta_t_a - delta_t_a.mean())

    b_frozen = ht.fit_bi_floor_only(d_i_k_by_row["H4a"], d_t_a_k, kmag, K_FIT, NAMES)
    print(f"b_i^floor (realization 1, k_fit={K_FIT}): "
         f"{ {k: round(v,4) for k,v in b_frozen.items()} }", flush=True)

    out = {"n_halos": n_halos, "b_frozen": b_frozen, "pairs": {}}
    for (X, Y) in [("H4a", "H4b"), ("H4a", "H4d")]:
        d_X, d_Y = d_i_k_by_row[X], d_i_k_by_row[Y]
        crows = ht.composite_transfer(d_X, d_Y, b_frozen, kmag, res, hc.BOXSIZE, NAMES)
        row = ht.nearest_row(crows, K_FIT)
        dev_T = abs(1 - row["T"])
        print(f"{X}_vs_{Y}: T={row['T']:.4f} (|1-T|={dev_T:.4f})  r={row['r']:.4f}  "
             f"1-r={1-row['r']:.4f}  P_n={row['P_n']:.3f}", flush=True)
        out["pairs"][f"{X}_vs_{Y}"] = dict(T=row["T"], dev_T=dev_T, r=row["r"], P_n=row["P_n"])

    one_minus_r_b = 1 - out["pairs"]["H4a_vs_H4b"]["r"]
    one_minus_r_d = 1 - out["pairs"]["H4a_vs_H4d"]["r"]
    print(f"\nDifferentiator check (realization 1): "
         f"1-r(H4a_vs_H4b)={one_minus_r_b:.4f}  vs  1-r(H4a_vs_H4d)={one_minus_r_d:.4f}  "
         f"(Session 6, realization 0: 0.0046 vs 0.0144, a 3.1x margin)", flush=True)

    with open(hc.RESULTS_DIR / "s7_h4_seed2.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 's7_h4_seed2.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
