"""Generalizes `pm_pair_force_calibration.py` (originally hardcoded to RES_PM_PROD=1024's own
dx_mesh=0.9765625) to calibrate F_PM_pair at ANY target res_pm -- needed once the mesh-resolution
sweep with the stencil active (`stencil_meshres_sweep_run.py`) showed the res_pm=1024-calibrated
table, reused unmodified at coarser res_pm, HURTS (dx_mesh=3.90625 at res_pm=256 vs the
calibration's own 0.9765625 -- a 4x mismatch in the mesh's own force-smoothing scale). F_PM_pair
is a property of the MESH discretization (`scatter`/`relaxed_phi_fast`/`gather` at THAT dx_mesh),
so it must be remeasured at each dx_mesh actually used for dynamics -- reusing one resolution's
own table at another is the same class of error this project's CLAUDE.md already flags for
`refit_composite_ratio`'s own k_lo/k_hi (an absolute value silently mis-scaling at a different
config).

Monkey-patches `pm_pair_force_calibration`'s own module-level `DX_MESH`/`RHO_BAR_CELL`/
`RES_PM_TEST`/`BOXSIZE_TEST` globals (this project's own established, already-validated pattern
for this kind of targeted config swap, e.g. `patch_abacus_cosmology()`) rather than duplicating
the measurement code -- restores them afterward so this is safe to call multiple times / import
alongside other calibration work in the same process.
"""
import sys
import time
import json

import numpy as onp

import pm_pair_force_calibration as pfc

BOXSIZE_PROD = 1000.0
RES_PARTICLE_PROD = 512


def calibrate_for_res_pm(res_pm_target, res_pm_test=96):
    dx_mesh_new = BOXSIZE_PROD / res_pm_target
    rho_bar_cell_new = (RES_PARTICLE_PROD / res_pm_target) ** 3
    boxsize_test_new = res_pm_test * dx_mesh_new

    orig = dict(DX_MESH=pfc.DX_MESH, RHO_BAR_CELL=pfc.RHO_BAR_CELL,
               RES_PM_TEST=pfc.RES_PM_TEST, BOXSIZE_TEST=pfc.BOXSIZE_TEST,
               EPS_SOFT=pfc.EPS_SOFT)
    pfc.DX_MESH = dx_mesh_new
    pfc.RHO_BAR_CELL = rho_bar_cell_new
    pfc.RES_PM_TEST = res_pm_test
    pfc.BOXSIZE_TEST = boxsize_test_new

    try:
        t0 = time.time()
        print(f"=== calibrating at res_pm_target={res_pm_target}, dx_mesh={dx_mesh_new:.6f}, "
             f"rho_bar_cell={rho_bar_cell_new:.6f} ===", flush=True)

        rel_diff = pfc.verify_relaxed_phi_shortcut()
        assert rel_diff < 1e-6, f"SR0 FAILED: {rel_diff:.3e}"
        print(f"SR0 PASSED ({rel_diff:.3e})", flush=True)

        lam = pfc.lambda_disc_grid(res_pm_test, dx_mesh_new)
        r_grid = onp.logspace(onp.log10(0.1 * dx_mesh_new), onp.log10(4.0 * dx_mesh_new), 28)

        rows = []
        for r in r_grid:
            mean_f, std_f, _ = pfc.measure_pair_force_at_r(float(r), res_pm=res_pm_test,
                                                            boxsize=boxsize_test_new,
                                                            lam=lam)
            rows.append({"r": float(r), "r_over_dx": float(r / dx_mesh_new), "F_PM_pair": mean_f,
                        "F_PM_pair_std": std_f})

        r_arr = onp.array([row["r"] for row in rows])
        f_arr = onp.array([row["F_PM_pair"] for row in rows])
        tail = r_arr > 3.0 * dx_mesh_new
        gm_eff_samples = -f_arr[tail] * r_arr[tail] ** 2
        gm_eff = float(onp.mean(gm_eff_samples))
        gm_eff_std = float(onp.std(gm_eff_samples))
        print(f"Gm_effective (res_pm={res_pm_target}): {gm_eff:.6e} +/- {gm_eff_std:.3e}",
             flush=True)

        for row in rows:
            r = row["r"]
            f_exact = -gm_eff * r / (r ** 2 + orig["EPS_SOFT"] ** 2) ** 1.5
            row["F_exact"] = f_exact
            row["Delta_F_raw"] = f_exact - row["F_PM_pair"]

        out = {"dx_mesh": dx_mesh_new, "res_pm_test": res_pm_test,
              "boxsize_test": boxsize_test_new, "rho_bar_cell": rho_bar_cell_new,
              "eps_soft": orig["EPS_SOFT"], "gm_effective": gm_eff,
              "gm_effective_std": gm_eff_std, "sr0_relaxed_phi_shortcut_reldiff": rel_diff,
              "rows": rows, "res_pm_target": res_pm_target}
        out_path = pfc.CACHE_DIR / f"pm_pair_force_calibration_respm{res_pm_target}.json"
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Saved {out_path}, {time.time()-t0:.1f}s", flush=True)
        return out_path
    finally:
        pfc.DX_MESH = orig["DX_MESH"]
        pfc.RHO_BAR_CELL = orig["RHO_BAR_CELL"]
        pfc.RES_PM_TEST = orig["RES_PM_TEST"]
        pfc.BOXSIZE_TEST = orig["BOXSIZE_TEST"]


if __name__ == "__main__":
    res_pm_arg = int(sys.argv[1])
    calibrate_for_res_pm(res_pm_arg)
    print("DONE", flush=True)
