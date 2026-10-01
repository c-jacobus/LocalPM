"""HEFT_FORWARD_MODEL.md v2 sec 8, H7.2: is field-particle displacement/velocity error a
time-resolution (N_P) effect? Re-uses the N_P=16 cache (`heft_forward_run.py`) plus the two new
N_P=32/64 runs (`heft_forward_run_np.py`), holding everything else (IC, RES_PM=768, worder=3,
z_ic->z=0) fixed. Cheap: no new dynamics here, just re-deriving sigma_1/sigma_dv per population
from already-cached pos/pi fields.

If sigma falls with N_P, the diagnosis is integration error (fixable by step-count budget). If it
plateaus, something structural (not simply "not enough BullFrog steps") is responsible -- directly
relevant to Phase H7's own field-particle reframing (sec 8).
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
from collapse_roc import build_fof_catalog
from heft_h3_fit import N_MIN

N_P_LIST = [16, 32, 64]
RESULTS = {}


def path_for(n_p):
    if n_p == 16:
        return (hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}.npy",
               hc.CACHE_DIR / f"pi_final_respm{hc.RES_PM}.npy")
    return (hc.CACHE_DIR / f"pos_final_respm{hc.RES_PM}_np{n_p}.npy",
           hc.CACHE_DIR / f"pi_final_respm{hc.RES_PM}_np{n_p}.npy")


def main():
    res = hc.RES_PARTICLE
    q_grid = hc.load_q_grid().astype(onp.float64)
    cosmo = hc.build_cosmo()
    psi_quijote = onp.load(hc.QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float64)
    v_quijote = onp.load(hc.QUIJOTE_DIR / "vel_z0.0.npy").astype(onp.float64)

    group_id = build_fof_catalog()
    is_member = (onp.bincount(group_id) >= N_MIN)[group_id].reshape(res, res, res)
    frac_member = float(is_member.mean())
    print(f"frac_member={frac_member:.4f}", flush=True)

    rows = []
    for n_p in N_P_LIST:
        pos_path, pi_path = path_for(n_p)
        pos_final = onp.load(pos_path).astype(onp.float64)
        pi_final = onp.load(pi_path).astype(onp.float64)
        psi_model = hc.wrap_pm(pos_final.reshape(res, res, res, 3) - q_grid)
        v_model = hc.pi_to_velocity(pi_final.reshape(res, res, res, 3), hc.A_END, cosmo)

        eps = hc.wrap_pm(psi_model - psi_quijote)
        dv = v_model - v_quijote

        sigma1_full = float(onp.sqrt(onp.mean(eps ** 2)))
        sigma1_field = float(onp.sqrt(onp.mean(eps[~is_member] ** 2)))
        sigma1_member = float(onp.sqrt(onp.mean(eps[is_member] ** 2)))
        sigmadv_full = float(onp.sqrt(onp.mean(dv ** 2)))
        sigmadv_field = float(onp.sqrt(onp.mean(dv[~is_member] ** 2)))
        sigmadv_member = float(onp.sqrt(onp.mean(dv[is_member] ** 2)))

        row = dict(N_P=n_p, sigma1_full=sigma1_full, sigma1_field=sigma1_field,
                  sigma1_member=sigma1_member, sigmadv_full=sigmadv_full,
                  sigmadv_field=sigmadv_field, sigmadv_member=sigmadv_member)
        rows.append(row)
        print(f"N_P={n_p:3d}: sigma1_full={sigma1_full:.4f}  sigma1_field={sigma1_field:.4f}  "
             f"sigma1_member={sigma1_member:.4f}  sigmadv_full={sigmadv_full:.2f}  "
             f"sigmadv_field={sigmadv_field:.2f}  sigmadv_member={sigmadv_member:.2f}", flush=True)

    # Convergence diagnosis: does sigma fall monotonically and by how much between N_P steps?
    print("\nConvergence ratios (N_P -> 2*N_P):", flush=True)
    for i in range(len(rows) - 1):
        a, b = rows[i], rows[i + 1]
        for key in ("sigma1_field", "sigma1_member", "sigmadv_field", "sigmadv_member"):
            ratio = b[key] / a[key]
            print(f"  {key}: N_P={a['N_P']}->{b['N_P']}: {a[key]:.4f}->{b[key]:.4f} "
                 f"(ratio={ratio:.4f})", flush=True)

    RESULTS["frac_member"] = frac_member
    RESULTS["rows"] = rows
    with open(hc.RESULTS_DIR / "h7_convergence.json", "w") as f:
        json.dump(RESULTS, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 'h7_convergence.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
