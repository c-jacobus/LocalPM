"""HEFT_FORWARD_MODEL.md sec 6.3 -- the velocity error budget. Per the doc's own instruction,
"derive and check this early... report this number before running H4b-H4d". Run after
`heft_forward_run.py` (needs the saved `pi_final_respm{RES_PM}.npy`).
"""
import json

import numpy as onp

from hyppm.inference import heft_common as hc
import heft_operators as ops

RESULTS = {}


def sigma_dv_curve(eps_v, boxsize, k_mins):
    res = eps_v.shape[0]
    kx, ky, kz, k2 = ops._fourier_grid(res, boxsize)
    kmag = onp.sqrt(k2)
    n_tot = res ** 3
    nz = eps_v.shape[2]
    curve = []
    for kmin in k_mins:
        mask = kmag > kmin
        var_sum = 0.0
        for a in range(3):
            fk = onp.fft.rfftn(eps_v[..., a]) * mask
            nfreq = fk.shape[2]
            wgt = onp.ones(nfreq)
            wgt[1: (nz + 1) // 2] = 2.0
            var_sum += float(onp.sum(onp.abs(fk) ** 2 * wgt[None, None, :])) / n_tot ** 2
        curve.append(dict(k_min=float(kmin), sigma_dv=float((var_sum / 3.0) ** 0.5)))
    return curve


def main():
    print("=== H6.3: velocity error budget ===", flush=True)
    cosmo = hc.build_cosmo()
    res = hc.RES_PARTICLE
    pi_final = onp.load(hc.CACHE_DIR / f"pi_final_respm{hc.RES_PM}.npy").astype(onp.float64)
    pi_final = pi_final.reshape(res, res, res, 3)
    v_hyppm = hc.pi_to_velocity(pi_final, hc.A_END, cosmo)

    v_quijote = onp.load(hc.QUIJOTE_DIR / "vel_z0.0.npy").astype(onp.float64)

    eps_v = v_hyppm - v_quijote
    rms_per_component = [float(onp.sqrt(onp.mean(eps_v[..., a] ** 2))) for a in range(3)]
    rms_v_hyppm = float(onp.sqrt(onp.mean(v_hyppm ** 2)))
    rms_v_true = float(onp.sqrt(onp.mean(v_quijote ** 2)))
    corr = [float(onp.corrcoef(v_hyppm[..., a].ravel(), v_quijote[..., a].ravel())[0, 1])
           for a in range(3)]
    print(f"RMS(v_hyppm) per-component-combined = {rms_v_hyppm:.3f} km/s, "
         f"RMS(v_quijote) = {rms_v_true:.3f} km/s, ratio = {rms_v_hyppm/rms_v_true:.4f}",
         flush=True)
    print(f"per-component correlation(v_hyppm, v_quijote) = {corr}", flush=True)
    print(f"RMS(eps_v) per component = {rms_per_component} km/s", flush=True)

    k_mins = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.6, 0.8, 1.0, hc.K_NYQ_PART]
    curve = sigma_dv_curve(eps_v, hc.BOXSIZE, k_mins)
    print(f"\n{'k_min':>8}  {'sigma_dv [km/s]':>16}", flush=True)
    for row in curve:
        print(f"{row['k_min']:8.4f}  {row['sigma_dv']:16.3f}", flush=True)

    budget = [
        dict(target="1% in P, k=0.6", sigma_dv_kms=10.0),
        dict(target="1% in P, k=1.0", sigma_dv_kms=10.0),
        dict(target="5% in P, k=0.6", sigma_dv_kms=37.0),
    ]
    by_kmin = {round(r["k_min"], 4): r["sigma_dv"] for r in curve}
    measured_at_06 = by_kmin[min(by_kmin, key=lambda x: abs(x - 0.6))]
    measured_at_10 = by_kmin[min(by_kmin, key=lambda x: abs(x - 1.0))]
    print(f"\nmeasured sigma_dv(k_min=0.6) = {measured_at_06:.3f} km/s "
         f"(1% budget: <=10 km/s, 5% budget: <=37 km/s)", flush=True)
    print(f"measured sigma_dv(k_min=1.0) = {measured_at_10:.3f} km/s (1% budget: <=10 km/s)",
         flush=True)

    typical_halo_dispersion = 300.0  # km/s, per the doc's own stated range (300-500 km/s)
    frac_of_dispersion = measured_at_06 / typical_halo_dispersion
    print(f"sigma_dv(k_min=0.6) as a fraction of a typical halo velocity dispersion "
         f"(300 km/s) = {100*frac_of_dispersion:.2f}%  "
         f"(2-3% budget target, 10% at the 5%-at-k=0.6 corner)", flush=True)

    RESULTS["H6.3"] = dict(rms_v_hyppm=rms_v_hyppm, rms_v_true=rms_v_true,
                          rms_ratio=rms_v_hyppm / rms_v_true, per_component_corr=corr,
                          rms_eps_v_per_component=rms_per_component, sigma_dv_curve=curve,
                          measured_sigma_dv_k06=measured_at_06,
                          measured_sigma_dv_k10=measured_at_10, budget_table=budget,
                          frac_of_typical_halo_dispersion_at_k06=frac_of_dispersion)

    with open(hc.RESULTS_DIR / "h6_velocity_budget.json", "w") as f:
        json.dump(RESULTS, f, indent=2, default=str)
    print(f"\nSaved {hc.RESULTS_DIR / 'h6_velocity_budget.json'}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
