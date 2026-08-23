"""Same-redshift companion to `abacus_forward_model_compare.py`, per direct critique: the original
k/k_Nyq collapse check mixed z_final=0.1 (res_pm=384, vs Abacus's precomputed power/z0.100/) against
z_final=0.2 (the chunked res=256/1000 run, vs a from-scratch Abacus reduction) -- a genuine z
confound that could explain a poor collapse on its own, independent of any resolution effect.

This reruns the res_pm=384 forward model to z_final=0.2 instead, using the SAME with_ics-based
synthetic realization (phases don't matter for a P(k)-only comparison) -- and compares against the
ALREADY-CACHED `abacus_density_reduction.json` (the very first Abacus density-reduction gate this
session, already at res_pm=384/boxsize=2000/z=0.2, already CIC-deconvolved) instead of the
precomputed power/ file. Both arms of the k/k_Nyq collapse check are now z=0.2, same pipeline
(from-scratch reduction of Abacus's own real particles) on the ground-truth side.
"""
import time
import json

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic
from hyppm.diagnostics import power_spectrum

from local_2lpt import fft_2lpt
from run_no_split_production import run_no_split_production
from abacus_forward_model_compare import build_delta_ini, COSMO_KWARGS, BOXSIZE, ZD_SEED

RES_PM = 384
CS = 1.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
Z_FINAL = 0.2
A_END = 1.0 / (1.0 + Z_FINAL)
N_P = 6

GROUND_TRUTH_JSON = "/global/u1/c/cjacobus/LocalPM/results/p_suite/abacus_density_reduction.json"


def main():
    t0 = time.time()
    print(f"=== Same-z (0.2) forward-model check: res_pm={RES_PM}, boxsize={BOXSIZE} ===", flush=True)

    dj, delta_ini = build_delta_ini(RES_PM, BOXSIZE, ZD_SEED)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE, aliased=False)
    q = jnp.asarray(onp.asarray(dj.q)).reshape(-1, 3)
    n_part_tot = int(q.shape[0])
    grad_phi_ini = psi_1.reshape(-1, 3)
    grad_inv_mu2 = psi_2_ex.reshape(-1, 3)
    print(f"ICs ready, n_part_tot={n_part_tot}, {time.time()-t0:.1f}s", flush=True)

    k_f = 2 * onp.pi / BOXSIZE
    tau = float(hyperbolic.critical_damping(CS, k_f))

    result = run_no_split_production(dj.cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                     A_INI, A_END, N_P, cs=CS, tau=tau, apply_correction=True,
                                     check_momentum=False)
    x_final = result["pos"]
    x_final.block_until_ready()
    print(f"dynamics done, a_final={result['a']:.6f}, {time.time()-t0:.1f}s", flush=True)

    from discodj.core.scatter_and_gather import scatter
    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta_final = scatter(mesh0, x_final, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    P_shot_ours = BOXSIZE ** 3 / n_part_tot

    from discodj.core.grids import get_fourier_grid
    dx = BOXSIZE / RES_PM
    shape = delta_final.shape
    grid = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=False, full=False, relative=False,
                            dtype_num=64, with_jax=False)
    kx, ky, kz = (onp.asarray(k) for k in grid["k_vecs"])

    def sinc(x):
        return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))

    W = sinc(kx * dx / 2.0) ** 2 * sinc(ky * dx / 2.0) ** 2 * sinc(kz * dx / 2.0) ** 2
    f_delta = onp.fft.rfftn(onp.asarray(delta_final))
    P_raw_permode = onp.abs(f_delta) ** 2 * BOXSIZE ** 3 / RES_PM ** 6
    P_deconv_permode = P_raw_permode / W ** 2

    from hyppm.diagnostics import _k_bins, _bin_radially
    kmag, bin_edges = _k_bins(shape, BOXSIZE, n_bins=30)
    centers, P_deconv_binned, n_modes = _bin_radially(P_deconv_permode, kmag, bin_edges)
    P_signal = P_deconv_binned - P_shot_ours

    with open(GROUND_TRUTH_JSON) as f:
        gt = json.load(f)
    k_gt = onp.array(gt["k_centers_deconv"])
    P_gt = onp.array(gt["P_signal_deconv"])

    P_ratio = P_signal / onp.interp(centers, k_gt, P_gt)
    k_nyq = onp.pi * RES_PM / BOXSIZE

    print(f"\n{'k':>10s} {'k/k_Nyq':>10s} {'P_ratio':>10s} {'n_modes':>8s}", flush=True)
    for i in range(len(centers)):
        if n_modes[i] > 0:
            print(f"{centers[i]:10.5f} {centers[i]/k_nyq:10.4f} {P_ratio[i]:10.4f} {n_modes[i]:8d}",
                 flush=True)

    out = dict(res_pm=RES_PM, boxsize=BOXSIZE, z_init=Z_INIT, z_final=Z_FINAL, n_p=N_P,
              k=centers.tolist(), k_over_knyq=(centers / k_nyq).tolist(),
              P_ratio=P_ratio.tolist(), n_modes=n_modes.tolist())
    with open("/global/u1/c/cjacobus/LocalPM/results/p_suite/"
             "abacus_forward_model_z02_respm384.json", "w") as f:
        json.dump(out, f, indent=2)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
