"""Task A, G6 (NEXT_STEPS_2LPT_AND_SAMPLER.md sec 1.5): "the number that matters" -- full 6-step
BullFrog forward model from local-2LPT ICs versus FFT-2LPT ICs, same seed, k-resolved. Per a
critique of the G2-only result: G2's own `1-r<1e-4` bar assumed the residual was a transfer
function; it's a convolution (confirmed via direction-binning, see RESULTS.md), so `4.8e-3` at
initialization may or may not survive 6 nonlinear BullFrog steps -- this is the DIRECT measurement,
not an assumption either way. Also runs a Zel'dovich-only (`psi_2_ex=0`) ablation, per the same
critique, to bracket how much 2LPT accuracy matters at all (the sensitivity denominator for
interpreting G2's own `4.8e-3`).

Reuses `sampler_premise_forward._build_forward`'s own established pattern (cosmo/schedule
resolved to concrete values OUTSIDE the jit boundary, `run_no_split_jitted._build_jitted_loop`)
but parameterized by the 2LPT SOURCE instead of hardcoding `fft_2lpt` -- so all three variants
share the exact same dynamics, only the ICs differ.
"""
import functools
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid
from discodj.core.scatter_and_gather import scatter
from hyppm import driver, forcesplit, hyperbolic

from hyppm.ic.local_2lpt import fft_2lpt
from local_2lpt_split import local_2lpt, fit_phi2_gain
from hyppm.run_no_split_jitted import _build_jitted_loop

OUT_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")

RES = 256
BOXSIZE = 500.0
N_P = 6
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
CS = 1.0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
MU_SPLIT = 0.1
SEED = 0


def build_setup(res, boxsize, n_bullfrog_steps):
    dx = boxsize / res
    k_f = 2 * onp.pi / boxsize
    tau = float(hyperbolic.critical_damping(CS, k_f))

    dj_base = (DiscoDJ(dim=3, res=res, boxsize=boxsize, cosmo=COSMO_KWARGS, precision="double")
              .with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu"))
    cosmo = dj_base.cosmo
    q = jnp.asarray(onp.asarray(dj_base.q)).reshape(-1, 3)
    n_part_tot = int(q.shape[0])

    D_i = float(forcesplit.growth_D(cosmo, A_INI))
    E_i = float(forcesplit.growth_E(cosmo, A_INI))
    dEdD_i = float(cosmo.get_interpolated_property(A_INI, "a", "D2plusda") / cosmo.Dplusda(A_INI))

    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, n_bullfrog_steps, dtype_num=64)
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)
    deta_n = tuple(float(d) for d in deta_n)
    m_n = tuple(int(m) for m in m_n)
    alphas = tuple(float(a) for a in schedule["alpha"])
    betas = tuple(float(b) for b in schedule["beta"])
    ddrift1s = tuple(float(d) for d in schedule["ddrift1"])
    ddrift2s = tuple(float(d) for d in schedule["ddrift2"])

    jitted_loop = _build_jitted_loop(res, boxsize, n_part_tot, n_bullfrog_steps, dx, CS, tau, 64,
                                     2, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s)

    def run_from_2lpt(psi_1, psi_2_ex):
        gp, gm = psi_1.reshape(-1, 3), psi_2_ex.reshape(-1, 3)
        x0 = q + forcesplit.psi_2lpt(D_i, E_i, gp, gm)
        pi0 = gp + dEdD_i * gm
        x, pi, _ = jitted_loop(x0, pi0)
        mesh0 = jnp.zeros((res, res, res), dtype=jnp.float64)
        return scatter(mesh0, x, n_part_tot, res, boxsize, dtype_num=64, worder=2)

    return jax.jit(run_from_2lpt), dx


def build_delta_ini(res, boxsize, seed=SEED):
    dj = (DiscoDJ(dim=3, res=res, boxsize=boxsize, cosmo=COSMO_KWARGS, precision="double")
          .with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
          .with_ics(white_noise_space="real", seed=seed, convert_to_numpy=False))
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    ksq = sum(k ** 2 for k in k_vecs)
    fdelta = -ksq * dj._ics["fphi"]
    return jnp.fft.irfftn(fdelta, s=(res, res, res))


def aggregate_ratio(P_a, P_b, cross, mask):
    Pa = P_a[mask].mean()
    Pb = P_b[mask].mean()
    C = cross[mask].mean().real
    r = C / onp.sqrt(Pa * Pb) if Pa > 0 and Pb > 0 else onp.nan
    return float(1 - r), float(Pa / Pb - 1.0 if Pb > 0 else onp.nan)


def main():
    t0 = time.time()
    print(f"=== G6: 2LPT as the only variable, RES={RES} BOXSIZE={BOXSIZE} N_P={N_P} ===",
         flush=True)
    delta_ini = build_delta_ini(RES, BOXSIZE)
    run_from_2lpt, dx = build_setup(RES, BOXSIZE, N_P)
    print(f"setup ready, {time.time() - t0:.1f}s", flush=True)

    psi_1_de, psi_2_de = fft_2lpt(delta_ini, BOXSIZE, aliased=False)
    c1, c2 = fit_phi2_gain(delta_ini, BOXSIZE, MU_SPLIT, psi_2_de,
                          k_fit_max=onp.pi * RES / BOXSIZE / 2.0)
    print(f"phi2_gain fit: c1={c1:.6e} c2={c2:.6e}, {time.time() - t0:.1f}s", flush=True)
    psi_1_lo, psi_2_lo = local_2lpt(delta_ini, BOXSIZE, MU_SPLIT, phi2_gain=(c1, c2))
    psi_2_zeldovich = jnp.zeros_like(psi_2_de)

    print("running dealiased reference...", flush=True)
    delta_final_de = run_from_2lpt(psi_1_de, psi_2_de)
    delta_final_de.block_until_ready()
    print(f"  done, {time.time() - t0:.1f}s", flush=True)

    print("running local-2LPT (corrected)...", flush=True)
    delta_final_lo = run_from_2lpt(psi_1_lo, psi_2_lo)
    delta_final_lo.block_until_ready()
    print(f"  done, {time.time() - t0:.1f}s", flush=True)

    print("running Zel'dovich-only (psi_2_ex=0, dealiased psi_1)...", flush=True)
    delta_final_zd = run_from_2lpt(psi_1_de, psi_2_zeldovich)
    delta_final_zd.block_until_ready()
    print(f"  done, {time.time() - t0:.1f}s", flush=True)

    print("running MIXED (spectral/dealiased psi_1 + LOCAL corrected psi_2) -- isolates whether "
         "the shared P_ratio bias comes from psi_1's own local-gradient discretization...",
         flush=True)
    delta_final_mixed = run_from_2lpt(psi_1_de, psi_2_lo)
    delta_final_mixed.block_until_ready()
    print(f"  done, {time.time() - t0:.1f}s", flush=True)

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    kmag_full = onp.sqrt(sum(onp.asarray(k) ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    k_nyq = onp.pi * RES / BOXSIZE
    k_gate = k_nyq / 2.0

    f_de = onp.fft.rfftn(onp.asarray(delta_final_de))
    f_lo = onp.fft.rfftn(onp.asarray(delta_final_lo))
    f_zd = onp.fft.rfftn(onp.asarray(delta_final_zd))
    f_mixed = onp.fft.rfftn(onp.asarray(delta_final_mixed))
    P_de = onp.abs(f_de) ** 2
    P_lo = onp.abs(f_lo) ** 2
    P_zd = onp.abs(f_zd) ** 2
    P_mixed = onp.abs(f_mixed) ** 2
    cross_lo = f_lo * onp.conj(f_de)
    cross_zd = f_zd * onp.conj(f_de)
    cross_mixed = f_mixed * onp.conj(f_de)

    result = {"gate": "G6 (2LPT-only variable)", "res": RES, "boxsize": BOXSIZE, "n_p": N_P,
             "mu_split": MU_SPLIT, "phi2_gain_c1": c1, "phi2_gain_c2": c2, "bands": {}}
    for label, mask in [("k<0.1", (kmag_full > 0) & (kmag_full < 0.1)),
                       ("k<=k_Nyq/2", (kmag_full > 0) & (kmag_full <= k_gate))]:
        r_lo, p_lo = aggregate_ratio(P_lo, P_de, cross_lo, mask)
        r_zd, p_zd = aggregate_ratio(P_zd, P_de, cross_zd, mask)
        r_mx, p_mx = aggregate_ratio(P_mixed, P_de, cross_mixed, mask)
        print(f"\n{label}: local-2LPT(corrected) vs dealiased  1-r={r_lo:.4e}  "
             f"P_ratio-1={p_lo:.4e}", flush=True)
        print(f"{label}: Zel'dovich-only vs dealiased          1-r={r_zd:.4e}  "
             f"P_ratio-1={p_zd:.4e}", flush=True)
        print(f"{label}: MIXED (spectral psi_1+local psi_2)    1-r={r_mx:.4e}  "
             f"P_ratio-1={p_mx:.4e}", flush=True)
        result["bands"][label] = dict(local_2lpt_vs_dealiased=dict(one_minus_r=r_lo,
                                                                    p_ratio_m1=p_lo),
                                      zeldovich_vs_dealiased=dict(one_minus_r=r_zd,
                                                                  p_ratio_m1=p_zd),
                                      mixed_specpsi1_localpsi2_vs_dealiased=dict(
                                          one_minus_r=r_mx, p_ratio_m1=p_mx))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "g6_2lpt_variable.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
