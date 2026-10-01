"""Session-2, third follow-up critique, priority #4: 'the chain is hyperbolic relaxation ->
fft_poisson_solve+operators.gradient -> DISCO-DJ spectral. You compared legs two and three.
Relaxation-vs-operator at the same positions is the same cost and closes that gap.'

At the baseline model's own real z=0 density (`model_pos_respm1024.npy`, RES_PM=1024 -- a genuinely
collapsed, production-scale configuration, not a toy/synthetic one), compares:
(a) the EXACT discrete-operator target: `phi_target = hyppm_driver.fft_poisson_solve(delta,
    boxsize)` (leg 2 of the chain, already used as "ours" in the earlier force comparison).
(b) the ACTUAL relaxation this project's own dynamics runs every BullFrog step:
    `hyppm_driver.field_subcycle(...)`, cold-started (phi=phi_prev=0) and run for `m_n`/`deta_n`
    taken from this SAME config's own real schedule (the LAST BullFrog step's own values -- by
    N_P=16 the schedule's own `m_n` has settled to its steady late-time value, the representative
    "already relaxed" regime this project's own established `2.4e-7` claim was made in, but never
    before checked at THIS resolution against a REAL collapsed density).

k-resolved r(k)/P_ratio via `hyppm.diagnostics`, reported with particular attention near this
mesh's own Nyquist (per the critique's own suggestion that an under-converged high-k solve would
hide behind every low-k validation already on record).
"""
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import driver as hyppm_driver, hyperbolic
from hyppm.diagnostics import cross_correlation_coefficient, transfer_function

from abacus_realphase_wholebox_vs_abacus_res768 import scatter_batched
from quijote_realphase_wholebox_compare import QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES_PM = 1024


def main():
    pos = onp.load(CACHE_DIR / "model_pos_respm1024.npy").astype(onp.float32)
    n_part = pos.shape[0]
    assert n_part == RES_PARTICLE ** 3
    pos_j = jnp.asarray(pos)
    boxsize = BOXSIZE_SUPER
    dx = boxsize / RES_PM

    delta = scatter_batched(pos_j, n_part, RES_PM, boxsize, 32, 2, batch_size=n_part // 8)
    print("[a] delta (CIC density at baseline z=0 positions) computed", flush=True)

    phi_target = hyppm_driver.fft_poisson_solve(delta, boxsize).astype(jnp.float32)
    print("[a] phi_target (exact discrete-operator elliptic solve) computed", flush=True)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    schedule = hyppm_driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=32)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / boxsize))
    m_n, deta_n = hyppm_driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)
    m_last, deta_last = int(m_n[-1]), float(deta_n[-1])
    print(f"[b] using this config's own real LATE-schedule substep count m_n={m_last}, "
         f"deta={deta_last:.4e} (the 'already relaxed' regime)", flush=True)

    zeros = jnp.zeros_like(delta)
    # unroll=1 (not field_subcycle's own default unroll=8): a fresh, one-off call at RES_PM=1024
    # with the default unroll hung for 18+ minutes at 0% GPU utilization (a cold XLA compile of a
    # very large unrolled loop body, never finishing in reasonable time) -- `stencil_pm_driver_
    # gated.py`'s own production driver already overrides this exact default to `unroll=1` for
    # precisely this reason (large mesh, one-off/non-amortized compile), reused here.
    phi_relaxed, _ = hyppm_driver.field_subcycle(zeros, zeros, delta, dx, deta_last, CS, tau,
                                                 m_last, unroll=1)
    phi_relaxed = phi_relaxed.astype(jnp.float32)
    print("[b] phi_relaxed (actual hyperbolic relaxation, cold-started) computed", flush=True)
    del delta, zeros
    import gc
    gc.collect()

    phi_target_np = onp.asarray(phi_target, dtype=onp.float32)
    phi_relaxed_np = onp.asarray(phi_relaxed, dtype=onp.float32)
    del phi_target, phi_relaxed
    gc.collect()

    n_bins = RES_PM // 2
    k, r_k, nm = cross_correlation_coefficient(phi_relaxed_np, phi_target_np, boxsize, n_bins)
    _, T_k, _ = transfer_function(phi_relaxed_np, phi_target_np, boxsize, n_bins)
    valid = nm > 0
    k_v, r_v, T_v = k[valid], r_k[valid], T_k[valid]
    k_nyq = onp.pi * RES_PM / boxsize

    print(f"\n{'k':>8} {'k/k_Nyq':>8} {'1-r':>12} {'T-1':>10}")
    for kk, rr, tt in zip(k_v, r_v, T_v):
        print(f"{kk:8.4f} {kk / k_nyq:8.4f} {1 - rr:12.3e} {tt - 1:10.4f}")

    for kmax in (0.1, 0.3, 0.5, 1.0, k_nyq):
        band = k_v <= kmax
        if not onp.any(band):
            continue
        print(f"\nk<={kmax:.4f}: max(1-r)={onp.nanmax(1 - r_v[band]):.3e}, "
             f"max|T-1|={onp.nanmax(onp.abs(T_v[band] - 1)):.4f}")

    onp.savez(RESULTS_DIR / "relaxation_vs_operator_check.npz", k=k_v, r=r_v, T=T_v)
    print(f"\nSaved {RESULTS_DIR / 'relaxation_vs_operator_check.npz'}")
    print("DONE")


if __name__ == "__main__":
    main()
