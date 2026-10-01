"""Session-2 follow-up critique, priority #3 (the decisive one): at the cached z=0 BASELINE
model positions (`model_pos_respm1024.npy`, plain CIC dynamics, no adaptive/gated corrections),
compute the acceleration TWO WAYS and report the k-resolved force ratio + cross-correlation:

(a) "the production LocalPM path" -- per CLAUDE.md's own standing rule ("any future comparison of
    a NEW force/solve architecture against 'the Eulerian mesh' must use OUR OWN current production
    force: `hyppm.driver`'s discrete Laplacian + 2nd-order gradient composite"), NOT DISCO-DJ's own
    differently-configured native PM. `delta = scatter_batched(...)` (CIC) at RES_PM=1024, `phi =
    hyppm_driver.fft_poisson_solve(delta, boxsize)`, `acc_grid[ax] = -operators.gradient(phi, dx,
    axis=ax)`, then GATHERED at the actual particle positions (same `worder=2` CIC gather this
    project uses everywhere else). This is what `hyperbolic.step`'s own relaxation CONVERGES TO at
    this project's own relaxed operating point (N_p=6-16, established many sessions ago) -- not an
    approximation of a different force, the actual thing the dynamics uses once relaxed.
(b) DISCO-DJ's own native spectral PM force, `DiscoDJ.evaluate_acceleration(psi, method="pm",
    antialias=0, grad_kernel_order=4, laplace_kernel_order=0)` -- PER-PARTICLE (no
    `return_on_grid`), a pure function of the displacement field `psi=x-q_uniform` (verified
    elsewhere in this project to need no `dj._ics`/`dj._lpt` state at all).

Both are then per-particle (n_part,3) arrays sharing the IDENTICAL Lagrangian C-ordering as `pos`/
`q_flat` themselves (HC1's own already-verified convention) -- reshaping either to
(RES_PARTICLE,)*3+(3,) gives a well-defined LAGRANGIAN-space acceleration field, comparable via the
same k-resolved P(k)/r(k) machinery used throughout this project. This sidesteps a genuine, real
XLA autotuning wall hit on the first attempt (`return_on_grid=True` at RES_PM=1024 fails to
autotune a `(1024,1024,1024,3)` transpose -- "NOT_FOUND: No valid config found!", the SAME class of
environment-specific wall CLAUDE.md already documents at `res_pm=1152`; not a memory limit, not
fixable by `chunk_size`) -- and is cheaper besides (P(k)/r(k) analysis at `RES_PARTICLE=512`, not
`RES_PM=1024`).

A global FFT is explicitly permitted here (this is a diagnostic, not the hot dynamical loop) --
DISCO-DJ's own spectral solve is exactly the "banned in the hot path, fine as ground truth" tool
this project's own non-negotiables already carve out for one-off warm-starts/references.

k-resolved via `hyppm.diagnostics`'s existing scalar P(k)/cross-P(k) utilities, summed over the 3
vector components (equivalent to treating the vector field's own |A|^2 as the power) -- reuses
established code, no new FFT/binning logic.
"""
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import gather
from hyppm import driver as hyppm_driver
from hyppm.operators import gradient
from hyppm.diagnostics import power_spectrum, cross_power_spectrum

from abacus_realphase_wholebox_vs_abacus_res768 import scatter_batched
from quijote_realphase_wholebox_compare import QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES_PM = 1024  # this project's own established production force-mesh resolution


def main():
    print("=== LocalPM vs DISCO-DJ spectral force, k-resolved, at the baseline z=0 positions ===",
         flush=True)
    pos = onp.load(CACHE_DIR / "model_pos_respm1024.npy").astype(onp.float32)
    q_flat = onp.load(CACHE_DIR / "q_flat_512.npy").astype(onp.float32)
    n_part = pos.shape[0]
    assert n_part == RES_PARTICLE ** 3

    pos_j = jnp.asarray(pos)
    boxsize = BOXSIZE_SUPER
    dx = boxsize / RES_PM
    chunk = n_part // 8

    # (a) our own production force: CIC deposit -> FFT-Poisson -> local 2nd-order gradient, then
    # GATHERED at the particle positions (same CIC worder=2 gather used everywhere in production).
    delta = scatter_batched(pos_j, n_part, RES_PM, boxsize, 32, 2, batch_size=chunk)
    phi = hyppm_driver.fft_poisson_solve(delta, boxsize).astype(jnp.float32)
    del delta
    print("[ours] phi computed", flush=True)
    acc_ours_particle = jnp.stack([
        gather(-gradient(phi, dx, axis=ax), pos_j, n_part_tot=n_part, res=RES_PM, boxsize=boxsize,
              dtype_num=32, worder=2, chunk_size=chunk)
        for ax in range(3)
    ], axis=-1)
    acc_ours_grid = onp.asarray(acc_ours_particle, dtype=onp.float32).reshape(
        RES_PARTICLE, RES_PARTICLE, RES_PARTICLE, 3)
    del acc_ours_particle, phi
    print("[ours] gathered at particles, reshaped to Lagrangian grid", flush=True)

    # (b) DISCO-DJ's own native spectral PM force, PER-PARTICLE (no return_on_grid -- see module
    # docstring for why), at the SAME res_pm, precision="single" (float32).
    psi = pos - q_flat  # NOT wrapped -- DISCO-DJ's own evaluate_acceleration handles psi as a
                        # genuine displacement (small excursions only would need wrapping; this
                        # project's own established pattern, `lightcone_512_spectral_reference.py`,
                        # does not wrap either).
    dj = DiscoDJ(dim=3, res=RES_PARTICLE, boxsize=boxsize, cosmo=QUIJOTE_COSMO_KWARGS,
                precision="single")
    acc_discodj_particle = dj.evaluate_acceleration(jnp.asarray(psi), method="pm", antialias=0,
                                                   grad_kernel_order=4, laplace_kernel_order=0,
                                                   res_pm=RES_PM, worder=2, chunk_size=chunk)
    acc_discodj_grid = onp.asarray(acc_discodj_particle, dtype=onp.float32).reshape(
        RES_PARTICLE, RES_PARTICLE, RES_PARTICLE, 3)
    del acc_discodj_particle
    print("[discodj] acc computed at particles, reshaped to Lagrangian grid", flush=True)

    n_bins = RES_PARTICLE // 2
    P_ours = P_discodj = P_cross = 0.0
    k = nm = None
    for ax in range(3):
        k, p1, nm = power_spectrum(acc_ours_grid[..., ax], boxsize, n_bins)
        _, p2, _ = power_spectrum(acc_discodj_grid[..., ax], boxsize, n_bins)
        _, p12, _ = cross_power_spectrum(acc_ours_grid[..., ax], acc_discodj_grid[..., ax],
                                         boxsize, n_bins)
        P_ours = P_ours + p1; P_discodj = P_discodj + p2; P_cross = P_cross + p12
    with onp.errstate(divide="ignore", invalid="ignore"):
        r = P_cross / onp.sqrt(P_ours * P_discodj)
        ratio = onp.sqrt(P_discodj / P_ours)  # T(k)-like: sqrt(P_discodj/P_ours)
    valid = nm > 0
    k_v, r_v, ratio_v = k[valid], r[valid], ratio[valid]

    print(f"\n{'k':>8} {'r(k)':>10} {'ratio=sqrt(P_discodj/P_ours)':>28}")
    for kk, rr, rt in zip(k_v, r_v, ratio_v):
        print(f"{kk:8.4f} {rr:10.6f} {rt:28.4f}")

    for kmax in (0.1, 0.3, 0.5, 1.0):
        band = k_v <= kmax
        if not onp.any(band):
            continue
        dev = onp.abs(ratio_v[band] - 1)
        iw = onp.nanargmax(dev)
        print(f"\nk<={kmax}: max|ratio-1|={dev[iw]:.4f} at k={k_v[band][iw]:.4f}, "
             f"min r(k)={onp.nanmin(r_v[band]):.6f} at k={k_v[band][onp.nanargmin(r_v[band])]:.4f}")

    onp.savez(RESULTS_DIR / "force_compare_localpm_vs_discodj.npz", k=k_v, r=r_v, ratio=ratio_v,
             P_ours=P_ours[valid], P_discodj=P_discodj[valid])
    print(f"\nSaved {RESULTS_DIR / 'force_compare_localpm_vs_discodj.npz'}")
    print("DONE")


if __name__ == "__main__":
    main()
