"""Domain-expert critique, item 3: is unroll=8's own accuracy cost (max|P_ratio-1| at k<=1.0
going 0.132->0.545 at res_pm=1024, from a 1e-13-in-float64-isolated-call scheduling change) real
float32 reassociation/chaos, or an m%unroll remainder-handling BUG in the scan that would persist
even at float64? A coherent AMPLITUDE divergence at essentially UNCHANGED phase (1-r~3e-6) is not
the signature of chaos (which scrambles phase) -- it looks like a systematic. Session 1's own
float64 check only tested an ISOLATED single `field_subcycle` call (no outer BullFrog chaos loop),
finding agreement to ~1e-13 -- it never checked the FULL end-to-end dynamical run at float64,
which is the actual discriminator: if the divergence VANISHES at float64, it is precision +
chaos-amplification (unroll=8 remains a real, if accuracy-scoped, lever); if it PERSISTS, unroll=8
has a genuine correctness bug and should not be recommended at all, at any precision.

res_pm=1024 float64 for the full 16-step dynamics is well past this project's own established
memory ceiling (confirmed directly: OOMs even a single isolated field_subcycle call at that
resolution/m).

**Correction, mid-investigation: the FIRST attempt at this test used `res_pm=RES_PARTICLE=512`
(MATCHED scaling) and found NO divergence at all (max|P_ratio-1|=1e-4, max(1-r)=2.5e-9) --
initially read as "the effect doesn't reproduce at smaller scale," but that config does not
actually match the ORIGINAL res_pm=1024 divergence's own setup, which used MESH-ONLY scaling
(particles fixed at RES_PARTICLE=512^3, force MESH independently at res_pm=1024, per
`quijote_meshres_sweep_run.py`'s own established convention -- the ACTUAL production baseline).
Retested with `res_pm` decoupled from `RES_PARTICLE` (mesh-only scaling) at `res_pm=768`
(still float64-tractable, unlike 1024) to check for a partial/intermediate effect before
concluding anything about scale-dependence.**
"""
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ

from hyppm import driver as hyppm_driver
from hyppm import hyperbolic, forcesplit

from abacus_realphase_wholebox_vs_abacus_res768 import (
    deconvolve_full, power_and_cross, scatter_batched, run_no_split_lowmem_fp32safe,
)
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR, build_quijote_true_field, K_NYQ,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RES_PM = int(sys.argv[1]) if len(sys.argv) > 1 else 512


def run_dynamics(dtype_num, subcycle_unroll):
    """Reuses `run_no_split_lowmem_fp32safe` directly (the already memory-debugged driver this
    project's own F.5 sweep already validated at res_pm=768/RES_PARTICLE=512, float32) instead of
    a hand-rolled reimplementation -- an earlier hand-rolled version of this function hit repeated,
    reproducible OOMs at res_pm=768 that this direct reuse does not."""
    dtype = getattr(jnp, f"float{dtype_num}")
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q = jnp.asarray(q_grid.reshape(-1, 3), dtype=dtype)
    grad_phi_ini = jnp.asarray(gp_grid.reshape(-1, 3), dtype=dtype)
    gm = dtype(0.0)
    n_part = q.shape[0]

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    batch_size = max(1, n_part // 8) if RES_PM > RES_PARTICLE else n_part

    out = run_no_split_lowmem_fp32safe(cosmo, q, grad_phi_ini, gm, BOXSIZE_SUPER, RES_PM, A_INI,
                                       A_END, N_P, cs=CS, tau=tau, dtype_num=dtype_num, worder=2,
                                       check_momentum=False, batch_size=batch_size,
                                       subcycle_unroll=subcycle_unroll)
    return onp.asarray(out["pos"])


def analyze(pos, label, delta_ref=None):
    # Standing rule: match the analysis mesh to the ACTUAL particle count (RES_PARTICLE), never
    # to whatever res_pm the dynamics used internally -- there are only RES_PARTICLE^3 real
    # particles regardless of the field-solve mesh, and `build_quijote_true_field`'s own
    # `delta_ref` is built at RES_PARTICLE too.
    n_part = RES_PARTICLE ** 3
    delta = onp.asarray(scatter_batched(jnp.asarray(pos, dtype=jnp.float64), n_part,
                                        RES_PARTICLE, BOXSIZE_SUPER, 64, 2, n_part // 4))
    delta_deconv = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    if delta_ref is not None:
        k, Pa, Pb, r, nm = power_and_cross(delta_deconv.astype(onp.float64),
                                           delta_ref.astype(onp.float64), BOXSIZE_SUPER,
                                           n_bins=RES_PARTICLE // 2)
        ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
        band = (nm > 0) & (k <= 1.0)
        dev = onp.abs(ratio[band] - 1)
        i_w = onp.nanargmax(dev)
        print(f"  [{label}] vs ref: k<=1.0 max|P_ratio-1|={dev[i_w]:.4f} at k={k[band][i_w]:.4f}, "
             f"max(1-r)={onp.nanmax(1-r[band]):.3e}", flush=True)
    return delta_deconv


def main():
    t0 = time.time()
    delta_truth = build_quijote_true_field()

    print(f"=== unroll=8 precision-vs-bug check, res_pm={RES_PM} (RES_PARTICLE={RES_PARTICLE}) ===", flush=True)

    print("\n--- float32 ---", flush=True)
    t1 = time.time()
    pos_u1_32 = run_dynamics(32, 1)
    print(f"  unroll=1 fp32 dynamics: {time.time()-t1:.1f}s", flush=True)
    t1 = time.time()
    pos_u8_32 = run_dynamics(32, 8)
    print(f"  unroll=8 fp32 dynamics: {time.time()-t1:.1f}s", flush=True)

    d_u1_32 = analyze(pos_u1_32, "fp32 unroll=1", delta_truth)
    d_u8_32 = analyze(pos_u8_32, "fp32 unroll=8", delta_truth)
    k, Pa, Pb, r, nm = power_and_cross(d_u1_32.astype(onp.float64), d_u8_32.astype(onp.float64),
                                       BOXSIZE_SUPER, n_bins=RES_PARTICLE // 2)
    ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
    band = (nm > 0) & (k <= 1.0)
    dev = onp.abs(ratio[band] - 1)
    i_w = onp.nanargmax(dev)
    print(f"  fp32 unroll=1 vs unroll=8 (each other): max|P_ratio-1|={dev[i_w]:.4f} at "
         f"k={k[band][i_w]:.4f}, max(1-r)={onp.nanmax(1-r[band]):.3e}", flush=True)

    print("\n--- float64 (same schedule, same everything, only dtype changes) ---", flush=True)
    t1 = time.time()
    pos_u1_64 = run_dynamics(64, 1)
    print(f"  unroll=1 fp64 dynamics: {time.time()-t1:.1f}s", flush=True)
    t1 = time.time()
    pos_u8_64 = run_dynamics(64, 8)
    print(f"  unroll=8 fp64 dynamics: {time.time()-t1:.1f}s", flush=True)

    d_u1_64 = analyze(pos_u1_64, "fp64 unroll=1", delta_truth)
    d_u8_64 = analyze(pos_u8_64, "fp64 unroll=8", delta_truth)
    k, Pa, Pb, r, nm = power_and_cross(d_u1_64.astype(onp.float64), d_u8_64.astype(onp.float64),
                                       BOXSIZE_SUPER, n_bins=RES_PARTICLE // 2)
    ratio = onp.where(Pb > 0, Pa / Pb, onp.nan)
    band = (nm > 0) & (k <= 1.0)
    dev = onp.abs(ratio[band] - 1)
    i_w = onp.nanargmax(dev)
    print(f"  fp64 unroll=1 vs unroll=8 (each other): max|P_ratio-1|={dev[i_w]:.4f} at "
         f"k={k[band][i_w]:.4f}, max(1-r)={onp.nanmax(1-r[band]):.3e}", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
