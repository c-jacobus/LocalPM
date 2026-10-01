"""Runs the pair-force-corrected dynamics for ONE res_pm with an EXPLICIT (c1, c2) pair passed on
the command line, writing to a separate `_v2` cache path so the original [0.7,2.5]-fit-domain
results (`delta_pairforce_corrected_respm{res_pm}.npy`) are not overwritten. Used to test the
[1.0,4.0]-fit-domain refit (per direct user critique: a 2-parameter real-space fit trades a large
error at small r for a modest gain at intermediate r, and the c2*laplacian(delta) term grows the
force correction as k^2 -- maximal near Nyquist, where phase information is most fragile) without
losing the original run's own cached fields.
"""
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic

from abacus_realphase_wholebox_vs_abacus_res768 import deconvolve_full, scatter_batched
from run_no_split_pairforce_corrected import run_no_split_lowmem_fp32safe_corrected
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

OUT_CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/pairforce_corrected_meshres")
OUT_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def run_corrected_v2(res_pm, c1, c2, tag, force=False):
    out_path = OUT_CACHE_DIR / f"delta_pairforce_corrected_{tag}_respm{res_pm}.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)

    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)
    del q_grid, gp_grid
    n_part = RES_PARTICLE ** 3

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    batch_size = None if res_pm <= RES_PARTICLE else max(1, n_part // 8)

    print(f"\n=== pair-force-corrected [{tag}] dynamics: res_pm={res_pm}, c1={c1:.6e}, "
         f"c2={c2:.6e} ===", flush=True)
    out = run_no_split_lowmem_fp32safe_corrected(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, res_pm,
                                                 A_INI, A_END, N_P, c1, c2, cs=CS, tau=tau,
                                                 dtype_num=32, check_momentum=True,
                                                 batch_size=batch_size)
    pos = onp.asarray(out["pos"])
    print(f"... dynamics done in {time.time()-t0:.1f}s", flush=True)

    delta = onp.asarray(scatter_batched(pos, n_part, RES_PARTICLE, BOXSIZE_SUPER, 64, 2,
                                        batch_size=n_part // 4))
    mass_total = float((delta + 1.0).sum())
    rel_err = abs(mass_total - n_part) / n_part
    print(f"MASS AUDIT: sum(1+delta)={mass_total:.6f} (expect {n_part}), rel_err={rel_err:.3e}",
         flush=True)
    assert rel_err < 1e-8, "mass audit FAILED"

    delta_dc = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    onp.save(out_path, delta_dc.astype(onp.float32))
    print(f"Saved {out_path}, total {time.time()-t0:.1f}s", flush=True)
    return delta_dc


if __name__ == "__main__":
    res_pm = int(sys.argv[1])
    c1 = float(sys.argv[2])
    c2 = float(sys.argv[3])
    tag = sys.argv[4]
    run_corrected_v2(res_pm, c1, c2, tag)
    print("DONE", flush=True)
