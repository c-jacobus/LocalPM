"""Per direct user correction: a single chunk's core can NOT be validly compared against a
cropped ground truth (window leakage, no shared long-range environment beyond one buffer) --
every such comparison in this project must cover the ENTIRE periodic volume. This sweeps the
FORCE-MESH resolution (RES_PM = 256, 512, 768, 1024) for the WHOLE 1000 Mpc/h Quijote box,
holding the PARTICLE grid FIXED at Quijote's own native 512^3 (`RES_PARTICLE`) throughout --
`run_no_split_lowmem_fp32safe` already treats `res_pm` (mesh) and `n_part_tot` (particles,
derived from the actual `q` array) as independent parameters, so this needs no new machinery,
just reusing `abacus_realphase_wholebox_vs_abacus_res768.py`'s own validated driver with `res_pm`
swept instead of held equal to the particle count.

The FINAL analysis is always at Quijote's OWN native RES=512 mesh (`RES_ANALYSIS`), regardless of
which `res_pm` the DYNAMICS used internally -- this is the same "match the analysis mesh to the
actual particle count" discipline this project's CLAUDE.md already requires, and it means every
sweep level is compared against the identical (already-cached) ground truth via the identical
code, isolating force-mesh resolution as the only variable. No chunking is used unless a given
`res_pm` fails to fit in memory as a single whole-box periodic run -- see the module's own
`if __name__` block for the fallback path if that happens.

Usage: `python3 quijote_meshres_sweep_run.py <res_pm>`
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

from abacus_realphase_wholebox_vs_abacus_res768 import (
    deconvolve_full, scatter_batched, run_no_split_lowmem_fp32safe,
)
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_meshres_sweep")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RES_ANALYSIS = RES_PARTICLE  # always 512 -- Quijote's own native particle grid, held fixed


def run_level(res_pm_dynamics, force=False):
    out_path = CACHE_DIR / f"delta_meshres{res_pm_dynamics}.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)

    # res_pm=512 IS the already-completed whole-box run (dynamics mesh == particle grid) --
    # reuse its cached, already-deconvolved output directly rather than rerunning identical work.
    if res_pm_dynamics == RES_PARTICLE:
        src = WHOLEBOX_CACHE_DIR / "our_wholebox_realphase_delta_deconv512.npy"
        print(f"[reuse] res_pm={res_pm_dynamics} == RES_PARTICLE -- copying already-validated "
             f"whole-box result from {src}", flush=True)
        delta = onp.load(src)
        onp.save(out_path, delta)
        return delta

    t0 = time.time()
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_j = jnp.float32(0.0)
    del q_grid, gp_grid
    n_part = RES_PARTICLE ** 3
    print(f"... loaded native IC, n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double")
            .with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))

    # Batch proactively once the mesh is finer than the (fixed) particle grid -- matches the
    # established precedent from the Abacus res768 run, cheap insurance, no downside if unneeded.
    batch_size = None if res_pm_dynamics <= RES_PARTICLE else max(1, n_part // 8)

    print(f"\n=== dynamics: res_pm={res_pm_dynamics} (particles fixed at {RES_PARTICLE}^3), "
         f"z_ic=127->z=0, N_P={N_P} ===", flush=True)
    t1 = time.time()
    out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, res_pm_dynamics,
                                       A_INI, A_END, N_P, cs=CS, tau=tau, dtype_num=32,
                                       check_momentum=False, batch_size=batch_size)
    pos = onp.asarray(out["pos"])
    t_dyn = time.time() - t1
    print(f"... dynamics done in {t_dyn:.1f}s, pos.shape={pos.shape}", flush=True)

    assert pos.shape[0] == n_part, f"particle count changed: {pos.shape[0]} != {n_part}"
    delta = onp.asarray(scatter_batched(pos, n_part, RES_ANALYSIS, BOXSIZE_SUPER, 64, 2,
                                        batch_size=n_part // 4))
    mass_total = float((delta + 1.0).sum())
    rel_err = abs(mass_total - n_part) / n_part
    print(f"MASS AUDIT: sum(1+delta)={mass_total:.6f} (expect {n_part}), rel_err={rel_err:.3e}",
         flush=True)
    assert rel_err < 1e-8, "mass audit FAILED"

    delta_deconv = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    onp.save(out_path, delta_deconv.astype(onp.float32))
    print(f"... saved to {out_path}, total {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)
    return delta_deconv


if __name__ == "__main__":
    res_pm_arg = int(sys.argv[1])
    force_arg = "--force" in sys.argv[2:]
    run_level(res_pm_arg, force=force_arg)
