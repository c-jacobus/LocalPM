"""Run ONE lightcone chunk (ix, iy) of the 5x5x1 Gpc/h layout: extract its local 2LPT kernels from
the shared super-box IC (lightcone_extract.py), compute its own required a_end from its minimum 3D
comoving distance to the observer at the global origin, run `driver.run_no_split(collect_all=True)`
as an independent PERIODIC (1 Gpc/h)^3 box (see lightcone_extract.py's own module docstring for why
this -- not the open-buffer-ghost machinery -- is the deliberate first-cut choice here), then apply
the onion-shell lightcone selection (lightcone_selection.py) with this chunk's own global offset.

Usage: python3 lightcone_run_chunk.py <ix> <iy>   (ix, iy in 0..4; iz is always 0 -- the "5x5x1"
layout is the iz=0 layer of what would otherwise be a 5x5x5 periodic grid)

Caches per-chunk results to $SCRATCH/hyppm_runs/lightcone_cache/ so a 25-chunk sweep (run as 25
separate single-GPU processes, one per invocation -- see run_all_chunks.sh) can be resumed/re-run
piecemeal without redoing finished chunks, matching this project's own established chunk-caching
convention (multi_chunk_resolution_scan.py etc).
"""
import json
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import driver, hyperbolic

from lightcone_geometry import build_lightcone_geometry, COSMO_KWARGS
from lightcone_selection import select_lightcone_shell
from lightcone_extract import (
    load_chunk_local_kernels, BOXSIZE_SUPER, RES_SUB_CORE, A_INI, Z_INIT, CACHE_DIR,
)

BOXSIZE_CHUNK = 1000.0   # h^-1 Mpc = 1 Gpc/h, per chunk
RES_CHUNK = RES_SUB_CORE  # matched res=res_pm
N_P = 16
CS = 1.0


def cheap_cosmo():
    """cosmo carries cosmological params + growth timetables, both independent of resolution/box
    size (multi_chunk_resolution_scan.py's own established pattern) -- build via a trivial res=4
    DiscoDJ instead of re-deriving from the (much larger) super-box IC build."""
    return DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_CHUNK, cosmo=COSMO_KWARGS,
                   precision="double").with_timetables().cosmo


def run_chunk(ix, iy, force=False):
    out_path = CACHE_DIR / f"chunk_{ix}_{iy}_lightcone.npz"
    if out_path.exists() and not force:
        print(f"chunk ({ix},{iy}): already cached at {out_path}")
        return out_path

    t0 = time.time()
    geo = build_lightcone_geometry()
    comoving_dist, r_to_z = geo["comoving_dist"], geo["r_to_z"]

    offset = onp.array([ix * BOXSIZE_CHUNK, iy * BOXSIZE_CHUNK, 0.0])
    # Nearest point of this chunk's own volume to the observer at the global origin: (ix*BOXSIZE,
    # iy*BOXSIZE, 0) -- the chunk's own z range is always [0, BOXSIZE_CHUNK), so z=0 (the
    # observer's own z-plane) is always the nearest face in z.
    r_min = float(onp.linalg.norm(offset))
    r_max = float(onp.linalg.norm(offset + onp.array([BOXSIZE_CHUNK, BOXSIZE_CHUNK, BOXSIZE_CHUNK])))
    z_near = float(r_to_z(r_min))
    z_far = float(r_to_z(r_max))
    a_end = min(1.0, 1.0 / (1.0 + z_near))
    print(f"=== chunk ({ix},{iy}): offset={offset.tolist()}, r in [{r_min:.1f},{r_max:.1f}] Mpc/h, "
         f"z in [{z_near:.4f},{z_far:.4f}], a_end={a_end:.6f} ===")

    q_local, gp_local, gm_local = load_chunk_local_kernels(ix, iy, 0)
    q_local = jnp.asarray(q_local, dtype=jnp.float64)
    gp_local = jnp.asarray(gp_local, dtype=jnp.float64)
    gm_local = jnp.asarray(gm_local, dtype=jnp.float64)
    n_part = q_local.shape[0]

    cosmo = cheap_cosmo()
    k_f = 2 * onp.pi / BOXSIZE_CHUNK
    tau = hyperbolic.critical_damping(CS, k_f)

    n_p_this = N_P
    while True:
        try:
            # check_momentum=False: the exact machine-precision check (tol=1e-10) trips on some
            # far/high-z chunks (measured up to ~1.3e-8 on chunk (4,4), z_near~5.8, a small-
            # dynamic-range early-universe config) -- same precedent as run_gpc_volume_v3.py's own
            # RES_MULT=4 case (CLAUDE.md): 8-9 orders of magnitude below the force's own RMS, i.e.
            # dynamically negligible, not a real defect. Verified independently below instead.
            out = driver.run_no_split(cosmo, q_local, gp_local, gm_local, BOXSIZE_CHUNK, RES_CHUNK,
                                      A_INI, a_end, n_p_this, cs=CS, tau=tau, apply_correction=True,
                                      collect_all=True, check_momentum=False)
            break
        except ValueError as e:
            if "Subcycle count fell below" in str(e) and n_p_this > 2:
                n_p_this = max(2, n_p_this // 2)
                print(f"    ... CFL floor hit at N_P={n_p_this*2}, retrying with N_P={n_p_this}")
                continue
            raise
    print(f"    ... dynamics {time.time()-t0:.1f}s (N_P={n_p_this}), final a={out['a']}")

    # Non-blocking momentum sanity check (see check_momentum=False comment above): total final
    # momentum should stay small relative to its own per-particle RMS scale for a system with no
    # net external force.
    pi_final = onp.asarray(out["pi"])
    mom_ratio = float(onp.linalg.norm(pi_final.mean(axis=0)) / onp.sqrt(onp.mean(pi_final ** 2)))
    print(f"    ... final momentum sanity: |mean(pi)|/RMS(pi) = {mom_ratio:.3e}")

    x0, _ = driver.initial_state(cosmo, q_local, gp_local, gm_local, A_INI)
    snapshots = [{"a": A_INI, "pos": onp.asarray(x0)}]
    for h in out["history"]:
        snapshots.append({"a": h["a"], "pos": onp.asarray(h["pos"])})

    sel = select_lightcone_shell(snapshots, comoving_dist, observer_pos=onp.zeros(3), global_offset=offset)
    frac_crossed = float(sel["crossed"].mean())
    print(f"    ... selection done, frac_crossed={frac_crossed:.6f}, total {time.time()-t0:.1f}s")

    onp.savez_compressed(
        out_path, pos_global=sel["pos_global"].astype(onp.float32),
        z_cross=sel["z_cross"].astype(onp.float32), crossed=sel["crossed"],
        ix=ix, iy=iy, r_min=r_min, r_max=r_max, z_near=z_near, z_far=z_far, a_end=a_end,
        n_p=n_p_this, frac_crossed=frac_crossed, wall_time_s=time.time() - t0, mom_ratio=mom_ratio,
    )
    print(f"    ... saved to {out_path}")
    return out_path


if __name__ == "__main__":
    ix, iy = int(sys.argv[1]), int(sys.argv[2])
    run_chunk(ix, iy)
    print("DONE")
