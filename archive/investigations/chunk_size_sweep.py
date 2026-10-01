"""What chunk size should a multi-Gpc box use at `k_max = 0.6`?

Two things fight, and until now only one of them was measured.

**Cost.** For a fixed PHYSICAL buffer `b`, tiling a box into cores of side `L_core` processes
`RES^3 (1 + 2 b / L_core)^3` cells -- the buffer is pure overhead and it grows fast as the cores
shrink. `CLAUDE.md` already records the factor (`2.85x` at `res_core=144` vs `1.88x` at `256`,
both `buf=30`) and the recommendation that follows ("prefer fewer, BIGGER chunks").

**Memory.** Per-chunk gradient memory scales like `NL^3` and sets the LARGEST chunk that fits,
hence the SMALLEST usable chunk count. That ceiling just moved: the `lax.scan` step loop
(`hyppm.bullfrog`) took the per-chunk gradient at `RES=512`/`304^3` from `26.90` to `9.94 GiB`,
so the whole trade-off has to be re-priced.

The optimum is therefore the smallest chunk count whose per-chunk gradient still fits, and the
question for a multi-Gpc box is which `N_CHUNK` that is -- at a fixed `dx` (this project's
`1.953 Mpc/h` production convention) a 4 Gpc/h box is `RES=2048` and chunking is not optional.

This script measures the memory side exactly, compile-only, so it needs no GPU of its own and
does not perturb a running job; the cost side is arithmetic on top of it. Accuracy is deliberately
NOT swept here: at `k = 0.6` the wavelength is `10 Mpc/h`, three orders of magnitude below any
core considered, and the long-wavelength channel is now carried by the whole-box elliptic solves
rather than by the patch -- so chunk size is not expected to move `r(k)` in this band, and the
already-running `k=0.6` arms measure that directly at `N_CHUNK=2`.

Usage: CS_RES=512 CS_BUFMPC=47 python3 chunk_size_sweep.py
"""
import json
import os
from pathlib import Path

import numpy as onp

RES_G = int(os.environ.get("CS_RES", 512))
BUF_MPC = float(os.environ.get("CS_BUFMPC", 47.0))     # physical buffer held FIXED across the sweep
BOX = float(os.environ.get("CS_BOX", 1000.0))
N_CHUNKS = [int(v) for v in os.environ.get("CS_NCHUNKS", "1,2,4,8").split(",")]
N_P = int(os.environ.get("CS_NP", 8))
DEVICE_GIB = float(os.environ.get("CS_DEVICE_GIB", 38.0))   # usable per-GPU budget
# A chunk does not get the whole device: the whole-box elliptic fields (`psi1`, the HEFT weight,
# and the operator meshes the VJP retains) are resident on the device that holds them, and the
# assembled model, cotangent and data are too. Measured at RES=512/float32 this is ~6 GiB, and it
# is why the unrolled loop's nominal `27.74 GiB` still OOM'd in the real run -- the failing
# allocation was 16.33 GiB, i.e. a peak, not the average.
GLOBALS_GIB = float(os.environ.get("CS_GLOBALS_GIB", 6.0))
OUT = Path(os.environ.get("HYPPM_OUT", "../results"))

os.environ.setdefault("CA_RES", str(RES_G))
os.environ.setdefault("CA_F32", "1")
os.environ.setdefault("CA_CHUNK", os.environ.get("CS_CHUNK", "100000"))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
import chunk_infer_anneal as CA
from hyppm import bullfrog
from discodj import DiscoDJ

GIB = 1024 ** 3


def per_chunk_gib(cosmo, n_chunk, buf_cells, step_loop):
    """Compiled temp+args+output for ONE chunk's gradient, at this decomposition."""
    CA.N_CHUNK = n_chunk
    CA.BUF = buf_cells
    CA.NC = RES_G // n_chunk
    CA.NL = CA.NC + 2 * buf_cells
    CA.BOX_L = CA.NL * CA.DX
    CA.STEP_LOOP = step_loop
    fwd = CA.make_patch_dynamics(cosmo, N_P)
    psi1 = jnp.zeros((CA.NL,) * 3 + (3,), dtype=CA.PDT)
    W = jnp.zeros((CA.NL,) * 3, dtype=CA.PDT)
    cot = jnp.zeros((CA.NC,) * 3)

    def core_dot(p, w):
        return jnp.sum(fwd(p, w) * cot)

    m = jax.jit(jax.grad(core_dot, argnums=(0, 1))).lower(psi1, W).compile().memory_analysis()
    return (getattr(m, "temp_size_in_bytes", 0) + getattr(m, "argument_size_in_bytes", 0)
            + getattr(m, "output_size_in_bytes", 0)) / GIB


def main():
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    dx = BOX / RES_G
    buf_cells = max(int(round(BUF_MPC / dx)), 1)
    sched = bullfrog.resolve(cosmo, hc.A_INI, 1.0, N_P, dx, 1.0)
    print(f"=== chunk-size sweep: {RES_G}^3 / {BOX:.0f} Mpc, dx={dx:.4f}, "
          f"buffer held at {buf_cells * dx:.1f} Mpc ({buf_cells} cells), N_P={N_P} ===", flush=True)
    print(f"    substeps per chunk = {sched.total_substeps} (set by dx and elapsed time, "
          f"NOT by chunk size)", flush=True)
    print(f"\n{'N_chunk':>8} {'L_core':>8} {'NL':>5} {'overhead':>9} {'loop GiB':>9} "
          f"{'scan GiB':>9} {'fits?':>6} {'rel cost':>9}", flush=True)

    rows = []
    for nc in N_CHUNKS:
        if RES_G % nc:
            continue
        NC = RES_G // nc
        NL = NC + 2 * buf_cells
        overhead = (1 + 2 * buf_cells / NC) ** 3
        try:
            g_loop = per_chunk_gib(cosmo, nc, buf_cells, "loop")
        except Exception as e:
            g_loop = float("nan")
        try:
            g_scan = per_chunk_gib(cosmo, nc, buf_cells, "scan")
        except Exception as e:
            g_scan = float("nan")
        budget = DEVICE_GIB - GLOBALS_GIB
        fits = "yes" if g_scan <= budget else "NO"
        rows.append(dict(n_chunk=nc, n_cores=nc ** 3, L_core=NC * dx, NL=NL,
                         overhead=overhead, gib_loop=g_loop, gib_scan=g_scan,
                         fits_scan=bool(g_scan <= DEVICE_GIB - GLOBALS_GIB)))
        print(f"{nc:8d} {NC*dx:7.1f}M {NL:5d} {overhead:8.3f}x {g_loop:8.2f}G {g_scan:8.2f}G "
              f"{fits:>6} {overhead:8.3f}x", flush=True)

    ok = [r for r in rows if r["fits_scan"]]
    print("", flush=True)
    if ok:
        best = min(ok, key=lambda r: r["overhead"])
        print(f"    best that fits ({DEVICE_GIB:.0f} - {GLOBALS_GIB:.0f} GiB/GPU): N_chunk={best['n_chunk']} "
              f"({best['n_cores']} cores of {best['L_core']:.0f} Mpc), "
              f"overhead {best['overhead']:.3f}x, {best['gib_scan']:.2f} GiB/chunk", flush=True)
        loop_ok = [r for r in rows if r["gib_loop"] <= DEVICE_GIB - GLOBALS_GIB]
        if loop_ok:
            b2 = min(loop_ok, key=lambda r: r["overhead"])
            print(f"    with the UNROLLED loop it would have been N_chunk={b2['n_chunk']} "
                  f"(overhead {b2['overhead']:.3f}x) -- the scan step loop buys "
                  f"{b2['overhead']/best['overhead']:.2f}x less buffer overhead", flush=True)
        else:
            print("    with the UNROLLED loop NO chunk count in this sweep fits", flush=True)

    # what this implies for bigger boxes at the same dx and the same per-chunk memory ceiling
    print(f"\n    extrapolation at fixed dx={dx:.3f} Mpc (same per-chunk footprint per core):",
          flush=True)
    print(f"{'box':>8} {'RES':>7} {'N_chunk':>8} {'cores':>7} {'overhead':>9} {'GPU-hours/grad':>15}",
          flush=True)
    if ok:
        best = min(ok, key=lambda r: r["overhead"])
        base_cores, base_L = best["n_cores"], best["L_core"]
        for box in (1000.0, 2000.0, 4000.0, 10000.0):
            res = int(round(box / dx))
            nc = max(int(round(box / base_L)), 1)
            cores = nc ** 3
            NCc = res // max(nc, 1)
            ov = (1 + 2 * buf_cells / max(NCc, 1)) ** 3
            # one chunk-gradient costs the same wherever it sits; count them
            rel = cores / base_cores
            print(f"{box:7.0f}M {res:7d} {nc:8d} {cores:7d} {ov:8.3f}x {rel:14.1f}x", flush=True)

    with open(OUT / f"chunk_size_sweep_{RES_G}.json", "w") as fh:
        json.dump(dict(res=RES_G, box=BOX, dx=dx, buf_cells=buf_cells, buf_mpc=buf_cells * dx,
                       n_p=N_P, device_gib=DEVICE_GIB, rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
