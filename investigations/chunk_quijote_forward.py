"""The CHUNKED split-gravity forward model on the full 1 Gpc/h Quijote box: 2 x 2 x 2 chunks of 500 Mpc/h
(256^3 cores) with B-cell buffers, four at a time across the GPUs (jax.pmap), and the long range from
the analytic 2LPT field assembled from the chunks' core-owned deposits (chunk_hmc_mosaic.py's
machinery). Final core-owned particles are deposited onto the global 512^3 analysis grid, CIC-
deconvolved, and saved in the format `gravity_split_quijote.py compare/spectra` reads.

It is the chunked twin of that script's single-box `split2lpt` arm: same Quijote ICs (Zel'dovich
particles, psi_2 only in the 2LPT long range), a_ini = 1/128, N_P = 16. It differs only in the chunking
(open buffers; nothing periodic at the chunk scale) and in the TSC deposit/gather of the custom-VJP
primitives (the single-box arms use CIC).

    python chunk_quijote_forward.py [B]
"""
import json
import os
import sys
import time

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hyppm.lightcone import chunk_hmc_mosaic as M
from quijote_realphase_wholebox_compare import QUIJOTE_COSMO_KWARGS, A_INI, N_P, CACHE_DIR
from discodj import DiscoDJ
from hyppm.paint_gather import scatter_multi_scan

B = int(sys.argv[1]) if len(sys.argv) > 1 else 32
NC = int(sys.argv[2]) if len(sys.argv) > 2 else 2          # chunks per axis; 1 = the whole periodic box, B = 0
RES, BOX = 512, 1000.0
C = RES // NC
OUT = "/pscratch/sd/c/cjacobus/hyppm_runs/gravity_split_quijote"
M.N_P, M.A_INI = N_P, A_INI                       # the harness schedule (16 steps from z = 127)
DT = M.DT


def main():
    t0 = time.time()
    cosmo = DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=QUIJOTE_COSMO_KWARGS, precision="double").with_timetables().cosmo
    G = M.make_global(C, M.gf.load_pk(), cosmo, nz_chunks=NC, nxy_chunks=NC)
    CH = M.make_chunk(C, B, cosmo, G["sched"], G["src"])
    R, L = CH["raw"], CH["L"]
    shape = G["shape"]
    assert shape == (RES,) * 3
    gp = onp.load(f"{CACHE_DIR}/gp_grid_512.npy").astype(onp.float32)                  # psi_1, (512,512,512,3)
    p2g = onp.load(f"{OUT}/psi2_grid_512.npy").astype(onp.float32)                     # psi_2_ex
    chunks = [(cx, cy, cz) for cx in range(NC) for cy in range(NC) for cz in range(NC)]

    def idx(c):
        return [(c[a] * C - B + onp.arange(L)) % RES for a in range(3)]

    def window(f, c):                           # (RES,RES,RES,3) -> (L^3, 3) particle order
        ix, iy, iz = idx(c)
        return f[onp.ix_(ix, iy, iz)].reshape(-1, 3)

    # One-off forward: the 8 chunks run SEQUENTIALLY under plain jit on one GPU (this script's pmap
    # outputs came back with an unspecified sharding that neither onp.asarray nor per-shard access could
    # read, in jax 0.5.3; the HMC's pmap path is unaffected). Same computation per chunk.
    Q, OWN = jnp.asarray(CH["q_host"]), jnp.asarray(CH["own_host"])
    lpt = jax.jit(R["lpt_dep"])
    dens = onp.zeros((N_P,) + shape, onp.float32)
    for c in chunks:
        d_loc = onp.asarray(lpt(jnp.asarray(window(gp, c)), jnp.asarray(window(p2g, c)), Q, OWN))
        ix, iy, iz = idx(c)
        for k in range(N_P):
            dens[k][onp.ix_(ix, iy, iz)] += d_loc[k]
    dens -= 1.0
    print(f"2LPT long-range densities assembled ({time.time() - t0:.0f}s); mean {dens.mean():.2e}", flush=True)
    if NC == 1:
        return single_box(cosmo, R, L, gp, dens, t0)
    lfd = jax.jit(lambda d: M.lr.long_range_force_periodic(d, M.DX, F=4, alpha=1.8, order=5, n_v=2, n_dc=2))
    FLw = {c: onp.zeros((N_P, 3, L, L, L), onp.float32) for c in chunks}
    for k in range(N_P):
        F = onp.asarray(lfd(jnp.asarray(dens[k])))
        for c in chunks:
            ix, iy, iz = idx(c)
            FLw[c][k] = F[(slice(None),) + onp.ix_(ix, iy, iz)]
    del dens
    print(f"long-range force windows ready ({time.time() - t0:.0f}s)", flush=True)

    # per-chunk dynamics (ZA particle ICs: psi_2 enters only the long range, as the split2lpt arm)
    dyn = jax.jit(lambda p1, fl, q: R["dynamics"](p1, jnp.zeros_like(p1), fl, q)[0])
    q_off = []
    t_dyn = 0.0
    own = onp.zeros((L,) * 3, bool)
    own[B:B + C, B:B + C, B:B + C] = True
    for c in chunks:
        t1 = time.time()
        x = onp.asarray(dyn(jnp.asarray(window(gp, c)), jnp.asarray(FLw[c]), Q))
        t_dyn += time.time() - t1
        xl = x.reshape(L, L, L, 3)[own] + (onp.asarray(c) * C - B) * M.DX      # core-owned, global frame
        q_off.append(onp.mod(xl, BOX))
        print(f"chunk {c}: dynamics {time.time() - t1:.1f}s", flush=True)
    n_part = RES ** 3
    pos = onp.concatenate(q_off).astype(onp.float64)
    assert pos.shape[0] == n_part, pos.shape
    from abacus_realphase_wholebox_vs_abacus_res768 import deconvolve_full, scatter_batched
    delta = onp.asarray(scatter_batched(pos, n_part, RES, BOX, 64, 2, batch_size=n_part // 4))
    delta = onp.asarray(deconvolve_full(delta, BOX, worder=2))
    tag = f"chunked{NC}x{NC}x{NC}_b{B}" if NC > 1 else "singlebox_tsc_2lpt"
    onp.save(f"{OUT}/delta_{tag}.npy", delta.astype(onp.float32))
    json.dump(dict(arm=tag, B=B, C=C, seconds=t_dyn, n_p=N_P), open(f"{OUT}/meta_{tag}.json", "w"), indent=1)
    print(f"done: {time.time() - t0:.0f}s total, dynamics {t_dyn:.0f}s", flush=True)


def single_box(cosmo, R, L, gp, dens, t0):
    """The one-chunk (whole periodic box, B = 0) control: same TSC force and 2LPT long range, but the
    long range held as the L0 POTENTIAL per step (8 MB) and prolonged inside the step -- the fine
    force windows for 16 steps would be 24 GB at 512^3."""
    from abacus_realphase_wholebox_vs_abacus_res768 import deconvolve_full, scatter_batched
    phi = jax.jit(lambda d: M.lr.long_range_l0_potential_periodic(d, M.DX, F=4, alpha=1.8, order=5, n_v=2, n_dc=2))
    phis = [phi(jnp.asarray(dens[k])) for k in range(N_P)]
    del dens
    step = jax.jit(lambda x, pi, ph, c: R["step"](x, pi, M.lr.force_from_l0_potential(ph, M.DX, F=4, order=5), c))
    ax = onp.arange(L) * M.DX
    Q = jnp.asarray(onp.stack(onp.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3), DT)
    p1 = jnp.asarray(gp.reshape(-1, 3))
    x0, pi0 = M.driver.initial_state(cosmo, Q, p1, jnp.zeros_like(p1), A_INI)
    x, pi = x0.astype(DT), pi0.astype(DT)
    t1 = time.time()
    for k, c in enumerate(R["consts"]):
        x, pi = step(x, pi, phis[k], tuple(float(v) for v in c))
    x = onp.asarray(x)
    t_dyn = time.time() - t1
    pos = onp.mod(x.astype(onp.float64), BOX)
    n_part = RES ** 3
    delta = onp.asarray(scatter_batched(pos, n_part, RES, BOX, 64, 2, batch_size=n_part // 4))
    delta = onp.asarray(deconvolve_full(delta, BOX, worder=2))
    onp.save(f"{OUT}/delta_singlebox_tsc_2lpt.npy", delta.astype(onp.float32))
    json.dump(dict(arm="singlebox_tsc_2lpt", seconds=t_dyn, n_p=N_P), open(f"{OUT}/meta_singlebox_tsc_2lpt.json", "w"), indent=1)
    print(f"done: single box {time.time() - t0:.0f}s, dynamics {t_dyn:.0f}s", flush=True)


if __name__ == "__main__":
    main()
