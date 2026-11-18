"""DISCO-DJ on the SAME 5 Gpc/h cube (2560^3 particles, dx 1.953), actually run (2026-11-14, user: "actually run timings on the 5 Gpc cube for
ours and DISCO-DJ, see how much our mosaic helps us").

DISCO-DJ is a single-GPU periodic code (no sharding / distributed FFT in the local checkout), so the 5 Gpc/h cube is its sufficient periodic-tile
mosaic (CODE_AUDIT 2026-11-13: core + B = 64 buffer, evolved as its own periodic box, core lattice particles kept, plus the large-scale linear
displacement psi_1(global) - psi_1(tile) added at every core particle). Tiling T = core + 2 x 64 with T^3 on one GPU; every tile of the cube is
evolved: DISCO-DJ's own pipeline exactly as bench_discodj_matched.py (2LPT at a = 0.1, BullFrog NSTEP steps uniform in D, CIC, 4th-order
gradient kernel, 1x mesh), forward and the gradient w.r.t. the tile's linear potential. Tile content does not change the cost; each tile gets its
own Gaussian potential. Per tile: forward, gradient, and the tile side of the large-scale correction (psi_1 of the tile: 3 FFTs at T^3).
    python bench_discodj_5gpc.py CORE NSTEP WORKER NWORKERS [NTILES]   (CUDA_VISIBLE_DEVICES selects the GPU)
        -> /pscratch/.../bench_5gpc_mosaic/discodj_c<CORE>_n<NSTEP>_w<WORKER>.json"""
import json
import os
import math
import sys
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path.home() / "DISCO-DJ" / "src"))
from discodj import DiscoDJ  # noqa: E402

CORE, NSTEP, WK, NW = (int(v) for v in sys.argv[1:5])
BUF, DX, N5 = 64, 1000.0 / 512, 2560
GRAD = os.environ.get("DJ_GRAD", "1") == "1"            # the 640^3 tile's gradient needs 162 GiB (no checkpointing in DISCO-DJ): forward-only there
T = CORE + 2 * BUF
NT_SIDE = math.ceil(N5 / CORE)
TILES = list(range(NT_SIDE ** 3))
if len(sys.argv) > 5:
    TILES = TILES[:int(sys.argv[5])]
MINE = TILES[WK::NW]
OUTD = Path("/pscratch/sd/c/cjacobus/hyppm_runs/bench_5gpc_mosaic"); OUTD.mkdir(parents=True, exist_ok=True)
META = json.load(open("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0/meta.json"))
COSMO = dict(Omega_c=META["Omega_m"] - META["Omega_b"], Omega_b=META["Omega_b"], h=META["h"], n_s=META["n_s"], sigma8=META["sigma_8"])
t_all = time.time()
dj = DiscoDJ(dim=3, res=T, boxsize=T * DX, cosmo=COSMO).with_timetables().with_linear_ps().with_ics(seed=0)
fphi0 = dj._ics["fphi"]
phi0 = jnp.fft.irfftn(fphi0, s=(T,) * 3)


def fwd(fp):
    d = dj
    d._ics = dict(d._ics, fphi=fp)
    d = d.with_lpt(n_order=2, exact_growth=True)
    X, P, _ = d.run_nbody(a_ini=0.1, a_end=1.0, n_steps=NSTEP, time_var="D", stepper="bullfrog", method="pm", res_pm=T,
                          worder=2, grad_kernel_order=4, deconvolve=False, nlpt_order_ics=2, exact_growth=True)
    return X


kx = 2 * jnp.pi * jnp.fft.fftfreq(T, DX); kz = 2 * jnp.pi * jnp.fft.rfftfreq(T, DX)
K = (kx[:, None, None], kx[None, :, None], kz[None, None, :])
K2 = K[0] ** 2 + K[1] ** 2 + K[2] ** 2


@jax.jit
def ls_tile(fp, X):
    """tile side of the large-scale correction: psi_1 = -grad phi of the tile (3 inverse FFTs), subtracted from the core particles' positions
    (the global psi_1 crop is added the same way; a gather of precomputed values, not timed here)."""
    psi = jnp.stack([jnp.fft.irfftn(-1j * K[a] * fp, s=(T,) * 3) for a in range(3)], -1)
    sl = slice(BUF, T - BUF)
    return X[sl, sl, sl] - psi[sl, sl, sl]


f = jax.jit(fwd)
g = jax.jit(lambda fp, c: jax.vjp(fwd, fp)[1](c)[0])
rec = dict(grad=GRAD, code="DISCO-DJ (local checkout), periodic-tile mosaic", core=CORE, buffer=BUF, tile=T, nstep=NSTEP, tiles_total=len(TILES),
           tiles_side=NT_SIDE, worker=WK, nworkers=NW, tiles_mine=len(MINE), gpu=jax.devices()[0].device_kind, per_tile=[])
ct = None
for i, t in enumerate(MINE):
    fp = jnp.fft.rfftn(jnp.roll(phi0, (37 * t) % T, axis=0))          # a different (valid, real) field per tile
    t0 = time.time(); X = jax.block_until_ready(f(fp)); t1 = time.time()
    Xc = jax.block_until_ready(ls_tile(fp, X)); t2 = time.time()
    if ct is None:
        ct = jax.random.normal(jax.random.PRNGKey(1), X.shape, dj.dtype) * 1e-3
        ok = bool(jnp.isfinite(X).all())
        disp = float(jnp.sqrt(jnp.mean(((X - jnp.asarray(onp.stack(onp.meshgrid(*[onp.arange(T) * DX] * 3, indexing="ij"), -1), X.dtype)
                                         + T * DX / 2) % (T * DX) - T * DX / 2) ** 2)))
        print(f"[dj5] tile {T}^3 finite {ok}; rms displacement from the lattice {disp:.2f} Mpc/h (z = 0 expect ~5-7)", flush=True)
        rec["rms_disp"] = disp
    del X, Xc
    t3 = t4 = time.time()
    if GRAD:
        G = jax.block_until_ready(g(fp, ct)); t4 = time.time()
        del G
    rec["per_tile"].append(dict(tile=t, t_forward=t1 - t0, t_ls=t2 - t1, t_gradient=t4 - t3))
    print(f"[dj5 w{WK}] tile {t} ({i + 1}/{len(MINE)}): forward {t1 - t0:.2f} s, LS {t2 - t1:.3f} s, gradient {t4 - t3:.2f} s", flush=True)
    rec["t_wall"] = time.time() - t_all
    (OUTD / f"discodj_c{CORE}_n{NSTEP}_g{int(GRAD)}{os.environ.get("DJ_SUFFIX", "")}_w{WK}.json").write_text(json.dumps(rec, indent=1))
print(f"[dj5 w{WK}] done: {len(MINE)} tiles in {time.time() - t_all:.0f} s", flush=True)
