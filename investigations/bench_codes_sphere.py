"""The R = 5 Gpc/h light-cone volume at uniform 512 per Gpc/h (dx 1.953 Mpc/h), ACTUALLY RUN with each periodic GPU PM code (user, 2026-11-26:
"Run the uniform-512 lightcones with the other GPU codes for real, don't extrapolate").

None of DISCO-DJ, pmwd, JaxPM has open boundaries, multi-GPU decomposition (local checkouts) or a light-cone output, so the volume is each code's
sufficient periodic-tile mosaic (CODE_AUDIT 2026-11-13 / 11-14 (d)): tile = core + B = 64 cells (125 Mpc/h) on every side, evolved as its own
periodic box to z = 0, core lattice particles kept, plus the tile side of the large-scale correction (the tile's psi_1). The tiles are the
cores of a grid around an observer at a grid corner, every tile whose core comes within 5 Gpc/h of the observer -- the same rule and the same
grid our uniform-512 light cone uses (LH_ACTIVE_R; 720 cores of 1 Gpc/h). Every one of those tiles is evolved here; nothing is scaled.
Tile content does not change a PM code's cost (fixed steps, fixed mesh); each tile gets its own Gaussian field. The global linear field /
psi_1 of the whole volume (the correction's other half) is IC generation and, like ours, not timed. The codes stop at z = 0 for every tile:
they have no per-tile light-cone stop and write no light cone (both favour them: a light-cone output would add work).

    python bench_codes_sphere.py CODE CORE NSTEP WORKER NWORKERS     CODE = discodj | pmwd | jaxpm
        -> /pscratch/.../bench_sphere_codes/<code>_c<CORE>_n<NSTEP>_w<WORKER>.json   (sum: python bench_codes_sphere.py sum)
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
OUTD = Path("/pscratch/sd/c/cjacobus/hyppm_runs/bench_sphere_codes")
OUTD.mkdir(parents=True, exist_ok=True)
DX, BUF, R_GPC = 1000.0 / 512, 64, 5.0


def sphere_tiles(core):
    """(i, j, k) lower-corner indices of the cores of side core * DX around an observer at a corner, nearest point within R."""
    L = core * DX / 1000.0
    n = int(math.ceil(R_GPC / L))
    c = onp.arange(-n, n)
    idx = onp.stack(onp.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)
    lo = idx * L
    d = onp.sqrt((onp.maximum(onp.maximum(lo, -(lo + L)), 0.0) ** 2).sum(1))
    return idx[d < R_GPC], d[d < R_GPC]


if sys.argv[1] == "sum":
    out = {}
    for f in sorted(OUTD.glob("*_w*.json")):
        r = json.load(open(f))
        key = f"{r['code']}|c{r['core']}|n{r['nstep']}"
        o = out.setdefault(key, dict(code=r["code"], core=r["core"], tile=r["tile"], nstep=r["nstep"], tiles_total=r["tiles_total"], workers=0,
                                     tiles_done=0, gpu_s=0.0, gpu_s_forward=0.0, gpu_s_ls=0.0, wall_max=0.0, gpu=r["gpu"], first_tile_s=[]))
        o["workers"] += 1
        pt = r["per_tile"]
        o["tiles_done"] += len(pt)
        if pt:
            o["first_tile_s"].append(pt[0]["t_forward"])
            warm = [p["t_forward"] for p in pt[1:]] or [pt[0]["t_forward"]]
            med = float(onp.median(warm))
            # the worker's first (compiling) tile is replaced by the median of its warm tiles (as CODE_AUDIT 11-14 (d))
            o["gpu_s_forward"] += med + sum(warm) if len(pt) > 1 else med
            o["gpu_s_ls"] += sum(p["t_ls"] for p in pt)
        o["wall_max"] = max(o["wall_max"], r.get("t_wall", 0.0))
    for o in out.values():
        o["gpu_s"] = o["gpu_s_forward"] + o["gpu_s_ls"]
        o["gpu_h"] = o["gpu_s"] / 3600.0
        o["complete"] = o["tiles_done"] == o["tiles_total"]
        print(f"{o['code']:9s} core {o['core']} tile {o['tile']}^3, {o['nstep']} steps: {o['tiles_done']} / {o['tiles_total']} tiles on {o['workers']} GPUs, "
              f"{o['gpu_s']:.0f} GPU-s = {o['gpu_h']:.3f} GPU-h warm (forward {o['gpu_s_forward']:.0f} + LS {o['gpu_s_ls']:.0f}); wall {o['wall_max']:.0f} s")
    (REPO / "results" / "bench_codes_sphere_r5.json").write_text(json.dumps(out, indent=1))
    sys.exit()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

CODE = sys.argv[1]
CORE, NSTEP, WK, NW = (int(v) for v in sys.argv[2:6])
T = CORE + 2 * BUF
TILES, DMIN = sphere_tiles(CORE)
MINE = list(range(len(TILES)))[WK::NW]
META = json.load(open("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0/meta.json"))
t_all = time.time()

if CODE == "discodj":
    sys.path.insert(0, str(Path.home() / "DISCO-DJ" / "src"))
    from discodj import DiscoDJ  # noqa: E402
    COSMO = dict(Omega_c=META["Omega_m"] - META["Omega_b"], Omega_b=META["Omega_b"], h=META["h"], n_s=META["n_s"], sigma8=META["sigma_8"])
    dj = DiscoDJ(dim=3, res=T, boxsize=T * DX, cosmo=COSMO).with_timetables().with_linear_ps().with_ics(seed=0)
    phi0 = jnp.fft.irfftn(dj._ics["fphi"], s=(T,) * 3)

    def _fwd(fp):
        d = dj
        d._ics = dict(d._ics, fphi=fp)
        d = d.with_lpt(n_order=2, exact_growth=True)
        X, P, _ = d.run_nbody(a_ini=0.1, a_end=1.0, n_steps=NSTEP, time_var="D", stepper="bullfrog", method="pm", res_pm=T,
                              worder=2, grad_kernel_order=4, deconvolve=False, nlpt_order_ics=2, exact_growth=True)
        return X
    f_ = jax.jit(_fwd)
    make_input = lambda t: jnp.fft.rfftn(jnp.roll(phi0, (37 * t) % T, axis=0))
    run = lambda x: f_(x)
    lin_of = lambda x: x                                    # DISCO-DJ's input is the potential's Fourier field

    K1 = 2 * jnp.pi * jnp.fft.fftfreq(T, DX); KZ = 2 * jnp.pi * jnp.fft.rfftfreq(T, DX)
    KK = (K1[:, None, None], K1[None, :, None], KZ[None, None, :])

    @jax.jit
    def ls_tile(fp, X):
        psi = jnp.stack([jnp.fft.irfftn(-1j * KK[a] * fp, s=(T,) * 3) for a in range(3)], -1)
        sl = slice(BUF, T - BUF)
        return X[sl, sl, sl] - psi[sl, sl, sl]
    info = dict(code="DISCO-DJ", integrator="BullFrog, uniform in D, 2LPT at a = 0.1, CIC, 4th-order gradient, 1x mesh")
else:
    sys.path.insert(0, str(REPO / "investigations"))
    os.environ.setdefault("MOSAIC_OUT", str(OUTD))
    import bench_mosaic_codes as BM
    disp, info = (BM.make_pmwd if CODE == "pmwd" else BM.make_jaxpm)(T, NSTEP)
    dL = onp.load(BM.OUT0 / "dL_quijote_512.npy")

    def make_input(t):
        ix = [(t * 97 + a * 31 + onp.arange(T)) % 512 for a in range(3)]
        return jnp.asarray(onp.ascontiguousarray(dL[onp.ix_(*ix)]).astype(onp.float32))
    run = disp
    K1 = 2 * jnp.pi * jnp.fft.fftfreq(T, DX); KZ = 2 * jnp.pi * jnp.fft.rfftfreq(T, DX)
    KK = (K1[:, None, None], K1[None, :, None], KZ[None, None, :])

    @jax.jit
    def ls_tile(dl, X):
        k2 = (KK[0] ** 2 + KK[1] ** 2 + KK[2] ** 2).at[0, 0, 0].set(1.0)
        A = jnp.fft.rfftn(dl)
        psi = jnp.stack([jnp.fft.irfftn(1j * KK[a] * A / k2, s=dl.shape) for a in range(3)], -1)
        sl = slice(BUF, T - BUF)
        return psi[sl, sl, sl]

rec = dict(info, core=CORE, buffer=BUF, tile=T, nstep=NSTEP, tiles_total=len(TILES), worker=WK, nworkers=NW, tiles_mine=len(MINE),
           gpu=jax.devices()[0].device_kind, rule="cores within 5 Gpc/h of a corner observer; every tile evolved to z = 0", per_tile=[])
for i, t in enumerate(MINE):
    x = make_input(t)
    t0 = time.time(); X = jax.block_until_ready(run(x)); t1 = time.time()
    jax.block_until_ready(ls_tile(x, X) if CODE == "discodj" else ls_tile(x, None)); t2 = time.time()
    if i == 0:                                              # ABSOLUTE check: the tile evolved (z = 0 rms displacement ~5-7 Mpc/h at dx 1.95)
        Xn = onp.asarray(X, onp.float64).reshape(-1, 3)
        if CODE == "discodj":
            q = onp.stack(onp.meshgrid(*[onp.arange(T) * DX] * 3, indexing="ij"), -1).reshape(-1, 3)
            Xn = (Xn - q + T * DX / 2) % (T * DX) - T * DX / 2
        rec["rms_disp_mpc"] = float(onp.sqrt((Xn ** 2).sum(1).mean()))
        rec["finite"] = bool(onp.isfinite(Xn).all())
        print(f"[sphere {CODE} w{WK}] tile {T}^3: finite {rec['finite']}, rms displacement {rec['rms_disp_mpc']:.2f} Mpc/h (z = 0: expect ~5-7)", flush=True)
        del Xn
    del X
    rec["per_tile"].append(dict(tile=int(t), ijk=TILES[t].tolist(), dmin_gpc=float(DMIN[t]), t_forward=t1 - t0, t_ls=t2 - t1))
    rec["t_wall"] = time.time() - t_all
    if i % 10 == 0 or i == len(MINE) - 1:
        print(f"[sphere {CODE} w{WK}] tile {i + 1}/{len(MINE)}: forward {t1 - t0:.2f} s, LS {t2 - t1:.3f} s", flush=True)
        (OUTD / f"{CODE}_c{CORE}_n{NSTEP}_w{WK}.json").write_text(json.dumps(rec, indent=1))
(OUTD / f"{CODE}_c{CORE}_n{NSTEP}_w{WK}.json").write_text(json.dumps(rec, indent=1))
print(f"[sphere {CODE} w{WK}] done: {len(MINE)} tiles in {time.time() - t_all:.0f} s", flush=True)
