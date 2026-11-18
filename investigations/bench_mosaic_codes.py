"""pmwd and JaxPM as MOSAICS at our resolution (2026-11-13, user: "Set up actual lightcone mosaics with pmwd and JaxPM to run at the same
resolution vs ours ... time how long it takes to do a 5 Gpc cube using each method, using sufficient stitching mosaics").

Neither code has open boundaries, so its mosaic is the periodic-tile one: each tile = core C^3 + a buffer of B cells on every side, cut from
the SAME global linear field as every matched-IC benchmark (Quijote fiducial #0's own phases, dL_quijote_512.npy, dx = 1.953 Mpc/h), evolved
as its own PERIODIC box of (C + 2B)^3 particles by the code's own 2LPT + PM (1x mesh); the core's lattice particles are kept (Lagrangian
ownership: every particle exactly once) and stitched into the 1 Gpc/h box. The stitched field goes through the benchmark's analysis (float64
CIC + window removal) and is compared with Quijote AND with the same code's full-box periodic run (the stitching error alone). Timings are
warm, per tile (the first tile compiles); the gradient is timed on one tile.
    python bench_mosaic_codes.py run pmwd|jaxpm C B NSTEP [GRAD]     -> results/bench_mosaic_<code>_n<NSTEP>_c<C>b<B>.json
JaxPM needs PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site2; pmwd is imported from ~/pmwd."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

REPO = Path(__file__).resolve().parents[1]
OUT0 = Path("/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes")
OUTM = Path(os.environ.get("MOSAIC_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/bench_mosaic_codes"))
QD = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
TRUTH = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_realphase_wholebox_compare/quijote_true_delta_deconv_res512_z0.npy")
META = json.load(open(QD / "meta.json"))
BOX, RES = 1000.0, 512
DX = BOX / RES
A_END = 1.0
BANDS = [0.0063, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, onp.pi / DX]
FULLREF = {("pmwd", 16): "pmwd_m1_n16_nojit", ("pmwd", 63): "pmwd_m1_n63", ("jaxpm", 16): "jaxpm_n16", ("jaxpm", 64): "jaxpm_n64",
           ("jaxpm", 10): "jaxpm_n10"}


def kgrid(n=RES, d=DX):
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d)
    return k1[:, None, None], k1[None, :, None], kz[None, None, :]


def analysis_delta(pos):
    """the benchmark's analysis (bench_codes_matched_ic.analysis_delta): float64 DISCO-DJ CIC deposit, CIC window removed."""
    jax.config.update("jax_enable_x64", True)
    from discodj.core.scatter_and_gather import scatter
    n = pos.shape[0]
    mesh = jnp.zeros((RES,) * 3, jnp.float64)
    bs = n // 8
    for lo in range(0, n, bs):
        p = jnp.asarray(pos[lo:lo + bs], jnp.float64)
        mesh = scatter(mesh, p, p.shape[0], RES, BOX, dtype_num=64, worder=2, weight=jnp.ones((p.shape[0], 1), jnp.float64))
    delta = onp.asarray(mesh) / (n / RES ** 3) - 1.0
    del mesh
    kx, ky, kz = kgrid()
    sinc = lambda x: onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))
    W = (sinc(kx * DX / 2) * sinc(ky * DX / 2) * sinc(kz * DX / 2)) ** 2
    return onp.fft.irfftn(onp.fft.rfftn(delta) / W, s=delta.shape)


def bands(a, b):
    """P_a / P_b - 1 and 1 - r per band, power aggregated first (CLAUDE.md)."""
    A, Bh = onp.fft.rfftn(a.astype(onp.float64)), onp.fft.rfftn(b.astype(onp.float64))
    kx, ky, kz = kgrid()
    K = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    out = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        s = (K >= lo) & (K < hi)
        Pa, Pb = (wH[s] * abs(A[s]) ** 2).sum(), (wH[s] * abs(Bh[s]) ** 2).sum()
        X = (wH[s] * (A[s] * Bh[s].conj()).real).sum()
        out.append(dict(k_lo=float(lo), k_hi=float(hi), P_ratio_minus_1=float(Pa / Pb - 1), one_minus_r=float(1 - X / onp.sqrt(Pa * Pb))))
    return out


# ---------------------------------------------------------------- per-code tile forward (a periodic box of T^3 particles at spacing DX)
def make_pmwd(T, nstep):
    sys.path.insert(0, str(Path.home() / "pmwd"))
    from pmwd import Configuration, Cosmology, boltzmann, lpt, nbody
    from pmwd.boltzmann import growth
    from pmwd.pm_util import fftfwd
    a0 = 1.0 / 64
    conf = Configuration(ptcl_spacing=DX, ptcl_grid_shape=(T,) * 3, mesh_shape=1, lpt_order=2,
                         a_start=a0, a_stop=A_END, a_nbody_maxstep=(A_END - a0) / nstep * 1.0000001)
    assert conf.a_nbody_num == nstep, conf.a_nbody_num
    cosmo = Cosmology(conf, A_s_1e9=2.13, n_s=META["n_s"], Omega_m=META["Omega_m"], Omega_b=META["Omega_b"], h=META["h"])
    cosmo = jax.block_until_ready(boltzmann(cosmo, conf))
    D1 = float(growth(jnp.asarray(1.0, conf.cosmo_dtype), cosmo, conf))          # pmwd's D ~ a normalisation (see the benchmark)

    def disp(dl):
        m = fftfwd(jnp.asarray(dl / D1, conf.float_dtype), norm=conf.ptcl_spacing)
        p, o = lpt(m, cosmo, conf)
        p, o = nbody(p, o, cosmo, conf)
        return p.disp                                    # (T^3, 3) Mpc/h, C-order lattice, unwrapped
    # pmwd's intended use at 16 steps: no outer jit (lpt / nbody_step jitted inside; the benchmark's _nojit row)
    return disp, dict(code="pmwd", a_start=a0, integrator="FastPM KDK", lpt="2LPT", D1_pmwd=D1)


def make_jaxpm(T, nstep):
    import jax_cosmo as jc
    from diffrax import ConstantStepSize, LeapfrogMidpoint, ODETerm, SaveAt, diffeqsolve
    from jaxpm.pm import lpt, make_diffrax_ode
    import jaxpm.painting_utils as _pu
    # JaxPM 0.1.6 bug: gather/scatter hand the REMAINDER chunk (particle count not a multiple of 2^24, e.g. 384^3) a Python-int offset and
    # enmesh calls offset.astype -> AttributeError; the scanned chunks get it as an array. Coerce it (values unchanged; runtime patch only).
    if not getattr(_pu.enmesh, "_patched", False):
        _orig_enmesh = _pu.enmesh

        def _enmesh(bi, d, cs, bs, off, ncs, ns):
            return _orig_enmesh(bi, d, cs, bs, jnp.asarray(off), ncs, ns)
        _enmesh._patched = True
        _pu.enmesh = _enmesh
    a0 = 0.1
    cosmo = jc.Planck15(Omega_c=META["Omega_m"] - META["Omega_b"], Omega_b=META["Omega_b"], h=META["h"], n_s=META["n_s"],
                        sigma8=META["sigma_8"])
    term = ODETerm(make_diffrax_ode((T,) * 3, paint_absolute_pos=False))

    @jax.jit
    def run(dl, cosmo):
        dx, p, _ = lpt(cosmo, dl, particles=None, a=a0, order=2)
        sol = diffeqsolve(term, LeapfrogMidpoint(), t0=a0, t1=A_END, dt0=(A_END - a0) / nstep, y0=jnp.stack([dx, p]),
                          args=cosmo, saveat=SaveAt(t1=True), stepsize_controller=ConstantStepSize(), max_steps=nstep + 2)
        return sol.ys[-1, 0]                             # displacement, grid units, (T, T, T, 3)

    def disp(dl):
        return (run(jnp.asarray(dl, jnp.float32), cosmo) * DX).reshape(-1, 3)
    return disp, dict(code="JaxPM", a_start=a0, integrator="diffrax LeapfrogMidpoint, constant steps", lpt="2LPT")


def psi1(dl, d):
    """the first-order (Zel'dovich) displacement of a periodic linear field at unit growth: delta = -div psi -> psi_k = i k delta_k / k^2."""
    n = dl.shape[0]
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d)
    K = (k1[:, None, None], k1[None, :, None], kz[None, None, :])
    k2 = K[0] ** 2 + K[1] ** 2 + K[2] ** 2
    k2[0, 0, 0] = 1.0
    A = onp.fft.rfftn(dl.astype(onp.float64))
    return onp.stack([onp.fft.irfftn(1j * K[a] * A / k2, s=dl.shape) for a in range(3)], -1)


def run(code, C, B, nstep, grad):
    T = C + 2 * B
    NC = RES // C
    assert RES % C == 0
    dL = onp.load(OUT0 / "dL_quijote_512.npy")
    # the absolute check (CLAUDE.md READ FIRST): the shared field's rms at the grid scale -- the benchmark's prep asserted sigma_8 on it
    print(f"[mosaic {code}] dL std {dL.std():.4f} (benchmark field: unit growth, z = 0 linear); tile {T}^3 = core {C} + 2 x {B} buffer "
          f"({T * DX:.0f} Mpc/h), {NC ** 3} tiles, {nstep} steps", flush=True)
    disp, info = (make_pmwd if code == "pmwd" else make_jaxpm)(T, nstep)
    # MOSAIC_LS=1: the periodic tile has NO displacement from modes longer than the tile (its own FFT; the bulk flow k = 0 included). The fix
    # every periodic-tile mosaic needs: add, at each core particle, the missing linear displacement psi_1(global) - psi_1(tile) at a = 1 (unit
    # growth: dL is the z = 0 linear field), both from the same global field -- an IC-stage cost (one global FFT, as sCOLA's ICs), timed apart
    LS = os.environ.get("MOSAIC_LS", "0") == "1"
    t_ls = 0.0
    if LS:
        t0 = time.time(); PSI_G = psi1(dL, DX).astype(onp.float32); t_ls += time.time() - t0
    q = onp.stack(onp.meshgrid(*[onp.arange(T, dtype=onp.float64) * DX] * 3, indexing="ij"), -1).reshape(-1, 3)
    core = onp.zeros((T,) * 3, bool); core[B:B + C, B:B + C, B:B + C] = True
    core = core.reshape(-1)
    pos = onp.empty((RES, RES, RES, 3), onp.float32)
    times = []
    for cx in range(NC):
        for cy in range(NC):
            for cz in range(NC):
                ix = [(c * C - B + onp.arange(T)) % RES for c in (cx, cy, cz)]
                dl_t = onp.ascontiguousarray(dL[onp.ix_(*ix)]).astype(onp.float32)
                t0 = time.time()
                d = disp(jnp.asarray(dl_t))
                d = onp.asarray(jax.block_until_ready(d), onp.float64)
                times.append(time.time() - t0)
                x = q[core] + d[core] + onp.array([cx * C - B, cy * C - B, cz * C - B]) * DX
                if LS:
                    t0 = time.time()
                    ic = [(c * C + onp.arange(C)) % RES for c in (cx, cy, cz)]
                    x = x + (PSI_G[onp.ix_(*ic)].reshape(-1, 3) - psi1(dl_t, DX)[B:B + C, B:B + C, B:B + C].reshape(-1, 3))
                    t_ls += time.time() - t0
                pos[cx * C:(cx + 1) * C, cy * C:(cy + 1) * C, cz * C:(cz + 1) * C] = onp.mod(x, BOX).reshape(C, C, C, 3)
                print(f"[mosaic {code}] tile ({cx},{cy},{cz}): {times[-1]:.2f} s", flush=True)
    rec = dict(info, C=C, B=B, T=T, nstep=nstep, large_scale_correction=LS, t_ls_host_total=t_ls, n_tiles=NC ** 3, t_tile_first=times[0],
               t_tile_warm=float(onp.median(times[1:])) if len(times) > 1 else None, t_tiles=times, gpu=jax.devices()[0].device_kind)
    if grad:
        # the gradient of <c, disp> wrt the tile's linear field, on the last tile (warm: one call to compile, one timed)
        ct = jax.random.normal(jax.random.PRNGKey(1), (T ** 3, 3), jnp.float32) * 1e-3
        g = jax.jit(lambda dl_, c_: jax.vjp(disp, dl_)[1](c_)[0]) if code == "jaxpm" else (lambda dl_, c_: jax.vjp(disp, dl_)[1](c_)[0])
        try:
            jax.block_until_ready(g(jnp.asarray(dl_t), ct))
            t0 = time.time(); jax.block_until_ready(g(jnp.asarray(dl_t), ct)); rec["t_tile_grad_warm"] = time.time() - t0
        except Exception as e:                           # noqa: BLE001  (report, do not fake)
            rec["t_tile_grad_warm"] = None
            rec["grad_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        print(f"[mosaic {code}] gradient per tile: {rec.get('t_tile_grad_warm')} {rec.get('grad_error', '')}", flush=True)
    jax.clear_caches()
    delta = analysis_delta(pos.reshape(-1, 3))
    del pos
    d = delta.astype(onp.float64); s = d.std()
    rec["evolved"] = dict(sigma=float(s), skew=float(((d - d.mean()) ** 3).mean() / s ** 3), max=float(d.max()), frac_gt_10=float((d > 10).mean()))
    print(f"[mosaic {code}] evolved field: sigma {s:.3f} skew {rec['evolved']['skew']:+.1f} max {d.max():.0f}", flush=True)
    rec["vs_quijote"] = bands(delta, onp.load(TRUTH))
    ref = FULLREF.get((code, nstep))
    if ref and (OUT0 / f"delta_{ref}.npy").exists():
        rec["full_box_ref"] = ref
        rec["vs_full_box"] = bands(delta, onp.load(OUT0 / f"delta_{ref}.npy"))
    OUTM.mkdir(parents=True, exist_ok=True)
    tag = f"{code}_n{nstep}_c{C}b{B}" + ("_ls" if LS else "")
    onp.save(OUTM / f"delta_{tag}.npy", delta.astype(onp.float32))
    (REPO / "results" / f"bench_mosaic_{tag}.json").write_text(json.dumps(rec, indent=1))
    for nm in ("vs_quijote", "vs_full_box"):
        if nm in rec:
            print(f"[mosaic {code}] {nm}: " + "  ".join(f"{b['k_lo']:.2f}-{b['k_hi']:.2f} {100 * b['P_ratio_minus_1']:+.2f}% {b['one_minus_r']:.1e}"
                                                     for b in rec[nm][2:9]), flush=True)


def time_tiles(code, T, nstep, ntiles, grad):
    """warm per-tile timing at tile size T (content irrelevant: tiles cut periodically from the shared 1 Gpc/h field), forward incl. the
    large-scale displacement correction on the GPU (one T^3 FFT, as a production mosaic would run it), and the gradient on one tile."""
    dL = onp.load(OUT0 / "dL_quijote_512.npy")
    disp, info = (make_pmwd if code == "pmwd" else make_jaxpm)(T, nstep)

    def ls_tile(dl):                                     # the tile's own psi_1 (the correction's per-tile part), on the GPU
        n = dl.shape[0]
        k1 = 2 * jnp.pi * jnp.fft.fftfreq(n, DX); kz = 2 * jnp.pi * jnp.fft.rfftfreq(n, DX)
        K = (k1[:, None, None], k1[None, :, None], kz[None, None, :])
        k2 = (K[0] ** 2 + K[1] ** 2 + K[2] ** 2).at[0, 0, 0].set(1.0)
        A = jnp.fft.rfftn(dl)
        return jnp.stack([jnp.fft.irfftn(1j * K[a] * A / k2, s=dl.shape) for a in range(3)], -1)
    ls_tile = jax.jit(ls_tile)
    tf, tl = [], []
    for i in range(ntiles):
        ix = [(i * 97 + a * 31 + onp.arange(T)) % RES for a in range(3)]
        dl_t = jnp.asarray(onp.ascontiguousarray(dL[onp.ix_(*ix)]).astype(onp.float32))
        t0 = time.time(); jax.block_until_ready(disp(dl_t)); tf.append(time.time() - t0)
        t0 = time.time(); jax.block_until_ready(ls_tile(dl_t)); tl.append(time.time() - t0)
        print(f"[time {code}] T {T}: tile {i}: forward {tf[-1]:.2f} s, LS correction {tl[-1]:.3f} s", flush=True)
    rec = dict(info, T=T, nstep=nstep, t_tile_fwd_first=tf[0], t_tile_fwd_warm=float(onp.median(tf[1:])), t_ls_warm=float(onp.median(tl[1:])),
               gpu=jax.devices()[0].device_kind)
    if grad:
        ct = jax.random.normal(jax.random.PRNGKey(1), (T ** 3, 3), jnp.float32) * 1e-3
        g = jax.jit(lambda dl_, c_: jax.vjp(disp, dl_)[1](c_)[0]) if code == "jaxpm" else (lambda dl_, c_: jax.vjp(disp, dl_)[1](c_)[0])
        try:
            jax.block_until_ready(g(dl_t, ct))
            t0 = time.time(); jax.block_until_ready(g(dl_t, ct)); rec["t_tile_grad_warm"] = time.time() - t0
        except Exception as e:                           # noqa: BLE001
            rec["t_tile_grad_warm"] = None; rec["grad_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        print(f"[time {code}] T {T}: gradient {rec.get('t_tile_grad_warm')} {rec.get('grad_error', '')}", flush=True)
    (REPO / "results" / f"bench_mosaic_time_{code}_n{nstep}_T{T}.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "time":
        time_tiles(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), len(sys.argv) > 6 and sys.argv[6] == "1")
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), len(sys.argv) > 6 and sys.argv[6] == "1")
