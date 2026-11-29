"""Matched-IC speed (and accuracy) of HYP-PM vs pmwd, JaxPM and FastPM: 1 Gpc/h, 512^3 particles, z = 0 (2026-10-14).

Every code starts from the SAME linear field: Quijote fiducial #0's own phases, delta_L = -i k.psi_1 taken SPECTRALLY
from Quijote's Zel'dovich displacement (CLAUDE.md: a finite-difference divergence carries a sinc(k dx) symbol), at unit
growth (z = 0 linear), Lagrangian lattice q = i dx in all codes. Each code then does its OWN LPT and time stepping, and
the final particles go through the SAME float64 DISCO-DJ CIC deposit + CIC-window deconvolution that built the Quijote
z = 0 truth field; accuracy is k-resolved over the whole box (P/P_Q - 1, 1 - r). Times are WARM (the first call
compiles and is reported separately); one A100-80GB for the JAX codes.

    python bench_codes_matched_ic.py prep                    -> dL_quijote_512.npy (+ absolute sigma_8 check)
    python bench_codes_matched_ic.py pmwd  MESH NSTEP        (MESH 1 | 2; NSTEP N-body steps from a = 1/64)
    python bench_codes_matched_ic.py jaxpm NSTEP [MF]        (2LPT at a = 0.1, leapfrog, MF x mesh; MF = 2 since 2026-11-04)
    python bench_codes_matched_ic.py ours                    (production chunk code as one periodic 512^3 box, CIC)
    python bench_codes_matched_ic.py fastpm_ic               -> the shared field as FastPM's read_lineark bigfile
    python bench_codes_matched_ic.py fastpm TAG              (convert a FastPM snapshot; the run is slurm/bench_fastpm.sbatch)
    python bench_codes_matched_ic.py compare                 -> results/bench_codes_matched_ic.json
    python bench_codes_matched_ic.py pos TAG POS.npy META.json      (2026-11-02 audit: any code's final particle positions,
                                                              (N^3, 3) or (N, N, N, 3) Mpc/h, lattice order q = i dx, plus a
                                                              meta JSON of its timings -> the SAME analysis as every other row)
    python bench_codes_matched_ic.py import TAG DELTA.npy META.json (a density already produced by this analysis elsewhere, e.g.
                                                              quijote_hr_matched_forward.py's fid512 production field)

Codes outside the repo (not installed in the production env): JaxPM 0.1.6 + jax-cosmo 0.1.0 + jaxdecomp 0.3.2 (the
newest that imports under JAX 0.9.0) in /pscratch/sd/c/cjacobus/bench_codes/site2 (jaxdecomp 0.3.x needs a newer JAX on CUDA); pmwd at ~/pmwd (0552bc0); FastPM C
(15b6c4f) built in /pscratch/sd/c/cjacobus/bench_codes/src/fastpm.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

MODE = sys.argv[1]
if MODE == "ours":
    os.environ.setdefault("CH_PM_ORDER", "2")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
QD = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
QC = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_realphase_wholebox_compare")
SPLIT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/gravity_split_quijote")
OUT0 = Path("/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes")         # the shared field + the first results
# BENCH_OUT: where NEW results go -- 2026-10-14 /pscratch went over the user quota (40.19 T / 40 T, grace expired, writes
# fail), so later runs wrote to CFS; every reader looks in both
OUT = Path(os.environ.get("BENCH_OUT", "/global/cfs/cdirs/nyx/cjacobus_bench_codes"))
DIRS = [OUT0, OUT] if OUT != OUT0 else [OUT0]
BOX, RES = 1000.0, int(os.environ.get("BENCH_RES", 512))       # BENCH_RES=256 (2026-11-15): oursp only, inputs from R256
R256 = Path("/pscratch/sd/c/cjacobus/hyppm_runs/diffpm_ideas/res256")   # exact Fourier truncations of the 512^3 fields + own 2LPT
META = json.load(open(QD / "meta.json"))
A_END = 1.0
# BENCH_SET=abacus (2026-10-15): the same matched-IC comparison against AbacusSummit base c000_ph000 -- its OWN phases
# (the real-phase super-box psi_1 of abacus_tiled_extract_realphase.py, 1024^3 over 2 Gpc/h, exactly Fourier-truncated to
# 512^3), its cosmology, and its truth: the z = 0.2 CIC matter field of the A particle subsample, deconvolved, 512^3 over
# the full 2 Gpc/h box (dx = 3.9 Mpc/h -- the finest Abacus truth cached; every code runs at this resolution here).
BSET = os.environ.get("BENCH_SET", "quijote")
TRUTH = QC / "quijote_true_delta_deconv_res512_z0.npy"
if BSET == "abacus":
    BOX, A_END = 2000.0, 1.0 / 1.2
    AB_IC = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_cache_res512_tiled_realphase/superbox_ic_res1024_box2000000_realphase")
    TRUTH = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres/abacus_z0.2_res512.npz")
    META = dict(Omega_m=0.26589017566477285 + 0.049301692328524445, Omega_b=0.049301692328524445, h=0.6736, n_s=0.9649,
                sigma_8=0.8079)
    OUT0 = OUT = Path(os.environ.get("BENCH_OUT_ABACUS", "/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes_abacus"))
    DIRS = [OUT0]
DX = BOX / RES
GPU = None


def kgrid(n=RES, d=DX):
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d)
    return k1[:, None, None], k1[None, :, None], kz[None, None, :]


def analysis_delta(pos):
    """the Quijote truth's analysis: float64 DISCO-DJ CIC deposit in particle batches, then the CIC window removed
    (identical to quijote_cic_vs_tsc.analysis_delta)."""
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


def save_result(tag, pos, rec):
    OUT.mkdir(parents=True, exist_ok=True)
    if RES != 512:
        tag = f"{tag}_r{RES}"                                   # 2026-11-18: coarser particle grids keep their own records
    pos = onp.mod(onp.asarray(pos, onp.float64).reshape(-1, 3), BOX)
    assert onp.isfinite(pos).all(), "non-finite positions"
    if os.environ.get("BENCH_POS_DIR"):                        # 2026-11-03: keep the final particles, LATTICE order (bench_codes_galaxies.py)
        pd_ = Path(os.environ["BENCH_POS_DIR"]); pd_.mkdir(parents=True, exist_ok=True)
        onp.save(pd_ / f"pos_{tag}.npy", pos.astype(onp.float32))
    t = time.time()
    delta = analysis_delta(pos)
    rec["analysis_s"] = time.time() - t
    onp.save(OUT / f"delta_{tag}.npy", delta.astype(onp.float32))
    # the evolved field's absolute check (CLAUDE.md READ FIRST): a z = 0 field at dx ~ 2 Mpc/h is strongly non-Gaussian
    d = delta.astype(onp.float64)
    s = d.std()
    rec["evolved"] = dict(sigma=float(s), skew=float(((d - d.mean()) ** 3).mean() / s ** 3), max=float(d.max()))
    rec["tag"], rec["gpu"] = tag, jax.devices()[0].device_kind
    json.dump(rec, open(OUT / f"meta_{tag}.json", "w"), indent=1)
    print(json.dumps(rec), flush=True)


def gpu_peak():
    """peak device bytes so far (GiB), max over local GPUs; None on the platform allocator (no stats). 2026-11-04: every record
    carries the peak after the warm forward (gpu_peak_fwd_gib) and after the gradient (gpu_peak_gib)."""
    try:
        v = [(d.memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30 for d in jax.local_devices()]
        return max(v) if any(v) else None
    except Exception:                                            # noqa: BLE001
        return None


def warm(f, *a, rep=2):
    """time f(*a): first call (compile + run), then the best of `rep` warm calls."""
    t = time.time(); o = f(*a); jax.block_until_ready(o); t_first = time.time() - t
    best = 1e30
    for _ in range(rep):
        del o
        t = time.time(); o = f(*a); jax.block_until_ready(o); best = min(best, time.time() - t)
    return o, t_first, best


# ---------------------------------------------------------------- prep: the shared linear field + its absolute check
def _truncate(f, n):
    """exact Fourier truncation of a real periodic cube to n^3 (CLAUDE.md: the only sanctioned resolution change)."""
    A = onp.fft.rfftn(f)
    h = n // 2
    B = onp.concatenate([onp.concatenate([A[:h, :h, :h + 1], A[:h, -h:, :h + 1]], 1),
                         onp.concatenate([A[-h:, :h, :h + 1], A[-h:, -h:, :h + 1]], 1)], 0)
    return onp.fft.irfftn(B, s=(n,) * 3) * (n / f.shape[0]) ** 3


def prep():
    if BSET == "abacus":                                          # Abacus's own real-phase psi_1, 1024^3 -> 512^3
        src = onp.load(AB_IC / "grad_phi_ini_grid.npy", mmap_mode="r")
        psi = onp.stack([_truncate(onp.asarray(src[..., a], onp.float64), RES) for a in range(3)], -1)
        del src
    else:
        psi = onp.load(QC / "gp_grid_512.npy")                   # (512, 512, 512, 3) float32, unit growth, q = i dx
    kx, ky, kz = kgrid()
    nyq = onp.pi / DX
    dk = onp.zeros((RES, RES, RES // 2 + 1), onp.complex128)
    for a, ka in enumerate((kx, ky, kz)):
        dk -= 1j * onp.where(onp.abs(ka) >= nyq * (1 - 1e-9), 0.0, ka) * onp.fft.rfftn(psi[..., a].astype(onp.float64))
    del psi
    dL = onp.fft.irfftn(dk, s=(RES,) * 3)
    # sigma_8 of THIS grid against the cosmology's own band-limited prediction (CLAUDE.md: never the full number)
    from hyppm.lightcone import chunk_hmc_mosaic as M
    K = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    x8 = K * 8.0
    W8 = onp.where(x8 > 1e-8, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.where(x8 > 1e-8, x8, 1) ** 3, 1.0)
    pk = M.gf.load_pk()
    Pk = onp.where(K > 0, pk(onp.where(K > 0, K, 1.0)), 0.0)
    N = RES ** 3
    s8_exp = float(onp.sqrt((wH * Pk * W8 ** 2).sum() / (N * DX ** 3)))
    s8 = float(onp.sqrt((wH * abs(dk) ** 2 * W8 ** 2).sum()) / N)
    rec = dict(std_dL=float(dL.std()), sigma8_field=s8, sigma8_expected_bandlimited=s8_exp, ratio=s8 / s8_exp,
               sigma8_cosmology=META["sigma_8"])
    print(json.dumps(rec), flush=True)
    if BSET == "abacus":
        # the P(k) table is Quijote's shape: rescale its band-limited sigma_8 to Abacus's own sigma_8 (a ~1% check, enough
        # to catch a growth-normalisation error -- Abacus's own D is normalised at z_init = 99, this project's at z = 0)
        s8_exp = s8_exp * META["sigma_8"] / 0.834
        rec.update(sigma8_expected_bandlimited=s8_exp, ratio=s8 / s8_exp)
        print("abacus-rescaled:", json.dumps(rec), flush=True)
    assert 0.97 < s8 / s8_exp < 1.03, "linear field miscalibrated"
    OUT.mkdir(parents=True, exist_ok=True)
    if BSET == "abacus":                                          # 2LPT displacements of the SAME field, for our runs
        from hyppm.ic.local_2lpt import fft_2lpt
        jax.config.update("jax_enable_x64", True)
        p1, p2 = (onp.asarray(v, onp.float32) for v in fft_2lpt(jnp.asarray(dL), BOX))
        onp.save(OUT / "psi1_512.npy", p1); onp.save(OUT / "psi2_512.npy", p2)
        del p1, p2
    onp.save(OUT / f"dL_{BSET}_512.npy", dL.astype(onp.float32))
    json.dump(rec, open(OUT / "prep.json", "w"), indent=1)


def load_dL():
    d = onp.load(OUT0 / f"dL_{BSET}_512.npy")
    if RES != 512:                                            # 2026-11-18: coarser particle grids get the EXACT Fourier truncation of the shared field
        A = onp.fft.rfftn(d.astype(onp.float64))
        i = onp.r_[0:RES // 2, 512 - RES // 2:512]
        A = A[i][:, i][:, :, :RES // 2 + 1].copy()
        A[RES // 2], A[:, RES // 2], A[:, :, RES // 2] = 0.0, 0.0, 0.0
        d = (onp.fft.irfftn(A, s=(RES,) * 3) * (RES / 512) ** 3).astype(onp.float32)
    return d


# ---------------------------------------------------------------- pmwd
def run_pmwd(mesh, nstep, outer_jit):
    sys.path.insert(0, str(Path.home() / "pmwd"))
    from pmwd import Configuration, Cosmology, boltzmann, lpt, nbody
    from pmwd.boltzmann import growth
    from pmwd.pm_util import fftfwd
    a0 = 1.0 / 64
    conf = Configuration(ptcl_spacing=DX, ptcl_grid_shape=(RES,) * 3, mesh_shape=mesh, lpt_order=2,
                         a_start=a0, a_stop=A_END, a_nbody_maxstep=(A_END - a0) / nstep * 1.0000001)
    assert conf.a_nbody_num == nstep, conf.a_nbody_num
    # A_s only sets pmwd's own linear power, which is not used: the modes are given
    cosmo = Cosmology(conf, A_s_1e9=2.13, n_s=META["n_s"], Omega_m=META["Omega_m"], Omega_b=META["Omega_b"], h=META["h"])
    cosmo = jax.block_until_ready(boltzmann(cosmo, conf))
    # pmwd's growth is normalised in matter domination (D ~ a), NOT D(1) = 1: the z = 0 linear field must be divided
    # by its D(a = 1) (~0.79 here) -- without this pmwd evolves a field 0.61x too weak in power
    # D(a = 1) from a configuration whose growth table REACHES a = 1: with a_stop < 1 (Abacus, z = 0.2) pmwd's table ends at
    # a_stop and growth(1.0) is extrapolated -- the first Abacus pmwd runs were -17% in power at k < 0.1 for exactly this
    conf1 = Configuration(ptcl_spacing=DX, ptcl_grid_shape=(4,) * 3, mesh_shape=1, lpt_order=2, a_start=a0, a_stop=1.0)
    cosmo1 = boltzmann(Cosmology(conf1, A_s_1e9=2.13, n_s=META["n_s"], Omega_m=META["Omega_m"], Omega_b=META["Omega_b"],
                                 h=META["h"]), conf1)
    D1 = float(growth(jnp.asarray(1.0, conf1.cosmo_dtype), cosmo1, conf1))
    modes = fftfwd(jnp.asarray(load_dL() / D1, conf.float_dtype), norm=conf.ptcl_spacing)   # [L^3], pmwd's convention

    def sim(m):
        p, o = lpt(m, cosmo, conf)
        p, o = nbody(p, o, cosmo, conf)
        return p

    fwd = lambda m: sim(m).disp

    # pmwd's intended use: lpt / nbody_step are jitted inside, nbody is a Python loop over steps -- NO outer jit (an
    # outer jit unrolls all steps into one program; XLA then plans 40 GiB of temporaries at 1x mesh, 266 GiB at 2x)
    # outer_jit=1 wraps lpt + nbody in one jit: faster when XLA's plan fits (1x mesh, 63 steps: 9.85 s fwd / 35.5 s
    # grad vs 17.2 / 59.2 without), but at 2x mesh it plans 266 GiB and at 16 steps the gradient plans 145 GiB
    F = jax.jit(fwd) if outer_jit else fwd
    disp, t1, tw = warm(F, modes)
    peak_fwd = gpu_peak()
    # LPT alone (the IC stage), for the breakdown
    _, _, t_lpt = warm(jax.jit(lambda m: lpt(m, cosmo, conf)[0].disp), modes)
    del disp
    ptcl = sim(modes)                                            # the simulation's own particles (pmid + disp)
    pos = onp.asarray(ptcl.pos(dtype=jnp.float64))
    del ptcl
    # gradient: d/d modes of <c, disp> through lpt + nbody (pmwd's hand-written reversible adjoint)
    ct = jax.random.normal(jax.random.PRNGKey(1), (RES ** 3, 3), conf.float_dtype) * 1e-3
    g = (jax.jit if outer_jit else (lambda f_: f_))(lambda m, c: jax.vjp(fwd, m)[1](c)[0])
    try:
        _, tg1, tgw = warm(g, modes, ct, rep=1)
    except Exception as e:                                       # noqa: BLE001  (report, do not fake)
        tg1 = tgw = None
        print(f"pmwd gradient failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
    rec = dict(code="pmwd", mesh=f"{mesh}x ({RES * mesh}^3)", nstep=nstep, a_start=a0, lpt="2LPT", integrator="FastPM KDK",
               outer_jit=bool(outer_jit), D1_pmwd=D1,
               t_forward=tw, t_forward_first=t1, t_lpt=t_lpt, t_grad=tgw, t_grad_first=tg1, gpu_peak_fwd_gib=peak_fwd, gpu_peak_gib=gpu_peak())
    save_result(f"pmwd_m{mesh}_n{nstep}" + ("" if outer_jit else "_nojit"), pos, rec)


# ---------------------------------------------------------------- JaxPM
def run_jaxpm(nstep, mf=1):
    """JaxPM at mesh factor mf (2026-11-04: mf = 2 = the 2x force mesh, 1024^3 for 512^3 particles): the linear field Fourier-
    interpolated onto the mf-times finer mesh (exact zero-padding of the 512^3 modes, sanctioned), the 512^3 lattice particles at
    absolute mesh positions (paint_absolute_pos=True), 2LPT at a = 0.1 by JaxPM's own lpt, diffrax LeapfrogMidpoint; the gradient
    is jax.vjp of the final positions wrt the linear field (JaxPM has no hand-written adjoint: diffrax's checkpointed autodiff)."""
    import jax_cosmo as jc
    from diffrax import ConstantStepSize, LeapfrogMidpoint, ODETerm, SaveAt, diffeqsolve
    from jaxpm.pm import lpt, make_diffrax_ode
    a0 = 0.1
    mk = lambda: jc.Planck15(Omega_c=META["Omega_m"] - META["Omega_b"], Omega_b=META["Omega_b"], h=META["h"],
                             n_s=META["n_s"], sigma8=META["sigma_8"])
    NM = RES * mf
    mesh = (NM,) * 3
    dLh = load_dL()
    if mf > 1:
        A = onp.fft.rfftn(dLh.astype(onp.float32))
        h = RES // 2
        Bk = onp.zeros((NM, NM, NM // 2 + 1), onp.complex64)
        for sx, dx_ in ((slice(0, h), slice(0, h)), (slice(-h, None), slice(NM - h, None))):
            for sy, dy_ in ((slice(0, h), slice(0, h)), (slice(-h, None), slice(NM - h, None))):
                Bk[dx_, dy_, :h + 1] = A[sx, sy, :h + 1]
        dLh = (onp.fft.irfftn(Bk, s=mesh) * mf ** 3).astype(onp.float32)
        del A, Bk
    dl = jnp.asarray(dLh, jnp.float32)
    del dLh
    if mf == 1:
        term = ODETerm(make_diffrax_ode(mesh, paint_absolute_pos=False))

        def fwd(dl, cosmo):
            dx, p, _ = lpt(cosmo, dl, particles=None, a=a0, order=2)
            sol = diffeqsolve(term, LeapfrogMidpoint(), t0=a0, t1=A_END, dt0=(A_END - a0) / nstep, y0=jnp.stack([dx, p]),
                              args=cosmo, saveat=SaveAt(t1=True), stepsize_controller=ConstantStepSize(), max_steps=nstep + 2)
            return sol.ys[-1, 0]                                 # displacement, grid units
        q0 = onp.stack(onp.meshgrid(*[onp.arange(RES, dtype=onp.float64)] * 3, indexing="ij"), -1)
        to_pos = lambda o: (q0 + onp.asarray(o, onp.float64)) * DX
        ct_shape = mesh + (3,)
    else:
        # 2026-11-18: JaxPM 0.1.6's cic_read / cic_paint reshape the particles to the MESH's shape (written for 1 particle per cell, for
        # its sharded path), so a 2x force mesh cannot run as shipped ("cannot reshape (N_p, 3) into (N_m, N_m, N_m, 3)"). Single device,
        # no sharding: route both through JaxPM's own flat-list kernels (_cic_read_impl / _cic_paint_impl), arithmetic unchanged.
        import jaxpm.painting as _JP
        import jaxpm.pm as _JPM

        def _read(grid_mesh, positions, halo_size=0, sharding=None):
            assert sharding is None
            return _JP._cic_read_impl(grid_mesh, positions.reshape(-1, 3)).reshape(positions.shape[:-1])

        def _paint(grid_mesh, positions, weight=1., halo_size=0, sharding=None):
            # JaxPM assumes 1 particle per mesh cell (mean painted density 1, which its force normalisation relies on); with mf^3
            # cells per particle each particle carries the mass of mf^3 cells (first run without this: power low by 8x at all k)
            assert sharding is None
            return _JP._cic_paint_impl(grid_mesh, positions.reshape(-1, 3), weight * float(mf ** 3))
        for _m in (_JP, _JPM):
            if hasattr(_m, "cic_read"):
                _m.cic_read = _read
            if hasattr(_m, "cic_paint"):
                _m.cic_paint = _paint
        term = ODETerm(make_diffrax_ode(mesh, paint_absolute_pos=True))
        qg = jnp.asarray((onp.stack(onp.meshgrid(*[onp.arange(RES, dtype=onp.float32) * mf] * 3, indexing="ij"), -1)).reshape(-1, 3))

        def fwd(dl, cosmo):
            dx, p, _ = lpt(cosmo, dl, particles=qg, a=a0, order=2)
            sol = diffeqsolve(term, LeapfrogMidpoint(), t0=a0, t1=A_END, dt0=(A_END - a0) / nstep, y0=jnp.stack([qg + dx, p]),
                              args=cosmo, saveat=SaveAt(t1=True), stepsize_controller=ConstantStepSize(), max_steps=nstep + 2)
            return sol.ys[-1, 0]                                 # absolute positions, fine-mesh units
        to_pos = lambda o: onp.asarray(o, onp.float64) * (BOX / NM)
        ct_shape = (RES ** 3, 3)
    f = jax.jit(fwd)
    out, t1, tw = warm(f, dl, mk())
    peak_fwd = gpu_peak()
    _, _, t_lpt = warm(jax.jit(lambda d, cosmo: lpt(cosmo, d, particles=None if mf == 1 else qg, a=a0, order=2)[0]), dl, mk())
    pos = to_pos(out)
    del out
    ct = jax.random.normal(jax.random.PRNGKey(1), ct_shape, jnp.float32) * 1e-3
    g = jax.jit(lambda d, c, cosmo: jax.vjp(lambda d_: fwd(d_, cosmo), d)[1](c)[0])
    try:
        _, tg1, tgw = warm(g, dl, ct, mk(), rep=1)
    except Exception as e:                                       # noqa: BLE001
        tg1 = tgw = None
        print(f"jaxpm gradient failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
    rec = dict(code="JaxPM", mesh=f"{mf}x ({NM}^3)", nstep=nstep, a_start=a0, lpt="2LPT",
               patch=("cic_read / cic_paint routed through JaxPM's flat-list kernels (0.1.6 reshapes particles to the mesh shape); particle mass "
                      "= mf^3 mesh cells (JaxPM's force normalisation assumes mean painted density 1)" if mf > 1 else None),
               integrator="diffrax LeapfrogMidpoint, constant steps", t_forward=tw, t_forward_first=t1, t_lpt=t_lpt,
               t_grad=tgw, t_grad_first=tg1, gpu_peak_fwd_gib=peak_fwd, gpu_peak_gib=gpu_peak())
    save_result(f"jaxpm{'_m%d' % mf if mf > 1 else ''}_n{nstep}", pos.reshape(-1, 3), rec)


# ---------------------------------------------------------------- ours (production chunk code, one periodic box, CIC)
def run_ours():
    from hyppm.lightcone import chunk_hmc_mosaic as M
    from discodj import DiscoDJ
    jax.config.update("jax_enable_x64", True)
    # BENCH_AINI / BENCH_NP / BENCH_2LPT0 (2026-10-15, LPT-start experiments): start time, BullFrog steps, and whether the
    # initial state carries psi_2 (1: 2LPT -- required for a late start; 0: the original Zel'dovich start at z = 127)
    A_INI, N_P = float(os.environ.get("BENCH_AINI", 1.0 / 128.0)), int(os.environ.get("BENCH_NP", 16))
    LPT2 = os.environ.get("BENCH_2LPT0", "0") == "1"
    M.N_P, M.A_INI = N_P, A_INI
    M.DX, M.A_END = DX, A_END                                     # read at call time (Abacus: dx = 3.9, stop at z = 0.2)
    kw = dict(Omega_c=META["Omega_m"] - META["Omega_b"], Omega_b=META["Omega_b"], h=META["h"], n_s=META["n_s"],
              sigma8=META["sigma_8"])
    cosmo = DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=kw, precision="double").with_timetables().cosmo
    G = M.make_global(RES, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)
    CH = M.make_chunk(RES, 0, cosmo, G["sched"], G["src"])
    R = CH["raw"]
    if BSET == "abacus":
        P1 = jnp.asarray(onp.load(OUT0 / "psi1_512.npy").reshape(-1, 3)); P2 = jnp.asarray(onp.load(OUT0 / "psi2_512.npy").reshape(-1, 3))
    else:
        P1 = jnp.asarray(onp.load(QC / "gp_grid_512.npy").astype(onp.float32).reshape(-1, 3))
        P2 = jnp.asarray(onp.load(SPLIT / "psi2_grid_512.npy").astype(onp.float32).reshape(-1, 3))
    Q, OWN = jnp.asarray(CH["q_host"]), jnp.asarray(CH["own_host"])
    lr = lambda d: M.lr.long_range_l0_potential_periodic(d.reshape((RES,) * 3), DX, F=4, alpha=1.8, order=5, n_v=2, n_dc=2)
    consts = [tuple(float(v) for v in c) for c in R["consts"]]
    step = jax.jit(lambda x, pi, ph, c: R["step"](x, pi, M.lr.force_from_l0_potential(ph, DX, F=4, order=5), c))
    dep, phi = jax.jit(R["lpt_dep"]), jax.jit(lr)

    def fwd():
        dens = dep(P1, P2, Q, OWN) - 1.0                          # the 2LPT long-range source, all N_P epochs
        phis = [phi(dens[k]) for k in range(N_P)]
        del dens
        x, pi = M.driver.initial_state(cosmo, Q, P1, P2 if LPT2 else jnp.zeros_like(P1), A_INI)
        x, pi = x.astype(M.DT), pi.astype(M.DT)
        for k, c in enumerate(consts):
            x, pi = step(x, pi, phis[k], c)
        return x

    x, t1, tw = warm(lambda: fwd())
    pos = onp.asarray(x).astype(onp.float64)
    del x
    rec = dict(code="HYP-PM (ours)", mesh=f"1x ({RES}^3), split multigrid: 2LPT long range + local short range",
               nstep=N_P, a_start=A_INI, start_state="2LPT" if LPT2 else "ZA", lpt="2LPT (psi_1 Quijote, psi_2 ours)", integrator="BullFrog",
               mass_assignment="CIC" if M.PM_ORDER == 2 else "TSC", t_forward=tw, t_forward_first=t1,
               t_grad=None, note="gradient: see the lightcone-chunk timing (quijote_cic_vs_tsc.py time 2)")
    default = A_INI == 1.0 / 128.0 and N_P == 16 and not LPT2
    rec["schedule"] = os.environ.get("CH_SCHED", "") or "uniform in D"
    save_result("ours_cic_n16" if default else f"ours_cic_a{A_INI:.4g}_n{N_P}{'_2lpt' if LPT2 else '_za'}"
                + os.environ.get("BENCH_TAG_SUFFIX", ""), pos, rec)


# ---------------------------------------------------------------- ours, PERIODIC convf prototype (2026-11-15, "DiffPM" idea 5)
def run_oursp():
    """One periodic box with the convf step's SHAPE and no tile overhead (no buffer, no ghost shell, no B_k, no lightcone crossing):
    per step ONE CIC deposit, the EVOLVED density's exact split force, one 3-channel gather --
      short range: the production multilevel Gaussian sum (sg.make_open_multilevel) on a WRAP-padded mesh (BENCH_PAD cells), cropped
                   (BENCH_SR=gsum: the periodic single-level Gaussian sum, sg.force_periodic_potential -- the exact-wrap control);
      long range:  anti-alias Gaussian + F = 4 restriction, the periodic L0 multigrid solve, quintic prolongation, 4th-order gradient
                   (lr.gaussian_restrict / solve_periodic) of the SAME deposit.
    No FFT in the force. Gradient: the reversible adjoint (back_lc's rule: state stepped backwards, per-step VJP of the acceleration),
    from a random cotangent on the final positions, through the 2LPT start to (psi_1, psi_2). BENCH_FD=1: a directional finite
    difference of that gradient. Env: BENCH_AINI (0.1), BENCH_NP (8), BENCH_PAD (32), BENCH_SR (ml), HYPPM_SR_PALLAS."""
    os.environ.setdefault("CH_PM_ORDER", "2")
    from hyppm.lightcone import chunk_hmc_mosaic as M
    from discodj import DiscoDJ
    jax.config.update("jax_enable_x64", True)
    A_INI, N_P = float(os.environ.get("BENCH_AINI", 0.1)), int(os.environ.get("BENCH_NP", 8))
    PADW, SR = int(os.environ.get("BENCH_PAD", 32)), os.environ.get("BENCH_SR", "ml")
    M.N_P, M.A_INI = N_P, A_INI
    M.DX, M.A_END = DX, A_END
    kw = dict(Omega_c=META["Omega_m"] - META["Omega_b"], Omega_b=META["Omega_b"], h=META["h"], n_s=META["n_s"], sigma8=META["sigma_8"])
    cosmo = DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=kw, precision="double").with_timetables().cosmo
    G = M.make_global(RES, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)
    CH = M.make_chunk(RES, 0, cosmo, G["sched"], G["src"])
    DT, ORD, n, chs = M.DT, M.PM_ORDER, RES ** 3, 2 ** 21
    CONSTS = jnp.asarray(CH["raw"]["consts"], DT)
    if RES == 512:
        P1 = jnp.asarray(onp.load(QC / "gp_grid_512.npy").astype(onp.float32).reshape(-1, 3))
        P2 = jnp.asarray(onp.load(SPLIT / "psi2_grid_512.npy").astype(onp.float32).reshape(-1, 3))
    else:
        P1 = jnp.asarray(onp.load(R256 / f"psi1_{RES}.npy").astype(onp.float32).reshape(-1, 3))
        P2 = jnp.asarray(onp.load(R256 / f"psi2_{RES}.npy").astype(onp.float32).reshape(-1, 3))
    Q = jnp.asarray(CH["q_host"])
    sd, _ = M.sg.fit_kernel_potential(1.8, DX)
    NPAD = RES + 2 * PADW
    if SR == "ml":
        _, si = M.sg.make_open_multilevel(sd, NPAD)
        pot, der = si["potential"], si["deriv"]
        print(f"[oursp] short range multilevel on the wrap-padded {NPAD}^3 mesh: fine sigmas/h {[round(v, 1) for v in si['fine_sigmas_h']]}, "
              f"moved {[round(v, 1) for v in si['moved_sigmas_h']]}", flush=True)
    crop = lambda u: u[PADW:PADW + RES, PADW:PADW + RES, PADW:PADW + RES]

    def fold(u):                                             # the transpose of the wrap pad
        for a in range(3):
            core = jax.lax.slice_in_dim(u, PADW, PADW + RES, axis=a)
            lo, hi = jax.lax.slice_in_dim(u, 0, PADW, axis=a), jax.lax.slice_in_dim(u, PADW + RES, NPAD, axis=a)
            ix = [slice(None)] * 3
            ix[a] = slice(RES - PADW, RES); core = core.at[tuple(ix)].add(lo)
            ix[a] = slice(0, PADW); core = core.at[tuple(ix)].add(hi)
            u = core
        return u

    def sr_lin(m):
        if SR != "ml":
            return M.sg.force_periodic_potential(m, sd).astype(DT)
        u = pot(jnp.pad(m, PADW, mode="wrap"))
        return jnp.stack([crop(der(u, a)).astype(DT) for a in range(3)])

    def sr_T(Gc):                                            # pot symmetric, der antisymmetric (zero pad), crop^T = embed, wrap^T = fold
        v = sum(-der(jnp.pad(Gc[a], PADW), a) for a in range(3)).astype(DT)
        return fold(pot(v)).astype(DT)

    if SR == "ml":
        @jax.custom_vjp
        def sr(m):
            return sr_lin(m)
        sr.defvjp(lambda m: (sr_lin(m), None), lambda _r, Gc: (sr_T(Gc),))
    else:
        sr = sr_lin

    def lrf(m):
        phi = M.lr.solve_periodic(M.lr.gaussian_restrict(m, 1.8 * 4 * DX, DX, 4, 5), 4 * DX, 2, 2)
        return (-M.lr.grad4_fine(M.lr.prolong_lagrange(phi, 4, 5), DX)).astype(DT)

    def accel(x):
        m = M.scatter_multi_scan(x, jnp.ones((n, 1), DT), RES, BOX, chs, ORD)[0].reshape((RES,) * 3) - 1.0
        return M.gather_multi(sr(m) + lrf(m), x, RES, BOX, chs, ORD)

    init = lambda p1, p2: tuple(v.astype(DT) for v in M.driver.initial_state(cosmo, Q, p1, p2, A_INI))

    def fwd_(p1, p2):
        x0, pi0 = init(p1, p2)

        def body(c_, c):
            x, pi = c_
            x_mid = x + c[0] * pi
            pi1 = c[2] * pi + c[3] * accel(x_mid)
            return (x_mid + c[1] * pi1, pi1), None
        return jax.lax.scan(body, (x0, pi0), CONSTS)[0]

    def bwd_(p1, p2, x, pi, gx):
        def body(c_, c):
            x, pi, xb, pib = c_
            d1, d2, al, be = c[0], c[1], c[2], c[3]
            x_mid = x - d2 * pi
            A_, vjp = jax.vjp(accel, x_mid)
            pi0 = (pi - be * A_) / al
            pib1 = pib + d2 * xb
            xb_mid = xb + be * vjp(pib1)[0]
            return (x_mid - d1 * pi0, pi0, xb_mid, al * pib1 + d1 * xb_mid), None
        (_, _, xb, pib), _ = jax.lax.scan(body, (x, pi, gx, jnp.zeros_like(gx)), CONSTS, reverse=True)
        return jax.vjp(init, p1, p2)[1]((xb, pib))
    fwd, bwd = jax.jit(fwd_), jax.jit(bwd_)

    if SR == "ml":                                           # transpose dot-product test of the short range (same code path, the real mesh)
        k_ = jax.random.split(jax.random.PRNGKey(3), 2)
        m_, G_ = jax.random.normal(k_[0], (RES,) * 3, DT), jax.random.normal(k_[1], (3, RES, RES, RES), DT)
        l_ = float(jnp.sum(G_.astype(jnp.float64) * jax.jit(sr_lin)(m_)))
        r_ = float(jnp.sum(jax.jit(sr_T)(G_).astype(jnp.float64) * m_))
        print(f"[oursp] short-range transpose dot-product test rel {abs(l_ - r_) / abs(l_):.1e}", flush=True)
        del m_, G_
    (x, pi), t1, tw = warm(lambda: fwd(P1, P2))
    pk_f = gpu_peak()
    FD = os.environ.get("BENCH_FD", "0")
    gx = jax.random.normal(jax.random.PRNGKey(1), x.shape, DT)
    if FD == "2":                                             # smooth cotangent + smooth direction: a white pair probes the chaotic small scales
        gx = P1.astype(DT) / jnp.std(P1)
    g, tb1, tbw = warm(lambda: bwd(P1, P2, x, pi, gx))
    rec = dict(code="HYP-PM (ours), periodic convf prototype", mesh=f"1x ({RES}^3), periodic; evolved-source split: short range {SR}"
               + (f" on a {PADW}-cell wrap pad" if SR == "ml" else "") + " + L0 multigrid long range", nstep=N_P, a_start=A_INI,
               start_state="2LPT", integrator="BullFrog", mass_assignment="CIC" if ORD == 2 else "TSC", t_forward=tw, t_forward_first=t1,
               t_backward=tbw, t_grad=tw + tbw, gpu_peak_fwd_gib=pk_f, gpu_peak_gib=gpu_peak(), sr_pallas=os.environ.get("HYPPM_SR_PALLAS", "0"))
    print(f"[oursp] forward {tw:.2f} s, backward {tbw:.2f} s (gradient = {tw + tbw:.2f} s)", flush=True)
    if FD in ("1", "2"):               # d/dh sum(gx . x_final(P1 + h v)) vs <g_P1, v>, central, float32 states
        v = jax.random.normal(jax.random.PRNGKey(5), P1.shape, DT)
        v = v * (jnp.std(P1) / jnp.std(v))
        if FD == "2":
            v = jnp.roll(P1.reshape(RES, RES, RES, 3), (RES // 5, RES // 7, RES // 3), (0, 1, 2)).reshape(-1, 3)[:, ::-1].astype(DT)
        ana = float(jnp.sum(g[0].astype(jnp.float64) * v))
        rec["fd"] = []
        for h in (3e-2, 1e-2, 3e-3):
            fp = float(jnp.sum(gx.astype(jnp.float64) * (fwd(P1 + h * v, P2)[0].astype(jnp.float64) - x)))
            fm = float(jnp.sum(gx.astype(jnp.float64) * (fwd(P1 - h * v, P2)[0].astype(jnp.float64) - x)))
            rec["fd"].append(dict(h=h, fd=(fp - fm) / (2 * h), analytic=ana, rel=abs((fp - fm) / (2 * h) - ana) / abs(ana)))
            print(f"[oursp] FD h {h:g}: {(fp - fm) / (2 * h):.6e} vs analytic {ana:.6e} (rel {rec['fd'][-1]['rel']:.1e})", flush=True)
    pos = onp.asarray(x).astype(onp.float64)
    del x, pi, g, gx
    save_result(f"oursp_{SR}_a{A_INI:.4g}_n{N_P}" + (f"_pad{PADW}" if SR == "ml" and PADW != 32 else "") + (f"_r{RES}" if RES != 512 else "") + os.environ.get("BENCH_TAG_SUFFIX", ""), pos, rec)



# ---------------------------------------------------------------- FastPM (run separately on a CPU node)
# bigfile, read and written directly (the python package does not build here): a block is a directory holding raw
# little-endian files 000000.. (NFILE of them, items concatenated), a text `header` (DTYPE, NMEMB, NFILE, per file
# "%06X: nitems : cksum : sysvcksum") and `attr-v2` ("name dtype nmemb hexbytes #HUMANE [ values ]"). Verified on a
# FastPM-written 64^3 field: byte-sum checksum and sysv fold match, layout = numpy rfftn (x, y, z), delta_k = rfftn/N.
def _bf_cksum(buf):
    s = int(onp.frombuffer(buf, onp.uint8).astype(onp.uint64).sum()) & 0xFFFFFFFF
    r = (s & 0xFFFF) + (s >> 16)
    return s, (r & 0xFFFF) + (r >> 16)


def _bf_attr(name, arr):
    arr = onp.ascontiguousarray(arr)
    dt = arr.dtype.str
    hum = " ".join(f"{v:g}" if arr.dtype.kind == "f" else str(v) for v in arr.ravel())
    return f"{name} {dt} {arr.size} {arr.tobytes().hex().upper()} #HUMANE [ {hum} ]\n"


def fastpm_ic():
    d = OUT0 / "fastpm" / "lineark" / "LinearDensityK"
    d.mkdir(parents=True, exist_ok=True)
    dk = (onp.fft.rfftn(load_dL().astype(onp.float64)) / RES ** 3).astype(onp.complex64)    # FastPM: rfftn / N
    buf = dk.tobytes()
    cs, sv = _bf_cksum(buf)
    (d / "000000").write_bytes(buf)
    (d / "header").write_text(f"DTYPE: <c8\nNMEMB: 1\nNFILE: 1\n000000: {dk.size} : {cs} : {sv}\n")
    (d / "attr-v2").write_text(_bf_attr("BoxSize", onp.array([BOX], "<f8")) + _bf_attr("Nmesh", onp.array([RES], "<i4"))
                               + _bf_attr("ndarray.ndim", onp.array([3], "<i4"))
                               + _bf_attr("ndarray.shape", onp.array(dk.shape, "<i8"))
                               + _bf_attr("ndarray.strides", onp.array([dk.shape[1] * dk.shape[2], dk.shape[2], 1], "<i8")))
    print("wrote", d, dk.shape, flush=True)


def _bf_read(block, dtype, nmemb):
    hdr = (block / "header").read_text().split("\n")
    nfile = int([l_ for l_ in hdr if l_.startswith("NFILE")][0].split(":")[1])
    parts = [onp.fromfile(block / f"{i:06X}", dtype=dtype) for i in range(nfile)]
    return onp.concatenate(parts).reshape(-1, nmemb)


def run_fastpm(tag):
    d = Path(os.environ.get("FASTPM_DIR", str(OUT / "fastpm"))) / tag
    pos = _bf_read(d / os.environ.get("FASTPM_SNAP", "fpm_1.0000") / "1" / "Position", "<f4", 3)
    assert pos.shape[0] == RES ** 3, pos.shape
    if os.environ.get("BENCH_POS_DIR"):                        # 2026-11-03: lattice order from the particle IDs (checked against q below)
        pid = _bf_read(d / os.environ.get("FASTPM_SNAP", "fpm_1.0000") / "1" / "ID", "<u8", 1)[:, 0]
        pos = pos[onp.argsort(pid, kind="stable")]
        q = onp.stack(onp.meshgrid(*[onp.arange(RES, dtype=onp.float32) * DX] * 3, indexing="ij"), -1).reshape(-1, 3)
        dd = pos[:: 997] - q[:: 997]; dd -= BOX * onp.round(dd / BOX)
        rms = float(onp.sqrt((dd ** 2).sum(-1).mean()))
        print(f"[fastpm] ID-sorted displacement rms {rms:.2f} Mpc/h (lattice order check)", flush=True)
        assert rms < 25.0, "FastPM IDs are not the C-order lattice index"
        del q, dd
    meta = json.load(open(d / "timing.json"))
    rec = dict(code="FastPM", **meta)
    rec.setdefault("t_grad", None)
    save_result(f"fastpm_{tag}", pos.astype(onp.float64), rec)


# ---------------------------------------------------------------- compare
def load_truth():
    if BSET == "abacus":
        return onp.load(TRUTH)["delta_deconv"].astype(onp.float64)
    return onp.load(TRUTH).astype(onp.float64)


def compare():
    truth = load_truth()
    T = onp.fft.rfftn(truth)
    kx, ky, kz = kgrid()
    K = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    knyq = onp.pi / DX
    bands = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 1.0), (1.0, knyq)]
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, knyq, 31)
    Pb = wH * abs(T) ** 2
    rec = dict(prep=json.load(open(OUT0 / "prep.json")), runs={}, dataset=BSET, box=BOX, z_end=1.0 / A_END - 1.0)
    # the truth's own power per shell (Abacus: a 3% subsample, so its shot noise caps r(k) -- the plots draw the ceiling)
    rec["truth_shells"] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s_ = (K >= lo) & (K < hi)
        if s_.any():
            rec["truth_shells"].append((float(onp.sqrt(lo * hi)), float(Pb[s_].sum() / wH[s_].sum() * DX ** 3 / RES ** 3)))
    if BSET == "abacus":
        rec["P_shot"] = float(onp.load(TRUTH)["P_shot"])
    for mf in sorted(sum([list(d_.glob("meta_*.json")) for d_ in DIRS], [])):
        m = json.load(open(mf))
        A = onp.fft.rfftn(onp.load(mf.parent / f"delta_{m['tag']}.npy").astype(onp.float64))
        Pa, X = wH * abs(A) ** 2, wH * (A * T.conj()).real
        b = {}
        for lo, hi in bands:
            s = (K > lo) & (K <= hi)
            b[f"{lo:g}-{hi:.3g}"] = dict(P_ratio_minus_1=float(Pa[s].sum() / Pb[s].sum() - 1),
                                         one_minus_r=float(1 - X[s].sum() / onp.sqrt(Pa[s].sum() * Pb[s].sum())))
        sh = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (K >= lo) & (K < hi)
            if s.any():
                sh.append((float(onp.sqrt(lo * hi)), float(Pa[s].sum() / Pb[s].sum() - 1),
                           float(1 - X[s].sum() / onp.sqrt(Pa[s].sum() * Pb[s].sum()))))
        m.update(bands=b, shells=sh)
        rec["runs"][m["tag"]] = m
        tg = m.get("t_grad")
        print(f"{m['tag']:22s} fwd {m['t_forward']:7.2f} s  grad {tg if tg is None else round(tg, 2)!s:>7}  | "
              + "  ".join(f"[{k_}] {v['P_ratio_minus_1']:+.3f} {v['one_minus_r']:.1e}" for k_, v in b.items()), flush=True)
    json.dump(rec, open(REPO / "results" / ("bench_codes_matched_ic.json" if BSET == "quijote" else f"bench_codes_matched_ic_{BSET}.json"), "w"), indent=1)


if __name__ == "__main__":
    if MODE == "prep":
        prep()
    elif MODE == "pmwd":
        run_pmwd(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1)
    elif MODE == "jaxpm":
        run_jaxpm(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    elif MODE == "ours":
        run_ours()
    elif MODE == "oursp":
        run_oursp()
    elif MODE == "fastpm_ic":
        fastpm_ic()
    elif MODE == "fastpm":
        run_fastpm(sys.argv[2])
    elif MODE == "pos":                                       # 2026-11-02: external positions (LNCA, map2map, ...)
        tag_, posf, metaf = sys.argv[2], sys.argv[3], sys.argv[4]
        rec_ = json.load(open(metaf))
        rec_.setdefault("t_grad", None)
        pos_ = onp.load(posf, mmap_mode="r")
        assert pos_.shape[-1] == 3 and pos_.size == 3 * RES ** 3, pos_.shape
        save_result(tag_, onp.asarray(pos_, onp.float64).reshape(-1, 3), rec_)
    elif MODE == "import":                                    # 2026-11-02: a density from the same CIC + deconvolution analysis
        tag_, deltaf, metaf = sys.argv[2], sys.argv[3], sys.argv[4]
        rec_ = json.load(open(metaf))
        rec_.setdefault("t_grad", None)
        d_ = onp.load(deltaf).astype(onp.float64)
        assert d_.shape == (RES,) * 3, d_.shape
        OUT.mkdir(parents=True, exist_ok=True)
        onp.save(OUT / f"delta_{tag_}.npy", d_.astype(onp.float32))
        s_ = d_.std()
        rec_["evolved"] = dict(sigma=float(s_), skew=float(((d_ - d_.mean()) ** 3).mean() / s_ ** 3), max=float(d_.max()))
        rec_["tag"], rec_["gpu"] = tag_, rec_.get("gpu", "imported")
        rec_["imported_from"] = deltaf
        json.dump(rec_, open(OUT / f"meta_{tag_}.json", "w"), indent=1)
        print(json.dumps(rec_), flush=True)
    elif MODE == "compare":
        compare()
