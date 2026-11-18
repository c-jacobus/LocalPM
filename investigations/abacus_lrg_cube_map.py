"""Our MAP on the ATLAS Wiener filter's own data: the LRG cluster cube of AbacusSummit_base_c000_ph000 at z = 0.5
(user request 2026-10-04: "recreate the first figure of ATLAS/Visualizations.ipynb but show the Wiener filter vs our
MAP solve, on the same footing in the same format").

Same footing means the SAME DATA and NOISE as `ATLAS/cg_wiener/scripts/123_nbody_box_rsd_2x2.py --cluster-map`:
  * the identical redshift-space LRG NGP counts (the 123 sample: the round(nbar V) most massive CompaSO halos,
    flat-sky RSD along axis 2, s_z = x_z + v_z (1+z)/(100 E(z))) on the 512^3 / 2 Gpc/h lattice (dx = 3.906 Mpc/h),
    cut to the same (500 Mpc/h)^3 cube (origin [278, 433, 183]) -- an isolated cube, nothing observed outside it;
  * the identical noise, N^-1 = nbar dx^3 per voxel inside the cube (123's P_exc is 0 for this sample), 0 outside;
  * the tracer response calibrated against the N-body TRUTH, as 123 calibrates g, beta and T(k) against it -- here
    the HEFT bias coefficients and the LOS dispersion, fitted at the true ICs (stage `calib`), then HELD for the MAP
    (REALISTIC_HALO_MODEL.md 7.15: never let tracer parameters float against unconverged phases).

Our model: the prior domain is a periodic 1 Gpc/h super-box (256^3, the same dx) centred on the cube, the cube's
galaxies predicted by the open-boundary chunk forward of PHASE_RESULTS.md sec 32 (`run_chunk`, HO_BUF buffer, 2LPT
ghosts from the super-box field), the HEFT weights advected to z = 0.5 and deposited in redshift space with the
LOS-dispersion kernel. Abacus c000 cosmology throughout (prior P_lin and dynamics).

Stages:
  prep    (CPU) ICs -> unit-growth delta_L on 512^3 by exact Fourier truncation, the 256^3 super-box cut; the data
          cube; the IC-lattice vs NGP-voxel offset measured from the halo x IC cross phase (not assumed)
  calib   (GPU) forward at the true ICs: operator fields in redshift space, linear LSQ for the bias at k <= K_FIT,
          a short grid over the dispersion; the ceiling field forward(true IC)
  map     (GPU) preconditioned L-BFGS on the whitened super-box field with the band opened from K_START to K_FINAL
          (reference taper, smoothstep over a factor 6), s = N_S held (the `flat` arm of chunk_infer_rsd_smooth)
  figure  (CPU) the 2x2 in the Visualizations.ipynb format + r(k) of both solutions against the truth

    JAX_PLATFORMS=cpu python abacus_lrg_cube_map.py prep
    python abacus_lrg_cube_map.py calib ; python abacus_lrg_cube_map.py map ; python abacus_lrg_cube_map.py figure
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

STAGE = sys.argv[1] if len(sys.argv) > 1 else "prep"
L_FULL, N_FULL = 2000.0, 512
DX = L_FULL / N_FULL                                     # 3.90625 Mpc/h, the ATLAS lattice
SIDE = 128                                               # the cube (123's SIDE)
CUBE_O = (278, 433, 183)                                 # 123 --cluster-map origin (lrg_z0.500_maps_cluster.npz)
RES = int(os.environ.get("AL_RES", 256))                 # super-box cells; the cube sits at its centre
BOX = RES * DX
ORIGIN = (RES - SIDE) // 2
SUP_O = tuple((o - ORIGIN) % N_FULL for o in CUBE_O)
Z = 0.5
A_END = 1.0 / (1.0 + Z)
H0, OB, OC, ONU, NS, S8 = 67.36, 0.02237, 0.12, 0.0006442, 0.9649, 0.8079       # AbacusSummit c000 (Planck18)
HH = H0 / 100
COSMO = dict(Omega_c=(OC + ONU) / HH ** 2, Omega_b=OB / HH ** 2, h=HH, n_s=NS, sigma8=S8)
OM = (OC + ONU + OB) / HH ** 2
E_Z = float(onp.sqrt(OM * (1 + Z) ** 3 + 1 - OM))
ABA = "/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit"
ATL = "/pscratch/sd/c/cjacobus/atlas/cg_wiener"
# MODEL refinement (user, 2026-10-04: "rerun at 512^3"): the data, noise and Wiener comparison stay on ATLAS's 3.906
# lattice; the model's particles and mesh run at DX / FINE (FINE = 2: dx = 1.953, 512^3 per Gpc/h, the project default)
FINE = int(os.environ.get("AL_FINE", 1))
DXM, SIDEM, RESM, ORIGINM = DX / FINE, SIDE * FINE, RES * FINE, ORIGIN * FINE
RUN = Path(os.environ.get("AL_RUN", "/pscratch/sd/c/cjacobus/hyppm_runs/abacus_lrg_cube_map"
                          + ("" if FINE == 1 else f"_f{FINE}")))
RESDIR = Path(__file__).resolve().parents[1] / "results"
log = lambda *a: print(*a, flush=True)


def ngp(pos, n=N_FULL):
    """123/118's NGP: voxel i covers [i dx, (i+1) dx) in x + L/2."""
    idx = onp.floor((pos.astype(onp.float64) + L_FULL / 2) / (L_FULL / n)).astype(onp.int64) % n
    flat = (idx[:, 0] * n + idx[:, 1]) * n + idx[:, 2]
    return onp.bincount(flat, minlength=n ** 3).astype(onp.float32).reshape(n, n, n)


def cut(F, o, side):
    return F[onp.ix_(*[onp.arange(oo, oo + side) % F.shape[0] for oo in o])]


# ============================================================================== prep (CPU)
def prep():
    import asdf
    import abacusnbody.data.asdf  # noqa: F401 -- blosc
    import jax
    jax.config.update("jax_enable_x64", True)
    from discodj import DiscoDJ
    from hyppm import calibration
    RUN.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with asdf.open(f"{ABA}/ic/AbacusSummit_base_c000_ph000/ic_dens_N576.asdf", lazy_load=False) as af:
        d = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    n = d.shape[0]
    dk = onp.fft.rfftn(d); del d
    h = N_FULL // 2
    sel = onp.r_[0:h, n - h:n]
    dk = dk[sel][:, sel][:, :, :h + 1] * (N_FULL / n) ** 3              # exact Fourier truncation 576 -> 512
    dk[h, :, :] = 0; dk[:, h, :] = 0; dk[:, :, h] = 0
    dj = DiscoDJ(dim=3, res=4, boxsize=L_FULL, cosmo=COSMO, precision="double").with_timetables()
    gfac = float(dj.cosmo.Dplus(1.0)) / float(dj.cosmo.Dplus(1.0 / 100.0))     # ic_dens is at z = 99
    dL = onp.fft.irfftn(dk, s=(N_FULL,) * 3) * gfac
    log(f"[prep] ic_dens_N576 -> 512^3 unit-growth delta_L, std {dL.std():.4f} ({time.time()-t0:.0f}s)")

    # ---- the data: 123's LRG halos, NGP, real and redshift space
    H = onp.load(f"{ATL}/nbody_box_rsd/lrg_z0.500_halos.npz")
    x, v = H["x"].astype(onp.float64), H["v"].astype(onp.float64)
    s = x.copy()
    s[:, 2] += v[:, 2] * (1 + Z) / (100.0 * E_Z)
    s[:, 2] = (s[:, 2] + L_FULL / 2) % L_FULL - L_FULL / 2
    Ns, Nr = ngp(s), ngp(x)
    nbar = float(Ns.sum()) / L_FULL ** 3
    lam = nbar * DX ** 3
    M = onp.load(f"{ATL}/nbody_box_rsd/lrg_z0.500_maps_cluster.npz")
    dg_cube = cut(Ns, CUBE_O, SIDE) / lam - 1.0
    same = float(onp.abs(dg_cube[:, SIDE // 2, :] - M["delta_g_s"]).max())
    log(f"[prep] {len(x)} LRG halos, nbar {nbar:.4e}, lam {lam:.4f}/voxel; cube map vs 123's delta_g_s: max |diff| {same:.2e}")
    assert same < 1e-4, "the data cube is not 123's"

    # ---- where the IC lattice sits relative to the NGP voxels, measured: phase of the halo x delta_L cross at low k
    Lk = onp.fft.rfftn(dL); Hk = onp.fft.rfftn(Nr)
    m1 = onp.fft.fftfreq(N_FULL) * N_FULL; m3 = onp.fft.rfftfreq(N_FULL) * N_FULL
    MX, MY, MZ = onp.meshgrid(m1, m1, m3, indexing="ij", sparse=True)
    kk = onp.sqrt(MX ** 2 + MY ** 2 + MZ ** 2) * 2 * onp.pi / L_FULL
    sel = (kk > 0) & (kk < 0.08)
    X = (Hk * onp.conj(Lk))[sel]
    A = onp.stack([onp.broadcast_to(m, kk.shape)[sel] for m in (MX, MY, MZ)], 1) * 2 * onp.pi / N_FULL
    w = onp.abs(X)
    off, *_ = onp.linalg.lstsq(A * w[:, None], onp.angle(X) * w, rcond=None)   # cells: NGP sample point - IC sample point
    del Lk, Hk, X, A, w, kk; gc.collect()
    log(f"[prep] NGP-voxel minus IC-lattice offset (cells, per axis): {off[0]:+.3f} {off[1]:+.3f} {off[2]:+.3f}"
        "  (0.5 = the IC lattice is at voxel corners)")

    # ---- absolute check: sigma_8 of delta_L against the 512^3 grid's band-limited prediction (CLAUDE.md READ FIRST)
    dj2 = DiscoDJ(dim=3, res=4, boxsize=L_FULL, cosmo=COSMO, precision="double").with_timetables() \
        .with_linear_ps(transfer_function="Eisenstein-Hu")
    kx = 2 * onp.pi * onp.fft.fftfreq(N_FULL, DX); kz = 2 * onp.pi * onp.fft.rfftfreq(N_FULL, DX)
    km = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    pt = onp.where(km > 0, onp.asarray(dj2.evaluate_linear_ps(1.0, jax.numpy.asarray(onp.where(km > 0, km, 1.0)))), 0.0)
    s8 = float(calibration.sigma_R(dL, L_FULL, 8.0)); s8e = float(calibration.expected_sigma_R(pt, L_FULL, 8.0))
    log(f"[prep] sigma_8(delta_L) {s8:.4f} vs band-limited expected {s8e:.4f} (ratio {s8/s8e:.4f}); cosmology {S8}")
    assert 0.9 < s8 / s8e < 1.1, "IC amplitude miscalibrated"
    del pt, km; gc.collect()

    sup = cut(dL, SUP_O, RES)
    data = onp.zeros((RES,) * 3, onp.float32)
    data[(slice(ORIGIN, ORIGIN + SIDE),) * 3] = dg_cube
    onp.save(RUN / "dL_super_true.npy", sup.astype(onp.float64))
    onp.save(RUN / "data_super.npy", data)
    T = onp.load(f"{ATL}/nbody_box_mt/z0.500/truth_halves.npz")
    tr = [cut(T[k], CUBE_O, SIDE).astype(onp.float64) for k in ("h1", "h2")]
    tmean = [float(T[k].mean()) for k in ("h1", "h2")]
    onp.savez(RUN / "truth_cube.npz", h1=tr[0] / tmean[0] - 1, h2=tr[1] / tmean[1] - 1)
    meta = dict(cube_origin=CUBE_O, super_origin=SUP_O, res=RES, box=BOX, origin=ORIGIN, side=SIDE, dx=DX,
                nbar=nbar, lam=lam, n_halos=int(len(x)), ic_offset_cells=[float(o) for o in off],
                sigma8=s8, sigma8_expected=s8e, cosmo=COSMO, z=Z)
    json.dump(meta, open(RUN / "prep.json", "w"), indent=1)
    log(f"[prep] wrote {RUN}/{{dL_super_true,data_super}}.npy, truth_cube.npz, prep.json ({time.time()-t0:.0f}s)")


def prep_fine():
    """The true ICs on the FINE model lattice: Abacus publishes ph000's ICs only as ic_dens_N576 (k_Nyq = 0.905), so the
    576^3 modes are kept exactly and every mode beyond them is a PRIOR DRAW (seed 4242) -- the true-IC forward (used only
    for the bias calibration and the ceiling) is the truth to k = 0.905 and a realisation above. The data, the noise, the
    truth halves and the Wiener cube are the FINE = 1 run's, linked."""
    import asdf
    import abacusnbody.data.asdf  # noqa: F401 -- blosc
    import scipy.fft as sf
    import jax
    jax.config.update("jax_enable_x64", True)
    from discodj import DiscoDJ
    from hyppm import calibration
    RUN.mkdir(parents=True, exist_ok=True)
    base = Path(str(RUN).rsplit("_f", 1)[0])
    for f in ("prep.json", "data_super.npy", "truth_cube.npz", "atlas_wf_cluster_3d.npz"):
        if not (RUN / f).exists():
            os.symlink(base / f, RUN / f)
    W = 64; t0 = time.time()
    with asdf.open(f"{ABA}/ic/AbacusSummit_base_c000_ph000/ic_dens_N576.asdf", lazy_load=False) as af:
        d = onp.asarray(af.tree["data"]["density"], dtype=onp.float64)
    n, N = d.shape[0], N_FULL * FINE
    dk = sf.rfftn(d, workers=W); del d
    dj = DiscoDJ(dim=3, res=4, boxsize=L_FULL, cosmo=COSMO, precision="double").with_timetables() \
        .with_linear_ps(transfer_function="Eisenstein-Hu")
    gfac = float(dj.cosmo.Dplus(1.0)) / float(dj.cosmo.Dplus(1.0 / 100.0))
    # a prior draw on the fine lattice, then the 576^3 modes overwritten by the truth's
    dxf = L_FULL / N
    k1 = (2 * onp.pi * onp.fft.fftfreq(N, dxf)).astype(onp.float32); k3 = (2 * onp.pi * onp.fft.rfftfreq(N, dxf)).astype(onp.float32)
    km = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    pk = onp.asarray(dj.evaluate_linear_ps(1.0, jax.numpy.asarray(onp.where(km > 0, km, 1.0).astype(onp.float64)))).astype(onp.float32)
    del km
    wk = sf.rfftn(onp.random.default_rng(4242).standard_normal((N,) * 3, dtype=onp.float32), workers=W)
    wk *= onp.sqrt(pk / dxf ** 3).astype(onp.float32); del pk
    h = n // 2
    lo, hi = onp.r_[0:h], onp.r_[N - h:N]
    sel = onp.concatenate([lo, hi]); selt = onp.concatenate([onp.r_[0:h], onp.r_[n - h:n]])
    tr = dk[selt][:, selt][:, :, :h] * gfac * (N / n) ** 3                # the truth's modes (Nyquist planes dropped)
    wk = wk.astype(onp.complex128)
    wk[onp.ix_(sel, sel, onp.r_[0:h])] = tr
    wk[0, 0, 0] = 0.0
    del dk, tr; gc.collect()
    dL = sf.irfftn(wk, s=(N,) * 3, workers=W); del wk; gc.collect()
    log(f"[prep_fine] {N}^3 delta_L (truth to k = {onp.pi * n / L_FULL:.3f}, prior draw above), std {dL.std():.4f} "
        f"({time.time()-t0:.0f}s)")
    sup = cut(dL, tuple(o * FINE for o in SUP_O), RESM); del dL; gc.collect()
    # absolute check on the cut super-box (a non-periodic cut: an approximate, not a gate-level, sigma_8)
    kx = 2 * onp.pi * onp.fft.fftfreq(RESM, DXM); kz = 2 * onp.pi * onp.fft.rfftfreq(RESM, DXM)
    kk = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    pt = onp.where(kk > 0, onp.asarray(dj.evaluate_linear_ps(1.0, jax.numpy.asarray(onp.where(kk > 0, kk, 1.0)))), 0.0)
    s8 = float(calibration.sigma_R(sup, BOX, 8.0)); s8e = float(calibration.expected_sigma_R(pt, BOX, 8.0))
    log(f"[prep_fine] super-box sigma_8 {s8:.4f} vs band-limited expected {s8e:.4f} (ratio {s8/s8e:.4f})")
    assert 0.9 < s8 / s8e < 1.1, "IC amplitude miscalibrated"
    onp.save(RUN / "dL_super_true.npy", sup.astype(onp.float64))
    log(f"[prep_fine] wrote {RUN}/dL_super_true.npy ({time.time()-t0:.0f}s)")


# ============================================================================== the model (GPU)
N_S = int(os.environ.get("AL_NS", 8))
BUF = int(os.environ.get("AL_BUF", 13 * FINE))           # MODEL cells; > the LOS kernel's half-extent (sec 32)
GF = int(os.environ.get("AL_GF", 2))
EFOLDS = 5.0
OPS = ("O_1", "O_delta", "O_delta2", "O_s2", "O_lap")
DISP_SHAPE = dict(c1=0.6, c2=0.2, cs=0.15)               # the HEFT track's dispersion shape; sigma0 is fitted
SCHED = os.environ.get("AL_SCHED", "fixed")             # "fixed" (sec 32's resolve_fixed) | "validated" (chunk_cost_2gpc)
CORR = bool(int(os.environ.get("AL_CORR", "0")))
# the chunk dynamics' precision: 32 for the 512/Gpc model, whose float64 gradient wants a single 54 GiB buffer
# (chunk_cost_2gpc.py's production configuration is float32); deposits and the likelihood stay float64
CHUNK_DTYPE = int(os.environ.get("AL_CHUNK_DTYPE", 64))
# the LOS-kernel deposit's scan keeps every particle's 27-tap stencil per channel for the backward pass (~38 GB at
# 308^3): split the particles into DEP_SPLIT groups, each under jax.checkpoint (same mesh by linearity)
DEP_SPLIT = int(os.environ.get("AL_DEP_SPLIT", 1 if FINE == 1 else 8))
STAGED = bool(int(os.environ.get("AL_STAGED", 1 if FINE > 1 else 0)))
# with two visible GPUs the staged gradient is split across them: the super-box stage (operators, 2LPT, prior,
# optimiser state) on the second card, the chunk dynamics and deposit on the first (each stage needs ~22 GiB)         # run_chunk apply_correction (refit composite ratio)
SHIFT = 0.5 * DX                                         # DATA half-voxel: model samples onto the NGP voxel centres
assert BUF % FINE == 0


def gpu_setup():
    os.environ.update(CO_BOX=str(BOX), CO_RES=str(RESM), CO_NCHUNK=str(RESM // SIDEM), CO_BUF=str(BUF),
                      CO_GHOST_FACTOR=str(GF), CO_CORRECTION="0")
    import jax
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_compilation_cache_dir", "/pscratch/sd/c/cjacobus/jax_cache")
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 3)
    import jax.numpy as jnp
    import chunk_infer_openbc as CO
    from discodj import DiscoDJ
    from hyppm import bullfrog, chunked, hyperbolic
    from hyppm.inference import heft_common as hc
    from hyppm.inference import smooth_step_schedule as SS
    from hyppm.inference.heft_rsd_forward import LOS
    from hyppm.inference.heft_operators_jax import build_operators_jax
    from hyppm.ic.local_2lpt import fft_2lpt_psi1
    from hyppm.paint import build_los_svd_basis, deposit_plain
    from hyppm.paint_fused_scan import deposit_los_fused_scan
    from hyppm.dispersion import sigma_v_lagrangian
    assert CO.NC == SIDEM and CO.NL == SIDEM + 2 * BUF and abs(CO.DX - DXM) < 1e-12
    cosmo = DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=COSMO, precision="double").with_timetables().cosmo
    NL, BOX_L = CO.NL, CO.BOX_L
    k_min = onp.sqrt(3.0) * onp.pi / ((NL + 1) * DXM)                      # Option A (sec 26)
    tau = float(hyperbolic.critical_damping(1.0, k_min))
    deta = float(hyperbolic.max_stable_deta(DXM, 1.0, safety=0.9))
    m_fix = int(onp.ceil(2.0 * EFOLDS / (tau * deta)))
    sd = SS.bullfrog_schedule_smooth(cosmo, hc.A_INI, A_END, float(N_S), dtype_num=64, n_max=N_S)
    m_n, deta_n = [m_fix] * sd["n_steps"], [deta] * sd["n_steps"]
    if SCHED == "validated":
        # chunk_cost_2gpc.py's Option A (the 512/Gpc-validated recipe): per-step CFL deta from driver.subcycle_counts,
        # m = e-folds / (tau deta / 2), and NEVER more substeps than the step's own CFL count
        from hyppm import driver
        m_full, deta_v = driver.subcycle_counts(cosmo, sd["all_a"], DXM, 1.0)
        deta_n = [float(d) for d in deta_v]
        m_n = [min(max(4, int(onp.ceil(EFOLDS / (tau * d / 2.0)))), int(mf)) for d, mf in zip(deta_n, m_full)]
    sched = bullfrog.BullFrogSchedule(
        alpha=tuple(float(v) for v in sd["alpha"]), beta=tuple(float(v) for v in sd["beta"]),
        ddrift1=tuple(float(v) for v in sd["ddrift1"]), ddrift2=tuple(float(v) for v in sd["ddrift2"]),
        m_n=tuple(int(v) for v in m_n), deta_n=tuple(float(v) for v in deta_n),
        all_a=tuple(float(v) for v in sd["all_a"]), all_D=tuple(float(v) for v in sd["all_D"]))
    m_fix = list(sched.m_n)
    lo = ORIGINM - BUF
    gidx = chunked.build_ghost_idx(lo, lo + NL, lo, lo + NL, lo, lo + NL, CO.GF, CO.RES_GH)
    q_loc, q_gh = CO.q_local_flat(), CO.q_ghost_flat()
    growth = float(A_END * cosmo.Dplusda(A_END))                             # pi -> LOS shift [Mpc/h]
    aH = A_END * 100.0 * float(cosmo.E(A_END))
    LAM = onp.pi / (2.0 * DXM)
    n_cells = int(round(24 * 1.953125 / DXM))                                # 24 x 1.953 Mpc/h, the success's
    sl = (slice(BUF, BUF + SIDEM),) * 3                                      # the cube on the model mesh
    slc = (slice(BUF // FINE, BUF // FINE + SIDE),) * 3                      # ... and on the data lattice
    org = (ORIGINM,) * 3

    def to_data(mesh):
        """the local model mesh -> the data lattice by EXACT Fourier truncation (CLAUDE.md), then the cube"""
        if FINE == 1:
            return mesh[sl]
        return CO.fourier_truncate(mesh, NL // FINE)[slc]
    nloc = NL ** 3
    M = dict(jax=jax, jnp=jnp, CO=CO, cosmo=cosmo, NL=NL, BOX_L=BOX_L, tau=tau, m_fix=m_fix, n_steps=sd["n_steps"])

    def pieces(dL):
        psi1 = fft_2lpt_psi1(dL, BOX)
        ops = jax.checkpoint(lambda d: build_operators_jax(d, BOX, LAM))(dL)
        gp = psi1 if GF == 1 else fft_2lpt_psi1(CO.fourier_truncate(dL, CO.RES_GH), BOX)
        return psi1, ops, gp

    cdt = jnp.float32 if CHUNK_DTYPE == 32 else jnp.float64

    def evolve(psi1_patch, gp_gh):
        x, _n, _b, _r, pi = chunked.run_chunk(
            cosmo, q_loc.astype(cdt), psi1_patch.reshape(-1, 3).astype(cdt), jnp.zeros((nloc, 3), cdt),
            q_gh.astype(cdt), gp_gh.reshape(-1, 3).astype(cdt), jnp.zeros((CO.RES_GH ** 3, 3), cdt),
            NL, BOX_L, DXM, CO.RES_GH, BOX, CO.DX_GH, 0, NL, 0, NL, 0, NL,
            hc.A_INI, A_END, sched.n_steps, cs=1.0, shell_width=CO.SHELL,
            chunk_size_local=CO.CHUNK_LOCAL, chunk_size_ghost=None, n_chunks_ghost=1,
            apply_correction=CORR, correction_coeffs=None, warmstart_step0=CO.WS0, warmstart_per_step=0,
            use_checkpoint=True, schedule=sched, tau=tau, return_momentum=True, ghost_idx=gidx,
            dtype_num=CHUNK_DTYPE)
        return x.astype(jnp.float64), pi.astype(jnp.float64)

    def deposit_s(x, pi, w, sig, basis):
        v_par = jnp.sum(pi * LOS, axis=-1, keepdims=True) * growth
        pos = x + v_par * LOS - SHIFT
        if DEP_SPLIT == 1:
            return to_data(deposit_los_fused_scan(pos, w.reshape(-1, 1), sig.reshape(-1), NL, BOX_L, basis,
                                                  axis=2, chunk=CO.CHUNK_LOCAL))
        w_, sg_ = w.reshape(-1, 1), sig.reshape(-1)
        n_ = pos.shape[0]; step_ = -(-n_ // DEP_SPLIT)
        dep = jax.checkpoint(lambda p_, ww, ss: deposit_los_fused_scan(p_, ww, ss, NL, BOX_L, basis, axis=2,
                                                                         chunk=CO.CHUNK_LOCAL))
        mesh = sum(dep(pos[i:i + step_], w_[i:i + step_], sg_[i:i + step_]) for i in range(0, n_, step_))
        return to_data(mesh)

    def deposit_r(x, native=False):
        mesh = deposit_plain(x - SHIFT, jnp.ones((nloc, 1)), NL, BOX_L, worder=2)
        return mesh[sl] if native else to_data(mesh)

    def sig_of(ops, sigma0):
        return sigma_v_lagrangian(ops, sigma0, **DISP_SHAPE) / aH

    def basis_of(sig):
        sg = onp.asarray(jax.lax.stop_gradient(sig)).ravel()
        return build_los_svd_basis(sg, DXM, n_cells=n_cells, n_modes=5)

    M.update(pieces=pieces, evolve=evolve, deposit_s=deposit_s, deposit_r=deposit_r, sig_of=sig_of,
             basis_of=basis_of, ext=lambda F: CO.extract(F, org), sl=sl)
    log(f"[model] super-box {BOX:.0f} Mpc/h {RESM}^3 (model dx {DXM:.4f}; cube at {ORIGINM}..{ORIGINM+SIDEM}), "
        f"data lattice dx {DX:.4f}, chunk NL={NL} (+{BUF}), "
        f"ghost {CO.RES_GH}^3, N_s={N_S} steps x {m_fix} substeps (Option A, tau={tau:.5f}), a_end={A_END:.4f}; "
        f"devices {jax.devices()}")
    return M


def pk_shells(a, b, box, edges):
    """shell-aggregated cross power of two real cubes (aggregate first, then ratio)"""
    n = a.shape[0]
    A, B = onp.fft.rfftn(a), onp.fft.rfftn(b)
    kx = 2 * onp.pi * onp.fft.fftfreq(n, box / n); kz = 2 * onp.pi * onp.fft.rfftfreq(n, box / n)
    km = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    w = onp.full(km.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
    idx = onp.digitize(km, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    P = onp.bincount(idx[ok], weights=(w * (A * onp.conj(B)).real)[ok], minlength=len(edges) - 1)
    return P


EDGES = onp.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8])


def r_of(a, t1, t2, box=SIDE * DX):
    """r and amplitude ratio of a against the truth, the truth's shot noise removed by using two halves"""
    Paa = pk_shells(a, a, box, EDGES)
    Pat = 0.5 * (pk_shells(a, t1, box, EDGES) + pk_shells(a, t2, box, EDGES))
    Ptt = pk_shells(t1, t2, box, EDGES)
    return Pat / onp.sqrt(Paa * Ptt), onp.sqrt(Paa / Ptt)


# ============================================================================== calib (GPU)
K_FIT = float(os.environ.get("AL_KFIT", 0.4))


def calib():
    M = gpu_setup(); jnp = M["jnp"]
    P = json.load(open(RUN / "prep.json"))
    dL = jnp.asarray(onp.load(RUN / "dL_super_true.npy"))
    y = onp.load(RUN / "data_super.npy")[(slice(ORIGIN, ORIGIN + SIDE),) * 3].astype(onp.float64)
    T = onp.load(RUN / "truth_cube.npz"); t1, t2 = T["h1"], T["h2"]
    t0 = time.time()
    psi1, ops, gp = M["pieces"](dL)
    x, pi = M["evolve"](M["ext"](psi1), gp)
    x.block_until_ready()
    log(f"[calib] forward at the true ICs {time.time()-t0:.0f}s")
    dm = onp.asarray(M["deposit_r"](x)); dm = dm / dm.mean() - 1
    tm = 0.5 * (t1 + t2)
    sk = lambda f: float(((f - f.mean()) ** 3).mean() / f.std() ** 3)
    log(f"[calib] ABSOLUTE: evolved matter in the cube (ours, CIC 3.9 Mpc/h) sigma {dm.std():.3f} skew {sk(dm):+.2f} "
        f"max {dm.max():.0f} | Abacus truth (NGP) sigma {tm.std():.3f} skew {sk(tm):+.2f} max {tm.max():.0f}")
    r_m, A_m = r_of(dm, t1, t2)
    log("[calib] forward(true IC) matter vs Abacus matter: " + "  ".join(
        f"k{EDGES[i]:.2f}-{EDGES[i+1]:.2f} r {r_m[i]:.3f} A {A_m[i]:.2f}" for i in range(len(r_m))))

    # ---- LSQ for the bias at k <= K_FIT, for each dispersion amplitude
    n = SIDE
    kx = 2 * onp.pi * onp.fft.fftfreq(n, DX); kz = 2 * onp.pi * onp.fft.rfftfreq(n, DX)
    km = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    wH = onp.full(km.shape, 2.0); wH[..., 0] = 1; wH[..., -1] = 1
    band = (km > 0) & (km <= K_FIT)
    Y = onp.fft.rfftn(y)
    fits = {}
    for s0 in [float(v) for v in os.environ.get("AL_SIG0", "25,100,200,300,450").split(",")]:
        sig = M["sig_of"](ops, s0)
        basis = M["basis_of"](M["ext"](sig))
        D = [onp.asarray(M["deposit_s"](x, pi, M["ext"](ops[nm]), M["ext"](sig), basis)) for nm in OPS]
        Dk = [onp.fft.rfftn(d) for d in D]
        A = onp.array([[onp.sum((wH * (Dk[i] * onp.conj(Dk[j])).real)[band]) for j in range(5)] for i in range(5)])
        b = onp.array([onp.sum((wH * (Dk[i] * onp.conj(Y)).real)[band]) for i in range(5)])
        c = onp.linalg.solve(A, b)
        mdl = sum(ci * d for ci, d in zip(c, D))
        c0 = float(y.mean() - mdl.mean())
        mdl = mdl + c0
        R = onp.fft.rfftn(mdl - y)
        chi = float(onp.sum((wH * onp.abs(R) ** 2)[band]) / onp.sum((wH * onp.abs(Y) ** 2)[band]))
        # the expected residual at the truth is the shot noise: the band's share of 1/lam per voxel
        shot = float(onp.sum(wH[band]) / n ** 3 / P["lam"]) * n ** 3
        frac_shot = shot / float(onp.sum((wH * onp.abs(Y) ** 2)[band]) / n ** 3)
        rg, Ag = r_of(mdl, y, y)
        fits[s0] = dict(c=c.tolist(), c0=c0, resid_frac=chi, shot_frac=frac_shot)
        log(f"[calib] sigma0 {s0:4.0f} km/s: c = " + " ".join(f"{nm}={ci:+.3f}" for nm, ci in zip(OPS, c))
            + f" c0={c0:+.3f} | residual/data power at k<={K_FIT} {chi:.4f} (shot share {frac_shot:.4f})")
    best = min(fits, key=lambda s: fits[s]["resid_frac"])
    F = fits[best]
    sig = M["sig_of"](ops, best)
    basis = M["basis_of"](M["ext"](sig))
    W = sum(ci * ops[nm] for ci, nm in zip(F["c"], OPS))
    g_true = onp.asarray(M["deposit_s"](x, pi, M["ext"](W), M["ext"](sig), basis)) + F["c0"]
    onp.save(RUN / "ceiling_dm_cube.npy", dm.astype(onp.float32))
    dmf = onp.asarray(M["deposit_r"](x, native=True)); dmf = dmf / dmf.mean() - 1
    onp.save(RUN / "ceiling_dm_native_cube.npy", dmf.astype(onp.float32))
    log(f"[calib] native-resolution (dx {DXM:.3f}) matter: sigma {dmf.std():.3f} skew {sk(dmf):+.2f} max {dmf.max():.0f}")
    onp.save(RUN / "ceiling_dg_cube.npy", g_true.astype(onp.float32))
    onp.save(RUN / "sig_true_patch.npy", onp.asarray(M["ext"](sig)).astype(onp.float64))
    out = dict(best_sigma0=best, fits={str(k): v for k, v in fits.items()}, k_fit=K_FIT,
               r_matter_ceiling=r_m.tolist(), A_matter_ceiling=A_m.tolist(), edges=EDGES.tolist(),
               dm_sigma=float(dm.std()), dm_skew=sk(dm), truth_sigma=float(tm.std()), truth_skew=sk(tm))
    json.dump(out, open(RUN / "calib.json", "w"), indent=1)
    json.dump(out, open(RESDIR / f"abacus_lrg_cube_calib{os.environ.get('AL_CALIB_SUFFIX', '')}.json", "w"), indent=1)
    log(f"[calib] best sigma0 {best:g} km/s; wrote calib.json, ceiling fields ({time.time()-t0:.0f}s)")


# ============================================================================== map (GPU)
N_IT = int(os.environ.get("AL_ITERS", 150))
RAMP = float(os.environ.get("AL_RAMP", 0.6))             # RAMP_FRAC of the reference anneal
K_START = float(os.environ.get("AL_KSTART", onp.pi * RES / BOX / 4))   # k_Nyq/4, the T~0.99 cap
K_FINAL = float(os.environ.get("AL_KFINAL", onp.pi * RES / BOX))       # axis Nyquist (tslavedfull's end)
BAND_EVERY = int(os.environ.get("AL_BAND_EVERY", 5))     # iterations per band stop (the taper is data: no recompile)
M_HIST = int(os.environ.get("AL_MHIST", 10))
TAG = os.environ.get("AL_TAG", "map")
WALL = float(os.environ.get("AL_WALL", 1e9))
# HALO_SURROGATE_RESULTS.md secs 54-61: the SLIDING RESAMPLED FREEZE. A plain Gaussian-prior MAP drives every weakly
# constrained mode to zero, the evolved field of those smooth ICs is laminar blobs and void ripples, and freeing
# modes the data cannot constrain plants peaks. Modes above k_pin = min(band k_max, cap) are held at a prior draw,
# redrawn in full at every stop (sec 57), only k <= k_pin is fitted; at nbar = 3e-4 cap AND band stop at 0.4 (61.4).
FREEZE = bool(int(os.environ.get("AL_FREEZE", "0")))
KPIN_CAP = float(os.environ.get("AL_KPIN_CAP", 0.4))
FSEED = int(os.environ.get("AL_FSEED", 0))
N_RB = int(os.environ.get("AL_NRB", 8))
# the cube's mean galaxy count is a PROFILED nuisance (2026-10-04): through O_delta2 / O_s2 the model's mean depends on
# the small-scale variance, and with a fixed c0 the super-box's longest modes (near-constant over the cube) become a
# mean-density lever -- measured: plain MAP cube-mean delta_L +0.109, freeze -0.52 / -0.65, truth +0.011
PROFILE_MEAN = bool(int(os.environ.get("AL_PROFILE_MEAN", "1")))
RELEASE = os.environ.get("AL_RELEASE", "draw")         # newly fitted modes start at their held draw | at zero                  # held-mode draws averaged for the Rao-Blackwellised field            # seconds of iterations before a clean save-and-exit (resume)


def mapstage():
    M = gpu_setup(); jax, jnp = M["jax"], M["jnp"]
    devB = jax.devices()[0]
    devA = jax.devices()[1] if (STAGED and len(jax.devices()) > 1) else devB
    if devA is not devB:
        jax.config.update("jax_default_device", devA)
        log(f"[map] two-GPU staged gradient: super-box stage on {devA}, chunk stage on {devB}")
    toB = (lambda *a: jax.device_put(a, devB)) if devA is not devB else (lambda *a: a)
    toA = (lambda *a: jax.device_put(a, devA)) if devA is not devB else (lambda *a: a)
    from hyppm.inference.heft_prior import build_p_lin_grid
    from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper
    P = json.load(open(RUN / "prep.json")); C = json.load(open(RUN / "calib.json"))
    F = C["fits"][str(C["best_sigma0"])]
    cvec, c0, s0 = F["c"], F["c0"], float(C["best_sigma0"])
    lam = P["lam"]
    shape = (RESM,) * 3                                  # the whitened field: model lattice
    dshape = (RES,) * 3                                  # data, noise, taper: data lattice
    p_lin, _, kmagF = build_p_lin_grid(RESM, BOX, COSMO)
    kmagF = onp.asarray(kmagF); kpos = kmagF > 0
    p_np = onp.where(kpos, onp.asarray(p_lin), 0.0)
    sqrt_var = jnp.asarray(onp.sqrt(p_np / DXM ** 3))
    kx_ = 2 * onp.pi * onp.fft.fftfreq(RES, DX); kz_ = 2 * onp.pi * onp.fft.rfftfreq(RES, DX)
    kmag = onp.sqrt(kx_[:, None, None] ** 2 + kx_[None, :, None] ** 2 + kz_[None, None, :] ** 2)
    basis = M["basis_of"](jnp.asarray(onp.load(RUN / "sig_true_patch.npy")))
    y_full = jnp.asarray(onp.load(RUN / "data_super.npy").astype(onp.float64))
    mask = onp.zeros(dshape); mask[(slice(ORIGIN, ORIGIN + SIDE),) * 3] = 1.0
    Ninv = jnp.asarray(mask * lam)
    org = (ORIGIN,) * 3
    T = onp.load(RUN / "truth_cube.npz"); t1, t2 = T["h1"], T["h2"]
    ycube = onp.asarray(y_full)[(slice(ORIGIN, ORIGIN + SIDE),) * 3]

    def model(s):
        dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * sqrt_var, s=shape)
        psi1, ops, gp = M["pieces"](dL)
        W = sum(ci * ops[nm] for ci, nm in zip(cvec, OPS))
        x, pi = M["evolve"](M["ext"](psi1), gp)
        g = M["deposit_s"](x, pi, M["ext"](W), M["ext"](M["sig_of"](ops, s0)), basis) + c0
        return g, x

    def U(s, taper):
        g, _ = model(s)
        G = jax.lax.dynamic_update_slice(jnp.zeros(dshape), g, org)
        res = G - y_full
        if PROFILE_MEAN:
            res = res - Ninv / lam * (jnp.sum(Ninv * res) / jnp.sum(Ninv))
        r = jnp.fft.irfftn(jnp.fft.rfftn(res) * taper, s=dshape)
        nll = 0.5 * jnp.sum(Ninv * r * r)
        return nll + 0.5 * jnp.sum((s - jnp.mean(s)) ** 2), (nll, g)

    U_vg = jax.jit(jax.value_and_grad(U, has_aux=True))
    U_v = jax.jit(U)
    dm_of = jax.jit(lambda s: M["deposit_r"](model(s)[1]))
    dmn_of = jax.jit(lambda s: M["deposit_r"](model(s)[1], native=True))
    if STAGED:
        # 512/Gpc: one compiled gradient stacks three 12-23 GiB temporaries (measured, compile-only memory analysis:
        # operators+2LPT 22.1, run_chunk 22.9, deposit 12.5) past 40 GB. Three separately compiled VJPs, each
        # recomputing its own forward, so each stage's temporaries are freed before the next: same gradient.
        def stageA(s):
            dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * sqrt_var, s=shape)
            psi1, ops, gp = M["pieces"](dL)
            W = sum(ci * ops[nm] for ci, nm in zip(cvec, OPS))
            return M["ext"](psi1), gp, M["ext"](W), M["ext"](M["sig_of"](ops, s0))

        def stageC(x, pi, Wp, sigp, taper):
            g = M["deposit_s"](x, pi, Wp, sigp, basis) + c0
            G = jax.lax.dynamic_update_slice(jnp.zeros(dshape), g, org)
            res = G - y_full
            if PROFILE_MEAN:
                res = res - Ninv / lam * (jnp.sum(Ninv * res) / jnp.sum(Ninv))
            r = jnp.fft.irfftn(jnp.fft.rfftn(res) * taper, s=dshape)
            return 0.5 * jnp.sum(Ninv * r * r), g

        A_f = jax.jit(stageA)
        B_f = jax.jit(M["evolve"])
        C_v = jax.jit(stageC)
        C_vg = jax.jit(jax.value_and_grad(stageC, argnums=(0, 1, 2, 3), has_aux=True))
        B_vjp = jax.jit(lambda pp, gg, cx, cpi: jax.vjp(M["evolve"], pp, gg)[1]((cx, cpi)))
        A_vjp = jax.jit(lambda s, c1, c2, c3, c4: jax.vjp(stageA, s)[1]((c1, c2, c3, c4))[0])
        prior_of = jax.jit(lambda s: 0.5 * jnp.sum((s - jnp.mean(s)) ** 2))
        dr = jax.jit(lambda x: M["deposit_r"](x)); drn = jax.jit(lambda x: M["deposit_r"](x, native=True))

        def U_vg(s, taper):
            pp, gg, Wp, sp = toB(*A_f(s))
            x, pi = B_f(pp, gg)
            (nll, g), (cx, cpi, cW, cs_) = C_vg(x, pi, Wp, sp, toB(taper)[0])
            del x, pi
            if os.environ.get("AL_MEMDBG"):
                la = jax.live_arrays(); tot = sum(a.nbytes for a in la)
                big = sorted(((a.nbytes, a.shape, str(a.dtype)) for a in la), reverse=True)[:12]
                log(f"[memdbg] live before B_vjp: {tot / 2**30:.2f} GiB in {len(la)} arrays; largest: "
                    + "; ".join(f"{b / 2**30:.2f}G {sh} {dt}" for b, sh, dt in big))
            cpp, cgg = B_vjp(pp, gg, cx, cpi)
            del cx, cpi, pp, gg, Wp, sp
            grad = A_vjp(s, *toA(cpp, cgg, cW, cs_)) + (s - jnp.mean(s))
            nll, g = toA(nll, g)
            return (nll + prior_of(s), (nll, g)), grad

        def U_v(s, taper):
            pp, gg, Wp, sp = toB(*A_f(s))
            x, pi = B_f(pp, gg)
            nll, g = toA(*C_v(x, pi, Wp, sp, toB(taper)[0]))
            return nll + prior_of(s), (nll, g)

        def dm_of(s):
            pp, gg, _, _ = A_f(s); return dr(B_f(*toB(pp, gg))[0])

        def dmn_of(s):
            pp, gg, _, _ = A_f(s); return drn(B_f(*toB(pp, gg))[0])

    # preconditioner: the linear-theory likelihood Fisher of a mode LOCALISED in the cube (whitened units),
    # lam (b D)^2 P / dx^3 -- not diluted by the cube volume fraction: the modes the data constrain live inside it
    D_ratio = float(M["cosmo"].Dplus(A_END) / M["cosmo"].Dplus(1.0))
    b_eff = cvec[0] + cvec[1]
    f_obs = float(os.environ.get("AL_FOBS", 1.0))     # 1: cube-localised modes (a whole-box mode would be (SIDE/RES)^3)

    def precond(taper_np):
        tF = onp.interp(kmagF, *_taper_curve(taper_np)) * (kmagF <= onp.pi / DX)
        Fk = f_obs * lam * (b_eff * D_ratio) ** 2 * p_np / DX ** 3 * tF ** 2
        return jnp.asarray(1.0 / (1.0 + Fk))

    def _taper_curve(taper_np):                         # the taper as a function of |k| (it is radial)
        kk = kmag.ravel(); o = onp.argsort(kk)
        return kk[o], taper_np.ravel()[o]

    Pk = lambda v, Minv: jnp.fft.irfftn(jnp.fft.rfftn(v) * Minv, s=shape)
    dot = lambda a, b: float(jnp.vdot(a, b))
    log(f"[map] bias c={['%.3f' % c for c in cvec]} c0={c0:+.3f} sigma0={s0:g} km/s held (calib.json); b_eff D = "
        f"{b_eff*D_ratio:.3f}; band k {K_START:.3f} -> {K_FINAL:.3f} over {int(RAMP*N_IT)} its, {N_IT} its, "
        f"L-BFGS m={M_HIST}, start s = 0")

    def kmax_at(it):
        q = min(1.0, (BAND_EVERY * (it // BAND_EVERY)) / max(1.0, RAMP * N_IT))
        return K_START * (K_FINAL / K_START) ** q

    # gradient check (directional derivative) at a small random field
    rng = onp.random.default_rng(3)
    s_t = jnp.asarray(0.3 * rng.standard_normal(shape)); v = jnp.asarray(rng.standard_normal(shape))
    tap0 = jnp.asarray(smoothstep_taper(kmag, K_START, 6.0))   # data lattice
    t0 = time.time()
    (u0, _), g0 = U_vg(s_t, tap0); u0.block_until_ready()
    log(f"[map] first value+grad {time.time()-t0:.0f}s (compile)")
    t0 = time.time(); (u0, _), g0 = U_vg(s_t, tap0); u0.block_until_ready(); t_vg = time.time() - t0
    eps = 1e-3
    fd = (float(U_v(s_t + eps * v, tap0)[0]) - float(U_v(s_t - eps * v, tap0)[0])) / (2 * eps)
    log(f"[map] value+grad {t_vg:.1f}s; gradient check: FD {fd:.6e} vs AD {dot(g0, v):.6e} "
        f"(rel {abs(fd - dot(g0, v)) / abs(fd):.2e})")
    del s_t, v, g0, u0

    frng = onp.random.default_rng(1000 + FSEED)

    def kpin_at(it):
        return min(kmax_at(it), KPIN_CAP) if FREEZE else onp.inf

    _fm = {}

    def fitmask(kp):                                     # cached: one device array per k_pin, not one per call
        if kp not in _fm:
            _fm.clear(); _fm[kp] = jnp.asarray((kmagF <= kp).astype(onp.float64))
        return _fm[kp]

    def held_draw(kp):                                   # a fresh prior draw, modes above k_pin only
        w = jnp.asarray(frng.standard_normal(shape))
        return jnp.fft.irfftn(jnp.fft.rfftn(w) * (1.0 - fitmask(kp)), s=shape)

    def refreeze(s_, kp, kp_old=None):                   # keep the fitted modes, redraw everything above k_pin
        keep = fitmask(kp) if (RELEASE == "draw" or kp_old is None) else fitmask(kp_old)
        return jnp.fft.irfftn(jnp.fft.rfftn(s_) * keep, s=shape) + held_draw(kp)

    out = RUN / TAG; out.mkdir(exist_ok=True)
    it0, hist = 0, []
    if (out / "state.json").exists():                    # resume (debug-queue chain): the field, the band position
        st = json.load(open(out / "state.json"))
        it0 = st["it_next"]; hist = json.load(open(out / "history.json"))
        s = jnp.asarray(onp.load(out / "s_map.npy"))
        log(f"[map] resuming at iteration {it0} (L-BFGS history restarts)")
    else:
        s = jnp.zeros(shape)
    if it0 >= N_IT:
        log("[map] already complete")
    kmax = kmax_at(it0); taper_np = smoothstep_taper(kmag, kmax, 6.0); taper = jnp.asarray(taper_np)
    kpin = kpin_at(it0)
    if FREEZE:
        s = refreeze(s, kpin)
        log(f"[map] FREEZE: k_pin = min(k_max, {KPIN_CAP}), held modes redrawn every stop (seed {FSEED}), "
            f"released modes start at {'their held draw' if RELEASE == 'draw' else 'zero'}, "
            f"cube mean {'PROFILED' if PROFILE_MEAN else 'fixed by c0'}, "
            f"band k {K_START:.3f} -> {K_FINAL:.3f}")
    Minv = precond(taper_np) * (fitmask(kpin) if FREEZE else 1.0)
    (u, (nll, g)), grad = U_vg(s, taper)
    if FREEZE:
        grad = Pk(grad, fitmask(kpin))
    Sh, Yh = [], []
    t_start = time.time()
    for it in range(it0, N_IT):
        if time.time() - t_start > WALL:
            onp.save(out / "s_map.npy", onp.asarray(s)); json.dump(hist, open(out / "history.json", "w"))
            json.dump(dict(it_next=it), open(out / "state.json", "w"))
            log(f"[map] wall budget reached at iteration {it}: saved state, exiting for resubmission")
            sys.exit(3)
        km_new = kmax_at(it)
        if km_new != kmax:                               # band stop: re-anchor the objective, keep the history
            kmax = km_new; taper_np = smoothstep_taper(kmag, kmax, 6.0); taper = jnp.asarray(taper_np)
            if FREEZE:                                   # slide k_pin, redraw the held modes, restart the history
                kp_old = kpin; kpin = kpin_at(it); s = refreeze(s, kpin, kp_old); Sh, Yh = [], []
            Minv = precond(taper_np) * (fitmask(kpin) if FREEZE else 1.0)
            (u, (nll, g)), grad = U_vg(s, taper)
            if FREEZE:
                grad = Pk(grad, fitmask(kpin))
        if STAGED:                                       # two-loop on the HOST (the history lives there)
            q = onp.asarray(grad); al = []
            for sk_, yk in zip(reversed(Sh), reversed(Yh)):
                rho = 1.0 / float(onp.vdot(yk, sk_)); a_ = rho * float(onp.vdot(sk_, q)); al.append((rho, a_))
                q = q - a_ * yk
            z = onp.asarray(Pk(jnp.asarray(q), Minv)); del q
            for (sk_, yk), (rho, a_) in zip(zip(Sh, Yh), reversed(al)):
                b_ = rho * float(onp.vdot(yk, z)); z = z + (a_ - b_) * sk_
            d = jnp.asarray(-z); del z
        else:
            q = grad; al = []
            for sk_, yk in zip(reversed(Sh), reversed(Yh)):
                rho = 1.0 / dot(yk, sk_); a_ = rho * dot(sk_, q); al.append((rho, a_)); q = q - a_ * yk
            z = Pk(q, Minv)
            for (sk_, yk), (rho, a_) in zip(zip(Sh, Yh), reversed(al)):
                b_ = rho * dot(yk, z); z = z + (a_ - b_) * sk_
            d = -z
        gd = dot(grad, d)
        if gd >= 0:                                      # not a descent direction: drop the history
            Sh, Yh = [], []; d = -Pk(grad, Minv); gd = dot(grad, d)
        step, ok = 1.0, False
        for _ in range(10):
            if STAGED and step < 1.0:
                del s_new, u_new, nll_new, g_new, grad_new
            s_new = s + step * d
            (u_new, (nll_new, g_new)), grad_new = U_vg(s_new, taper)
            if FREEZE:
                grad_new = Pk(grad_new, fitmask(kpin))
            if float(u_new) <= float(u) + 1e-4 * step * gd and onp.isfinite(float(u_new)):
                ok = True; break
            step *= 0.5
        if not ok:
            log(f"[map] it {it}: line search failed; resetting history"); Sh, Yh = [], []; continue
        sv, yv = s_new - s, grad_new - grad
        if dot(sv, yv) > 1e-12:
            if STAGED:
                sv, yv = onp.asarray(sv, dtype=onp.float32), onp.asarray(yv, dtype=onp.float32)
            Sh.append(sv); Yh.append(yv)
            if len(Sh) > M_HIST: Sh.pop(0); Yh.pop(0)
        s, u, nll, g, grad = s_new, u_new, nll_new, g_new, grad_new
        rec = dict(it=it, kmax=kmax, kpin=float(kpin), U=float(u), nll=float(nll), prior=float(u) - float(nll), step=step,
                   t=time.time() - t_start)
        if it % 5 == 4 or it == N_IT - 1:
            dm = onp.asarray(dm_of(s)); dm = dm / dm.mean() - 1
            rm, Am = r_of(dm, t1, t2)
            gc_ = onp.asarray(g)
            rg = pk_shells(gc_, ycube, SIDE * DX, EDGES) / onp.sqrt(pk_shells(gc_, gc_, SIDE * DX, EDGES)
                                                                   * pk_shells(ycube, ycube, SIDE * DX, EDGES))
            sh = onp.fft.rfftn(onp.asarray(s)) / onp.sqrt(RESM ** 3)
            Aprior = [float(onp.sqrt(onp.mean(onp.abs(sh[(kmagF >= lo) & (kmagF < hi)]) ** 2)))
                      for lo, hi in ((0.006, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2))]
            rec.update(r_m=rm.tolist(), A_m=Am.tolist(), r_g_data=rg.tolist(), A_prior_whole=Aprior)
            log(f"[map] it {it:3d} kmax {kmax:.3f} U {float(u):.5e} nll {float(nll):.5e} step {step:g} "
                f"({rec['t']:.0f}s) | matter vs truth r: " + " ".join(f"{v:.2f}" for v in rm)
                + " | A: " + " ".join(f"{v:.2f}" for v in Am) + " | s amp/prior by shell: "
                + " ".join(f"{v:.2f}" for v in Aprior)
                + f" | cube mean g {gc_.mean():+.3f} (data {ycube.mean():+.3f}), dL "
                + f"{float(onp.asarray(jnp.fft.irfftn(jnp.fft.rfftn(s) * sqrt_var, s=shape))[(slice(ORIGINM, ORIGINM + SIDEM),) * 3].mean()):+.3f}")
        hist.append(rec)
        if it % 10 == 9 or it == N_IT - 1:
            onp.save(out / "s_map.npy", onp.asarray(s))
            json.dump(hist, open(out / "history.json", "w"))
            json.dump(dict(it_next=it + 1), open(out / "state.json", "w"))
    dm = onp.asarray(dm_of(s))
    onp.save(out / "map_dm_cube.npy", (dm / dm.mean() - 1).astype(onp.float32))
    dmn = onp.asarray(dmn_of(s))
    onp.save(out / "map_dm_native_cube.npy", (dmn / dmn.mean() - 1).astype(onp.float32))
    if FREEZE:                                           # Rao-Blackwellised: average the forward over held draws
        acc = 0.0
        for _ in range(N_RB):
            d_ = onp.asarray(dm_of(refreeze(s, kpin))); acc = acc + (d_ / d_.mean() - 1)
        rb = acc / N_RB
        onp.save(out / "map_dm_rb_cube.npy", rb.astype(onp.float32))
        rr, Ar = r_of(rb, t1, t2); r1, A1 = r_of(dm / dm.mean() - 1, t1, t2)
        log("[map] one realisation r: " + " ".join(f"{v:.3f}" for v in r1) + " | A: " + " ".join(f"{v:.2f}" for v in A1))
        log(f"[map] RB mean of {N_RB} held draws r: " + " ".join(f"{v:.3f}" for v in rr) + " | A: "
            + " ".join(f"{v:.2f}" for v in Ar))
    onp.save(out / "map_dg_cube.npy", onp.asarray(g).astype(onp.float32))
    onp.save(out / "map_dL_super.npy", onp.asarray(jnp.fft.irfftn(jnp.fft.rfftn(s) * sqrt_var, s=shape)).astype(onp.float32))
    json.dump(dict(history=hist, edges=EDGES.tolist(), k_start=K_START, k_final=K_FINAL, n_it=N_IT,
                   bias=cvec, c0=c0, sigma0=s0), open(RESDIR / f"abacus_lrg_cube_{TAG}.json", "w"))
    log(f"[map] done, {time.time()-t_start:.0f}s; wrote {out}/map_*.npy and results/abacus_lrg_cube_{TAG}.json")


# ============================================================================== calib_sat: a SATURATING link + gate
# 2026-10-05: at the true ICs the HEFT galaxy field over-predicts the LRG counts in the densest regions (model/data
# 1.45 at true delta_m 3-6, 39 vs 27 galaxies around the cluster): LRG = centrals only, one count per halo however
# massive, while HEFT's delta^2 term grows without bound. The MAP repaired it by LOWERING the cluster's matter (delta
# 1.2 / 2.4 vs 5.3). Link: 1 + g_sat = S tanh(alpha (1 + g) / S), (S, alpha) fitted at the true ICs on the k <= 0.4
# residual, then GATED: <1 + delta_g> model / data within 10% in every true-density bin with >= 100 voxels.
SAT_BINS = [-1, 0, 1, 3, 6, 1e9]


def sat_link(g, S, alpha, m, xp=onp):
    return S * xp.tanh(alpha * (1.0 + g) / S) - 1.0 - m


def density_table(gm, y, t, R=2.0):
    from scipy.ndimage import gaussian_filter
    tm = gaussian_filter(t, R, mode="wrap"); ys = gaussian_filter(y, R, mode="wrap"); gs = gaussian_filter(gm, R, mode="wrap")
    rows = []
    for lo, hi in zip(SAT_BINS[:-1], SAT_BINS[1:]):
        mk = (tm >= lo) & (tm < hi)
        if mk.sum() >= 100:
            rows.append(dict(lo=lo, hi=hi, n=int(mk.sum()), data=float(1 + ys[mk].mean()), model=float(1 + gs[mk].mean()),
                             ratio=float((1 + gs[mk].mean()) / (1 + ys[mk].mean()))))
    return rows


def calib_sat():
    M = gpu_setup(); jnp = M["jnp"]
    C = json.load(open(RUN / "calib.json")); F_ = C["fits"][str(C["best_sigma0"])]
    cvec, c0, s0 = F_["c"], F_["c0"], float(C["best_sigma0"])
    y = onp.load(RUN / "data_super.npy")[(slice(ORIGIN, ORIGIN + SIDE),) * 3].astype(onp.float64)
    T = onp.load(RUN / "truth_cube.npz"); tr = 0.5 * (T["h1"] + T["h2"])
    dL = jnp.asarray(onp.load(RUN / "dL_super_true.npy"))
    psi1, ops, gp = M["pieces"](dL)
    x, pi = M["evolve"](M["ext"](psi1), gp)
    sig = M["sig_of"](ops, s0); basis = M["basis_of"](M["ext"](sig))
    Wt = sum(ci * ops[nm] for ci, nm in zip(cvec, OPS))
    g = onp.asarray(M["deposit_s"](x, pi, M["ext"](Wt), M["ext"](sig), basis)) + c0
    kx = 2 * onp.pi * onp.fft.fftfreq(SIDE, DX); kz = 2 * onp.pi * onp.fft.rfftfreq(SIDE, DX)
    km = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    wH = onp.full(km.shape, 2.0); wH[..., 0] = 1; wH[..., -1] = 1
    band = (km > 0) & (km <= 0.4)
    Y = onp.fft.rfftn(y)
    resid = lambda gm: float(onp.sum((wH * onp.abs(onp.fft.rfftn(gm) - Y) ** 2)[band]) / onp.sum((wH * onp.abs(Y) ** 2)[band]))
    base = density_table(g, y, tr)
    log(f"[sat] linear HEFT link: residual {resid(g):.4f}; table " + "  ".join(f"[{r_['lo']},{r_['hi']}) {r_['ratio']:.2f}" for r_ in base))
    best = None
    for S in (8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 1e6):
        for alpha in onp.linspace(0.7, 1.5, 17):
            gs = sat_link(g, S, alpha, 0.0); m = float(gs.mean() - y.mean()); gs = gs - m
            rr = resid(gs)
            if best is None or rr < best[0]:
                best = (rr, S, float(alpha), m)
    rr, S, alpha, m = best
    gs = sat_link(g, S, alpha, m)
    tab = density_table(gs, y, tr)
    gate = all(abs(r_["ratio"] - 1.0) <= 0.10 for r_ in tab)
    log(f"[sat] fitted S {S:g}, alpha {alpha:.3f}, mean shift {m:+.4f}: residual {rr:.4f} (linear {resid(g):.4f}); table "
        + "  ".join(f"[{r_['lo']},{r_['hi']}) data {r_['data']:.2f} model {r_['model']:.2f} ratio {r_['ratio']:.2f} (n {r_['n']})" for r_ in tab)
        + f"  -> DENSITY GATE {'PASS' if gate else 'FAIL'}")
    out = dict(S=S, alpha=alpha, m=m, resid=rr, resid_linear=resid(g), table=tab, table_linear=base, gate=bool(gate))
    json.dump(out, open(RUN / "sat.json", "w"), indent=1)
    json.dump(out, open(RESDIR / "abacus_lrg_cube_sat_gate.json", "w"), indent=1)


# ============================================================================== map_rb (GPU): the RUNBOOK's MAP
# LIGHTCONE_MAP_RUNBOOK.md section 1, ported one-for-one from investigations/lightcone_map_sharded.py's defaults
# (user, 2026-10-05, after the freeze-based `map` stage produced unphysical small scales -- see CLAUDE.md "A THIRD
# time"). Every piece below names the runbook section it reproduces; nothing here is a new method.
#   * sec 1.5  prior 0.5 |x - xi|^2 centred on a DRAW (LA_PRIOR=cr); freeze OFF
#   * sec 1.6  at every schedule stop the centre takes a pCN step xi <- rho xi + sqrt(1 - rho^2) xi' (rho = 0.9) and
#              the iterate is kicked by g_k (xi_new - xi_old), g_k = 1/(1 + F_k) from the MEASURED Fisher, inside the
#              footprint, by the full offset outside it, blended by W_FP (the mask smoothed over 25 Mpc/h)
#   * sec 1.1  Wiener constrained-realisation start, window-aware (x_WF + g^1/2 xi inside, the draw outside);
#              mass 1 + F_start(k) from one-sided finite-difference shell probes of the final objective;
#              tblur band: smoothstep(k_max, width 6), k_cap/8 -> k_cap in 25 stops over 60%, then 24 toward 0.4;
#              L-BFGS two-loop, Armijo from lr0 = 1, history carried across stops (reset only at a mass refresh)
#   * sec 1.2  cap = band = 0.4 (n_bar = 3e-4)
#   * sec 1.3  mass refresh at 30% / 60% (13 probes to the cap; non-positive shells keep the previous value; above
#              the refreshed range the start shells; below-last-positive non-positive start shells interpolated)
#   * sec 2    forward-only Armijo trials, one adjoint on the accepted step
#   * sec 6    health checks every diagnostic iteration (realisation IC kurtosis inside, A outside, r / A inside),
#              written to health.json and gated by the figure stage
# The posterior-mean estimate under the draw-centred prior is x - g xi (runbook sec 1.5 / open item 8).
RB_ITERS = int(os.environ.get("AL_ITERS", 100))
RB_TAG = os.environ.get("AL_TAG", "rb_s0")
RB_SEED = int(os.environ.get("AL_FSEED", 0))
PCN_RHO = float(os.environ.get("AL_PCN_RHO", 0.9))
RB_RAMP = float(os.environ.get("AL_RAMP", 0.6))
RB_KFINAL = float(os.environ.get("AL_KFINAL", 0.4))
RB_KCAPPIN = float(os.environ.get("AL_KPIN_CAP", 0.4))
RB_MHIST = int(os.environ.get("AL_MHIST", 6))
RB_REFRESH = sorted(float(v) for v in os.environ.get("AL_MASS_REFRESH", "0.3,0.6").split(",") if v)


def map_rb():
    import scipy.fft as sf
    from scipy.ndimage import gaussian_filter
    M = gpu_setup(); jax, jnp = M["jax"], M["jnp"]
    devB = jax.devices()[0]
    devA = jax.devices()[1] if (STAGED and len(jax.devices()) > 1) else devB
    two = devA is not devB
    if two:
        jax.config.update("jax_default_device", devA)
    toB = (lambda *a: jax.device_put(a, devB)) if two else (lambda *a: a)
    toA = (lambda *a: jax.device_put(a, devA)) if two else (lambda *a: a)
    from hyppm.inference.heft_prior import build_p_lin_grid
    from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper
    from hyppm.inference.ladder_schedule import kmax_for_ngrid
    W_ = 32
    P = json.load(open(RUN / "prep.json")); C = json.load(open(RUN / "calib.json"))
    F_ = C["fits"][str(C["best_sigma0"])]
    cvec, c0, s0 = F_["c"], F_["c0"], float(C["best_sigma0"])
    lam = P["lam"]
    shape, dshape = (RESM,) * 3, (RES,) * 3
    p_lin, _, kmagF = build_p_lin_grid(RESM, BOX, COSMO)
    kmagF = onp.asarray(kmagF)
    p_np = onp.where(kmagF > 0, onp.asarray(p_lin), 0.0)
    sqv_np = onp.sqrt(p_np / DXM ** 3)
    sqrt_var = jnp.asarray(sqv_np)
    kx_ = 2 * onp.pi * onp.fft.fftfreq(RES, DX); kz_ = 2 * onp.pi * onp.fft.rfftfreq(RES, DX)
    kmag = onp.sqrt(kx_[:, None, None] ** 2 + kx_[None, :, None] ** 2 + kz_[None, None, :] ** 2)
    basis = M["basis_of"](jnp.asarray(onp.load(RUN / "sig_true_patch.npy")))
    y_np = onp.load(RUN / "data_super.npy").astype(onp.float64)
    y_full = jnp.asarray(y_np)
    dmask = onp.zeros(dshape); dmask[(slice(ORIGIN, ORIGIN + SIDE),) * 3] = 1.0
    Ninv = jnp.asarray(dmask * lam)
    org = (ORIGIN,) * 3
    T = onp.load(RUN / "truth_cube.npz"); t1, t2 = T["h1"], T["h2"]
    dLt = onp.load(RUN / "dL_super_true.npy")
    cubeM = (slice(ORIGINM, ORIGINM + SIDEM),) * 3
    # the footprint on the model lattice and its 25 Mpc/h-smoothed weight (runbook 1.6: smooth_mask(mask, 25))
    mM = onp.zeros(shape, onp.float32); mM[cubeM] = 1.0
    W_FP = onp.clip(gaussian_filter(mM, 25.0 / DXM, mode="wrap"), 0.0, 1.0).astype(onp.float32)
    del mM
    rf = lambda a: sf.rfftn(a, workers=W_)
    irf = lambda a: sf.irfftn(a, s=shape, workers=W_)
    D_ratio = float(M["cosmo"].Dplus(A_END) / M["cosmo"].Dplus(1.0))
    b_eff = cvec[0] + cvec[1]
    out = RUN / RB_TAG; out.mkdir(exist_ok=True)

    # ---- the staged forward / gradient (the measured memory layout of the `map` stage; unchanged)
    def stageA(s):
        dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * sqrt_var, s=shape)
        psi1, ops, gp = M["pieces"](dL)
        Wt = sum(ci * ops[nm] for ci, nm in zip(cvec, OPS))
        return M["ext"](psi1), gp, M["ext"](Wt), M["ext"](M["sig_of"](ops, s0))

    def stageC(x, pi, Wp, sigp, taper):
        g = M["deposit_s"](x, pi, Wp, sigp, basis) + c0
        G = jax.lax.dynamic_update_slice(jnp.zeros(dshape), g, org)
        res = G - y_full
        if PROFILE_MEAN:
            res = res - Ninv / lam * (jnp.sum(Ninv * res) / jnp.sum(Ninv))
        r = jnp.fft.irfftn(jnp.fft.rfftn(res) * taper, s=dshape)
        return 0.5 * jnp.sum(Ninv * r * r), g

    A_f = jax.jit(stageA); B_f = jax.jit(M["evolve"]); C_v = jax.jit(stageC)
    C_vg = jax.jit(jax.value_and_grad(stageC, argnums=(0, 1, 2, 3), has_aux=True))
    B_vjp = jax.jit(lambda pp, gg, cx, cpi: jax.vjp(M["evolve"], pp, gg)[1]((cx, cpi)))
    A_vjp = jax.jit(lambda s, c1, c2, c3, c4: jax.vjp(stageA, s)[1]((c1, c2, c3, c4))[0])
    dr = jax.jit(lambda x: M["deposit_r"](x)); drn = jax.jit(lambda x: M["deposit_r"](x, native=True))
    PR = {}

    def nll_and_glik(s, taper):
        pp, gg, Wp, sp = toB(*A_f(s))
        x, pi = B_f(pp, gg)
        (nll, g), (cx, cpi, cW, cs_) = C_vg(x, pi, Wp, sp, toB(taper)[0])
        del x, pi
        cpp, cgg = B_vjp(pp, gg, cx, cpi)
        del cx, cpi, pp, gg, Wp, sp
        gl = A_vjp(s, *toA(cpp, cgg, cW, cs_))
        return float(nll), gl, onp.asarray(g)

    def nll_only(s, taper):
        pp, gg, Wp, sp = toB(*A_f(s))
        x, pi = B_f(pp, gg)
        return float(C_v(x, pi, Wp, sp, toB(taper)[0])[0])

    prior = lambda s: 0.5 * float(jnp.sum((s - PR["xi"]) ** 2))

    def U_vg(s, taper):                                    # sec 1.5: the draw-centred prior
        nll, gl, g = nll_and_glik(s, taper)
        return nll + prior(s), gl + (s - PR["xi"]), nll, g

    def dm_of(s, native=False):
        pp, gg, _, _ = A_f(s); xx = B_f(*toB(pp, gg))[0]
        return onp.asarray(drn(xx) if native else dr(xx))

    # ---- block-keyed noise (here: seeded); the run's one draw xi0 and the pCN stream
    noise = lambda key: onp.random.default_rng(10_000 * RB_SEED + key).standard_normal(shape)
    xi0 = noise(4242 + 99)
    PR["xin"] = xi0; PR["xi"] = jnp.asarray(xi0); PR["n"] = 0

    # ---- sec 1.1: the Wiener constrained-realisation start (window-aware, sec 1.6). Linear response of the data
    # lattice's galaxy field to a whitened model mode, R = b D sqrt(P / dx_m^3); the local (unwindowed) Wiener filter
    # applied to the cube-embedded data is the WF inside the cube, and outside the start is the draw itself.
    Nm, Nc = RESM ** 3, RES ** 3
    kxm = 2 * onp.pi * onp.fft.fftfreq(RESM, DXM); kzm = 2 * onp.pi * onp.fft.rfftfreq(RESM, DXM)
    knyq_c = onp.pi / DX
    inband = (onp.abs(kxm)[:, None, None] < knyq_c) & (onp.abs(kxm)[None, :, None] < knyq_c) & (kzm[None, None, :] < knyq_c)
    h = RES // 2

    def to_fine(coarse_super):
        """a data-lattice super-box field -> its spectrum in the model lattice's rfft units (exact band embedding)"""
        Dc_ = sf.rfftn(coarse_super, workers=W_)
        out_ = onp.zeros((RESM, RESM, RESM // 2 + 1), onp.complex128)
        for a0 in (0, RESM - h):
            for b0 in (0, RESM - h):
                ca = slice(0, h) if a0 == 0 else slice(RES - h, RES)
                cb = slice(0, h) if b0 == 0 else slice(RES - h, RES)
                out_[a0:a0 + h, b0:b0 + h, :h] = Dc_[ca, cb, :h]
        return out_ * (RESM / RES) ** 3
    Dm = to_fine(y_np)
    Nn = Nc / lam * (RESM / RES) ** 6                      # shot noise per mode, model-lattice units
    # the runbook's response calibration (lightcone_map_sharded.py, LH_NCAL = 3): the forward model on prior draws
    # e_i, regressed per |k| shell -> R(k) and the model's own residual noise Nres(k); the Wiener noise is Nres + shot.
    # A shot-noise-only Wiener filter passes the sparse galaxy points at k = 0.2-0.8 straight into the start (measured:
    # start IC kurtosis +0.50 inside the cube). Windowed regressor: R and Nres are the LOCAL per-mode values.
    n_bins = 30
    kb0 = float(kmagF[kmagF > 0].min())
    kbins = onp.geomspace(kb0, onp.sqrt(3) * knyq_c, n_bins + 1)
    ki = onp.clip(onp.digitize(kmagF, kbins) - 1, 0, n_bins - 1)
    wHf = onp.full(kmagF.shape, 2.0); wHf[..., 0] = 1; wHf[..., -1] = 1
    wHf = onp.where(inband & (kmagF > 0), wHf, 0.0)
    f_obs = (SIDE / RES) ** 3
    mF = onp.zeros(shape); mF[cubeM] = 1.0
    num, den_, cal = onp.zeros(n_bins), onp.zeros(n_bins), []
    tcal = time.time()
    for i in range(int(os.environ.get("AL_NCAL", 3))):
        e_i = noise(4242 + i)
        pp, gg, Wp, sp = toB(*A_f(jnp.asarray(e_i)))
        x_, pi_ = B_f(pp, gg)
        g_i = onp.asarray(C_v(x_, pi_, Wp, sp, toB(jnp.asarray(onp.ones_like(kmag)))[0])[1])
        del pp, gg, Wp, sp, x_, pi_
        G = onp.zeros(dshape); G[(slice(ORIGIN, ORIGIN + SIDE),) * 3] = g_i - g_i.mean()
        Gh, Eh = to_fine(G), rf(mF * e_i)
        num += onp.bincount(ki.ravel(), (wHf * (Gh * Eh.conj()).real).ravel(), n_bins)
        den_ += onp.bincount(ki.ravel(), (wHf * onp.abs(Eh) ** 2).ravel(), n_bins)
        cal.append((Gh, Eh))
    Rb = num / onp.maximum(den_, 1e-30)
    res_, cnt_ = onp.zeros(n_bins), onp.zeros(n_bins)
    for Gh, Eh in cal:
        res_ += onp.bincount(ki.ravel(), (wHf * onp.abs(Gh - Rb[ki] * Eh) ** 2).ravel(), n_bins)
        cnt_ += onp.bincount(ki.ravel(), wHf.ravel(), n_bins)
    del cal
    Nres_b = res_ / onp.maximum(cnt_, 1) / f_obs
    Rm = onp.where(inband & (kmagF > 0), Rb[ki], 0.0)
    Nres = Nres_b[ki]
    lin = b_eff * D_ratio * sqv_np
    log(f"[rb] response calibration ({len(Rb)} shells, {time.time() - tcal:.0f}s): k / R/R_lin / S/N(shot+Nres) / Nres/shot: "
        + "  ".join(f"{onp.sqrt(kbins[j] * kbins[j + 1]):.3f}/{Rb[j] / max(float(onp.median(lin[ki == j])), 1e-30):.2f}/"
                    f"{Rb[j] ** 2 * Nm / (Nn + Nres_b[j]):.2f}/{Nres_b[j] / Nn:.2f}" for j in range(0, n_bins, 3) if cnt_[j] > 0))
    den = Rm ** 2 * Nm + Nn + Nres
    xwf_hat = onp.where(kmagF > 0, Rm * Nm * Dm / den, 0.0)
    sg2 = onp.where(kmagF > 0, (Nn + Nres) / den, 0.0)      # g: the posterior-variance fraction per mode
    del Dm, den, Nres
    g2xi = sg2 * rf(xi0)                                      # g xi: the RB correction x - g xi (runbook 1.5)
    e0 = irf(xwf_hat + onp.sqrt(sg2) * rf(xi0))
    e = (W_FP * e0 + (1.0 - W_FP) * xi0)
    del e0, xwf_hat
    log(f"[rb] start: window-aware Wiener CR (b_eff D = {b_eff * D_ratio:.3f}; g at k = 0.05 / 0.1 / 0.2 / 0.4: "
        + " / ".join(f"{float(onp.median(sg2[(kmagF > kk / 1.1) & (kmagF < kk * 1.1)])):.3f}" for kk in (0.05, 0.1, 0.2, 0.4))
        + f"); prior centred on a draw (seed {RB_SEED}); pCN rho {PCN_RHO}; {'two GPUs' if two else 'one GPU'}")

    # ---- sec 1.1 tblur schedule
    k_cap = float(kmax_for_ngrid(RESM, BOX))
    N_ST, N_BAND = 25, 24

    def key_of(it):
        it = min(it, RB_ITERS - 1)
        u_ = it / max(RB_ITERS - 1.0, 1.0)
        if u_ <= RB_RAMP:
            v_ = min(it / max(RB_RAMP * RB_ITERS, 1.0), 1.0)
            q_ = onp.round(v_ * (N_ST - 1)) / (N_ST - 1)
            return k_cap * (1.0 + 7.0 * float(q_)) / 8.0
        v_ = (u_ - RB_RAMP) / (1.0 - RB_RAMP)
        j_ = int(onp.round(v_ * (N_BAND - 1)))
        return k_cap + (RB_KFINAL - k_cap) * (j_ / (N_BAND - 1.0))
    taper_of = lambda km: jnp.asarray(smoothstep_taper(kmag, km, 6.0))
    W1 = jnp.asarray(onp.ones_like(kmag))                    # the FINAL objective's band for the Fisher probes
    W1 = taper_of(RB_KFINAL)
    ip = lambda a, b: float(jnp.vdot(jnp.asarray(a), jnp.asarray(b)))

    # ---- sec 1.1: start shell Fisher of the final objective, one-sided FD (7 gradients), robust rules of sec 1.3
    kb1 = float(kmagF.max())
    fedges = [kb0, 0.025, 0.058, 0.133, 0.305, 0.701, kb1]
    fpath = out / "fisher_start.json"
    hfd = 1e-2

    def probe(lo, hi, prng, cap=None):
        mk = (kmagF >= lo) & (kmagF < hi)
        if cap is not None:
            mk &= kmagF <= cap
        ph = onp.exp(2j * onp.pi * prng.random(kmagF.shape))
        if mk.sum() == 0:
            return None
        v = irf(onp.where(mk, ph, 0.0))
        return jnp.asarray(v / onp.sqrt(onp.sum(v * v)))

    t0 = time.time()
    ej = jnp.asarray(e)
    if fpath.exists():
        fis = json.load(open(fpath))
    else:
        prng = onp.random.default_rng(42)
        _, gl0, _ = nll_and_glik(ej, W1)
        fis = []
        for lo, hi in zip(fedges[:-1], fedges[1:]):
            v = probe(lo, hi, prng)
            if v is None:
                continue
            _, glp, _ = nll_and_glik(ej + hfd * v, W1)
            fis.append(dict(k_lo=float(lo), k_hi=float(hi), F=ip(v, glp - gl0) / hfd))
            log(f"  [fisher] k [{lo:.4f}, {hi:.4f}): F = {fis[-1]['F']:.4e}  ({time.time() - t0:.0f}s)")
        del gl0, glp
        json.dump(fis, open(fpath, "w"), indent=1)
    _last = max(i for i, f_ in enumerate(fis) if f_["F"] > 0)
    _pos = [f_ if i <= _last else dict(f_, F=1e-6) for i, f_ in enumerate(fis) if f_["F"] > 0 or i > _last]
    cen = onp.array([onp.sqrt(f_["k_lo"] * f_["k_hi"]) for f_ in _pos]); Fv = onp.array([f_["F"] for f_ in _pos])

    def mass_from(cc_, ff_):
        cc_, ff_ = onp.asarray(cc_), onp.maximum(onp.asarray(ff_), 1e-8)
        return 1.0 + onp.where(kmagF > 0, onp.exp(onp.interp(onp.log(onp.clip(kmagF, cc_[0], cc_[-1])), onp.log(cc_), onp.log(ff_))), 0.0)
    MK = {"v": mass_from(cen, Fv)}
    r_edges = onp.geomspace(kb0, 0.7, 13); r_cen = onp.sqrt(r_edges[:-1] * r_edges[1:])
    PREV = dict(zip(r_cen.tolist(), onp.exp(onp.interp(onp.log(onp.clip(r_cen, cen[0], cen[-1])), onp.log(cen), onp.log(Fv))).tolist()))
    log("[rb] mass 1 + F_start: " + " ".join(f"{c_:.3f}:{f_:.3g}" for c_, f_ in zip(cen, Fv)))

    def measure_mass(x_at, label):                          # sec 1.3
        prng = onp.random.default_rng(4242)
        xj = jnp.asarray(x_at)
        _, g0, _ = nll_and_glik(xj, W1)
        cc_, ff_ = [], []
        for lo, hi, kc_ in zip(r_edges[:-1], r_edges[1:], r_cen.tolist()):
            v = probe(lo, hi, prng, cap=RB_KCAPPIN)
            if v is None:
                continue
            _, gp, _ = nll_and_glik(xj + hfd * v, W1)
            Fm = ip(v, gp - g0) / hfd
            old = PREV[kc_]
            if Fm > 0:
                PREV[kc_] = Fm
            cc_.append(kc_); ff_.append(PREV[kc_])
            log(f"  [mass] k [{lo:.4f}, {hi:.4f}): F at {label} = {Fm:10.4g} (previous {old:10.4g}) -> {PREV[kc_]:10.4g}")
        hi_ = [(c_, f_) for c_, f_ in zip(cen.tolist(), Fv.tolist()) if c_ > max(cc_)]
        cc_, ff_ = cc_ + [c_ for c_, _ in hi_], ff_ + [f_ for _, f_ in hi_]
        json.dump(dict(label=label, centers=cc_, F=ff_), open(out / "mass_refresh.json", "w"))
        return mass_from(cc_, ff_)

    def xi_step():                                          # sec 1.6
        PR["n"] += 1
        new = PCN_RHO * PR["xin"] + onp.sqrt(1.0 - PCN_RHO ** 2) * noise(7000 + PR["n"])
        d_out = new - PR["xin"]
        d_in = irf(rf(d_out) / MK["v"])
        shift = W_FP * d_in + (1.0 - W_FP) * d_out
        nonlocal g2xi
        g2xi = sg2 * rf(new)
        PR["xin"] = new; PR["xi"] = jnp.asarray(new)
        return shift

    # ---- sec 6: the health checks, on the REALISATION (the field the forward evolves)
    def shells(f, box, edges=EDGES):
        n = f.shape[0]; F = sf.rfftn(f, workers=W_)
        k1 = 2 * onp.pi * onp.fft.fftfreq(n, box / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, box / n)
        km = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
        w = onp.full(km.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
        idx = onp.digitize(km, edges) - 1; ok = (idx >= 0) & (idx < len(edges) - 1)
        return F, idx, ok, w

    def cross(fa, fb, box):
        A_, idx, ok, w = shells(fa, box); B_ = shells(fb, box)[0]
        pab = onp.bincount(idx[ok], (w * (A_ * onp.conj(B_)).real)[ok], len(EDGES) - 1)
        paa = onp.bincount(idx[ok], (w * onp.abs(A_) ** 2)[ok], len(EDGES) - 1)
        pbb = onp.bincount(idx[ok], (w * onp.abs(B_) ** 2)[ok], len(EDGES) - 1)
        return pab / onp.sqrt(paa * pbb), onp.sqrt(paa / pbb)

    dLt_in, dLt_out = dLt[cubeM], onp.roll(dLt, RESM // 2, axis=0)[cubeM]

    def health(s_, tag_):
        dL = irf(rf(onp.asarray(s_)) * sqv_np)
        din, dout = dL[cubeM], onp.roll(dL, RESM // 2, axis=0)[cubeM]
        v = din - din.mean(); kurt = float(onp.mean(v ** 4) / onp.mean(v ** 2) ** 2 - 3.0)
        r_in, A_in = cross(din, dLt_in, SIDEM * DXM)
        _, A_out = cross(dout, dLt_out, SIDEM * DXM)
        x_rb = irf(rf(onp.asarray(s_)) - g2xi)
        r_rb, A_rb = cross(irf(rf(x_rb) * sqv_np)[cubeM], dLt_in, SIDEM * DXM)
        hrec = dict(kurt=kurt, r_in=r_in.tolist(), A_in=A_in.tolist(), A_out=A_out.tolist(),
                    r_rb=r_rb.tolist(), A_rb=A_rb.tolist())
        log(f"    [health {tag_}] IC kurt (inside) {kurt:+.3f} | real r_in " + " ".join(f"{t:+.2f}" for t in r_in)
            + " | A_in " + " ".join(f"{t:.2f}" for t in A_in) + " | A_out " + " ".join(f"{t:.2f}" for t in A_out)
            + " | RB-mean r " + " ".join(f"{t:+.2f}" for t in r_rb))
        return hrec

    # ---- the anneal
    t_start = time.time()
    st = key_of(0); taper = taper_of(st)
    ej = jnp.asarray(e); del e
    u, gU, nll, g = U_vg(ej, taper)
    hist = [dict(it=-1, health=health(ej, "start"))]
    S, Y = [], []
    REFRESH = list(RB_REFRESH)
    log(f"[rb] tblur: k_max {k_cap / 8:.3f} -> {k_cap:.3f} (25 stops, {RB_RAMP:.0%}) -> {RB_KFINAL} (24 stops); "
        f"U {u:.1f} nll {nll:.1f}  ({time.time() - t0:.0f}s)")
    Mdev = jnp.asarray(MK["v"])
    for it in range(RB_ITERS):
        t_it = time.time()
        if REFRESH and it / max(RB_ITERS - 1.0, 1.0) >= REFRESH[0]:
            while REFRESH and it / max(RB_ITERS - 1.0, 1.0) >= REFRESH[0]:
                REFRESH.pop(0)
            MK["v"] = measure_mass(ej, f"it {it}"); Mdev = jnp.asarray(MK["v"])
            S, Y = [], []
            u, gU, nll, g = U_vg(ej, taper)
        if key_of(it) != st:                                 # a stop: band moves, centre steps, iterate kicked
            st = key_of(it); taper = taper_of(st)
            ej = ej + jnp.asarray(xi_step())
            u, gU, nll, g = U_vg(ej, taper)
        # L-BFGS two-loop on the host, H0 = 1 / (1 + F(k))
        q = onp.asarray(gU); al = []
        for sk_, yk in zip(reversed(S), reversed(Y)):
            rho = 1.0 / float(onp.vdot(yk, sk_)); a_ = rho * float(onp.vdot(sk_, q)); al.append((rho, a_)); q = q - a_ * yk
        z = onp.asarray(jnp.fft.irfftn(jnp.fft.rfftn(jnp.asarray(q)) / Mdev, s=shape)); del q
        for (sk_, yk), (rho, a_) in zip(zip(S, Y), reversed(al)):
            z = z + (a_ - rho * float(onp.vdot(yk, z))) * sk_
        d = jnp.asarray(-z); del z
        gd = ip(gU, d)
        if gd >= 0:
            S, Y = [], []
            d = jnp.fft.irfftn(-jnp.fft.rfftn(gU) / Mdev, s=shape); gd = ip(gU, d)
        lr, ok = 1.0, False
        for _ in range(12):                                  # sec 2: forward-only Armijo trials
            s_try = ej + lr * d
            u_try = nll_only(s_try, taper) + prior(s_try)
            if onp.isfinite(u_try) and u_try <= u + 1e-4 * lr * gd:
                ok = True; break
            lr *= 0.5
        if not ok:
            log(f"[rb] it {it}: line search failed; history reset"); S, Y = [], []
            continue
        u_new, g_new, nll, g = U_vg(s_try, taper)
        sv, yv = onp.asarray(s_try - ej, onp.float32), onp.asarray(g_new - gU, onp.float32)
        if float(onp.vdot(sv, yv)) > 1e-12:
            S.append(sv); Y.append(yv)
            if len(S) > RB_MHIST:
                S.pop(0); Y.pop(0)
        ej, u, gU = s_try, u_new, g_new
        rec = dict(it=it, k_max=st, U=u, nll=nll, lr=lr, t=time.time() - t_start, t_it=time.time() - t_it)
        if it % 5 == 4 or it == RB_ITERS - 1:
            dm = dm_of(ej); dm = dm / dm.mean() - 1
            rm, Am = r_of(dm, t1, t2)
            rec.update(r_m=rm.tolist(), A_m=Am.tolist(), health=health(ej, f"it {it}"))
            log(f"[rb] it {it:3d} k_max {st:.3f} U {u:.6e} nll {nll:.5e} lr {lr:g} ({rec['t']:.0f}s, {rec['t_it']:.0f}s/it) | "
                "evolved matter vs N-body r " + " ".join(f"{v:.2f}" for v in rm) + " | A " + " ".join(f"{v:.2f}" for v in Am))
        hist.append(rec)
        if it % 10 == 9 or it == RB_ITERS - 1:
            onp.save(out / "s_map.npy", onp.asarray(ej)); onp.save(out / "xi.npy", PR["xin"])
            json.dump(hist, open(out / "history.json", "w"))
    # products: the realisation (the field the forward evolves) and the posterior-mean estimate x - g xi
    dm = dm_of(ej); onp.save(out / "map_dm_cube.npy", (dm / dm.mean() - 1).astype(onp.float32))
    dmn = dm_of(ej, native=True); onp.save(out / "map_dm_native_cube.npy", (dmn / dmn.mean() - 1).astype(onp.float32))
    x_rb = jnp.asarray(irf(rf(onp.asarray(ej)) - g2xi))
    d2 = dm_of(x_rb); onp.save(out / "map_dm_rb_cube.npy", (d2 / d2.mean() - 1).astype(onp.float32))
    hfin = health(ej, "final")
    gate = dict(kurt_ok=abs(hfin["kurt"]) <= 0.02,          # runbook sec 6: realisation kurtosis within +-0.02
                A_out_ok=bool(min(hfin["A_out"][:6]) > 0.85 and max(hfin["A_out"][:6]) < 1.15),   # A outside ~1
                A_in_ok=bool(min(hfin["A_in"][:6]) > 0.80 and max(hfin["A_in"][:6]) < 1.10))      # inside 0.8-1.1
    gate["pass"] = all(gate.values())
    json.dump(dict(final=hfin, gate=gate, method="runbook sec 1 (map_rb)",
                   labels={"rb": "MAP mean estimate (x - g xi)", "real": "MAP realisation"}), open(out / "health.json", "w"), indent=1)
    json.dump(dict(history=hist, edges=EDGES.tolist(), bias=cvec, c0=c0, sigma0=s0),
              open(RESDIR / f"abacus_lrg_cube_{RB_TAG}.json", "w"))
    log(f"[rb] done, {time.time() - t_start:.0f}s; HEALTH GATE {'PASS' if gate['pass'] else 'FAIL'} {gate}")


# ============================================================================== figure (CPU)
NB = "/global/homes/c/cjacobus/ATLAS/Visualizations.ipynb"


def figure():
    """Visualizations.ipynb's first figure, executed from the notebook's own cell (same function, geometry, colours,
    zoom, scale bar), with panels (3) the Wiener solution as published (display suppression sigma_ZA) and (4) our MAP
    -- the evolved real-space matter field at the MAP initial conditions, native 3.9 Mpc/h voxels, no smoothing."""
    import matplotlib
    matplotlib.use("Agg")
    tag = os.environ.get("AL_TAG", "map")
    hj = RUN / tag / "health.json"                       # runbook sec 6: no figure from a run that fails its health checks
    if hj.exists() and not json.load(open(hj))["gate"]["pass"] and os.environ.get("AL_FORCE_FIG", "0") != "1":
        raise SystemExit(f"[figure] {tag} FAILED the runbook health gate {json.load(open(hj))['gate']}; "
                         "fix the run (AL_FORCE_FIG=1 renders it anyway, for diagnosis only)")
    nb = json.load(open(NB))
    src = "".join(nb["cells"][1]["source"])
    src = src[:src.index("print(f\"cube origin")]                       # the definitions only
    C = json.load(open(RUN / "calib.json")); F = C["fits"][str(C["best_sigma0"])]
    note = (r"LRG at $z = 0.5$, $\bar n = 3.02\times10^{-4}\,h^3\mathrm{Mpc}^{-3}$; Wiener $b = 2.12$, $\beta = 0.36$; "
            r"MAP with HEFT bias")
    i0 = src.index("        note = ("); i1 = src.index("fig.text(0.5, (NOTE_H / 2)")
    src = src[:i0] + f"        note = {note!r}\n        " + src[i1:]
    # AL_CMAP=rho (user, 2026-10-04): rho/rhobar on a log scale in the house black -> red -> off-white map
    # (hyppm.balance_cmaps.balance_red reversed: dark = underdense), instead of the notebook's SymLog balance on delta
    RHO = os.environ.get("AL_CMAP", "delta") == "rho"
    RHO_LIM = (0.1, 100.0)
    if RHO:
        src = src.replace("ticks=[-1, 0, 1, 10, 100])", "ticks=[0.1, 1, 10, 100])")
        src = src.replace("cb.set_ticklabels(['-1', '0', '1', '10', '100'])", "cb.set_ticklabels(['0.1', '1', '10', '100'])")
        # overlays (zoom box, connectors, scale bar, zoom frame) in white on the dark map; outer frames stay black
        for a_, b_ in (("color='k', lw=2.6", "color='w', lw=2.6"), ("color='k', zorder=5)", "color='w', zorder=5)"),
                       ("color='k', lw=1.6, zorder=6", "color='w', lw=1.6, zorder=6"),
                       ("color='k', lw=1.0, zorder=6", "color='w', lw=1.0, zorder=6"),
                       ("for sp in axz.spines.values():\n                sp.set_edgecolor('k')",
                        "for sp in axz.spines.values():\n                sp.set_edgecolor('w')")):
            assert a_ in src, a_
            src = src.replace(a_, b_)
    cwd = os.getcwd(); os.chdir("/global/homes/c/cjacobus/ATLAS")
    g = {}
    exec(compile(src, "Visualizations.ipynb[1]", "exec"), g)
    os.chdir(cwd)
    if RHO:
        from matplotlib.colors import LogNorm
        from hyppm.balance_cmaps import balance_red
        g["fp_delta_cmap_norm"] = lambda ncolors=512, vmax=100: (balance_red().reversed().to_mpl(), LogNorm(*RHO_LIM))
    sfx = "_rho" if RHO else ""
    lift = (lambda a: onp.clip(1.0 + a, RHO_LIM[0], None)) if RHO else (lambda a: a)
    FP = dict(onp.load(f"{ATL}/nbody_box_rsd/lrg_z0.500_maps_cluster.npz"))
    dm = onp.load(RUN / tag / "map_dm_cube.npy")

    def slab(cube_native):
        """the model's native-resolution slab covering the data layer SIDE // 2 (FINE layers averaged: the same
        3.906 Mpc/h thickness as the truth's particle layer); node j sits at (j + FINE/2) dx_model"""
        j0 = FINE * (SIDE // 2) - FINE // 2
        return cube_native[:, j0:j0 + FINE, :].mean(axis=1)

    nat = RUN / tag / "map_dm_native_cube.npy"
    FP["map"] = slab(onp.load(nat)) if nat.exists() else dm[:, SIDE // 2, :]
    for kk in ("particles", "delta_g_s", "wf_sup", "map"):
        FP[kk] = lift(FP[kk])
    cbt = r"Density $\rho/\bar\rho$" if RHO else r"Over-density $\delta$"
    if RHO:
        titles = (r"N-body Target $\rho_m/\bar\rho$", r"Galaxy Density $n_g/\bar n$", r"Wiener Solution $1+\hat{\delta}_g$",
                  r"MAP Solution $\hat\rho_m/\bar\rho$")
    else:
        titles = (r"N-body Target $\delta_m$", r"Galaxy Density $\delta_g$", r"Wiener Solution $\hat{\delta}_g$",
                  r"MAP Solution $\hat{\delta}_m$")
    out = str(RESDIR / f"abacus_lrg_cube_wiener_vs_{tag}_2x2{sfx}.png")
    g["plot_fullpage_2x2_zoom"](FP, target="wf_sup", solve="map", titles=titles, save=out, cb_title=cbt)
    # the same page with our forward of the TRUE ICs in place of the galaxies (user, 2026-10-04): what the model
    # can do at best, side by side with the truth and both solutions
    FC = dict(FP)
    natc = RUN / "ceiling_dm_native_cube.npy"
    FC["delta_g_s"] = lift(slab(onp.load(natc)) if natc.exists() else onp.load(RUN / "ceiling_dm_cube.npy")[:, SIDE // 2, :])
    g["plot_fullpage_2x2_zoom"](FC, target="wf_sup", solve="map", cb_title=cbt,
                                titles=(titles[0], r"Forward of True ICs $\rho_m/\bar\rho$" if RHO else
                                        r"Forward of True ICs $\delta_m$", titles[2], titles[3]),
                                save=str(RESDIR / f"abacus_lrg_cube_truthfwd_wiener_{tag}_2x2{sfx}.png"))
    if os.environ.get("AL_MAPS_ONLY", "0") == "1":
        return

    # ---- the k-resolved score of both solutions against the same truth (the two halves: no truth shot noise)
    T = onp.load(RUN / "truth_cube.npz"); t1, t2 = T["h1"], T["h2"]
    W = onp.load(RUN / "atlas_wf_cluster_3d.npz")
    fields = {"Wiener (as solved)": W["wf"], "Wiener (display sup.)": W["wf_sup"]}
    hj = RUN / tag / "health.json"
    if hj.exists():
        H_ = json.load(open(hj))
        fields[H_["labels"]["real"]] = dm
        fields[H_["labels"]["rb"]] = onp.load(RUN / tag / "map_dm_rb_cube.npy")
    elif (RUN / tag / "map_dm_rb_cube.npy").exists():
        fields["MAP, freeze (held-draw mean)"] = onp.load(RUN / tag / "map_dm_rb_cube.npy")
        fields["MAP, freeze (one realisation)"] = dm
    else:
        fields["MAP"] = dm
    fields["forward(true IC)"] = onp.load(RUN / "ceiling_dm_cube.npy")
    alt = os.environ.get("AL_TAG_ALT", "map_k05")
    if (RUN / alt / "map_dm_cube.npy").exists() and alt != tag:
        lab = {"map_k05": r"MAP, band $k \leq 0.5$", "map": "plain MAP (no freeze)",
               "f1_fz_s0": "MAP at 256/Gpc (freeze, held-draw mean)",
               "f2fz_s0": "earlier freeze MAP (failed health)"}.get(alt, f"MAP ({alt})")
        rbp = RUN / alt / "map_dm_rb_cube.npy"
        fields[lab] = onp.load(rbp if rbp.exists() else RUN / alt / "map_dm_cube.npy")
    # runbook sec 1.5 / open item 8: a draw-centred MAP is a posterior SAMPLE; average realisations for a mean.
    # AL_TAG_SEEDS="rb_s0,rb_s1": the mean of the seeds' realisations, and (r panel) the many-draw mean implied by
    # r(sample, truth) / sqrt(r(seed_a, seed_b)) (two samples share the posterior mean; their correlation is r_mean^2)
    seeds = [t_ for t_ in os.environ.get("AL_TAG_SEEDS", "").split(",") if t_]
    implied = None
    if len(seeds) >= 2:
        reals = [onp.load(RUN / t_ / "map_dm_cube.npy").astype(onp.float64) for t_ in seeds]
        fields[f"MAP, mean of {len(seeds)} realisations"] = sum(reals) / len(reals)
        implied = (reals[0], reals[1])
    edges = onp.array([0.013, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8])
    kc = onp.sqrt(edges[1:] * edges[:-1])
    box = SIDE * DX
    Ptt = pk_shells(t1, t2, box, edges)
    import matplotlib.pyplot as plt
    rec = {"k": kc.tolist(), "edges": edges.tolist()}
    with plt.rc_context(g["RC_FP"]):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
        sty = {"Wiener (as solved)": ("#2166ac", "-"), "Wiener (display sup.)": ("#92c5de", "--"),
               "forward(true IC)": ("0.4", ":")}
        extra = iter([("#ef8a62", "--"), ("#b2182b", "-."), ("#bababa", "-."), ("#d6604d", "-")])
        for nm, f in fields.items():
            col, ls = sty.get(nm) or next(extra)
            Pff = pk_shells(f, f, box, edges); Pft = 0.5 * (pk_shells(f, t1, box, edges) + pk_shells(f, t2, box, edges))
            r = Pft / onp.sqrt(Pff * Ptt); T_ = Pft / Ptt
            rec[nm] = dict(r=r.tolist(), T=T_.tolist(), A=onp.sqrt(Pff / Ptt).tolist())
            ax[0].plot(kc, r, color=col, ls=ls, lw=2, label=nm); ax[1].plot(kc, T_, color=col, ls=ls, lw=2, label=nm)
        if implied is not None:
            ra, rb_ = implied
            Pab = pk_shells(ra, rb_, box, edges); Paa = pk_shells(ra, ra, box, edges); Pbb = pk_shells(rb_, rb_, box, edges)
            r01 = Pab / onp.sqrt(Paa * Pbb)
            Pat = 0.5 * (pk_shells(ra, t1, box, edges) + pk_shells(ra, t2, box, edges))
            r_a = Pat / onp.sqrt(Paa * Ptt)
            r_imp = r_a / onp.sqrt(onp.clip(r01, 1e-6, None))
            rec["implied_mean_r"] = r_imp.tolist(); rec["r_seed_seed"] = r01.tolist()
            ax[0].plot(kc, r_imp, color="#b2182b", ls=":", lw=2.2, label="MAP, implied many-draw mean")
        for a, yl in zip(ax, (r"$r(k)$ with the N-body $\delta_m$", r"$P_{\times}/P_{\rm truth}$ (transfer)")):
            a.set_xscale("log"); a.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$", fontsize=14); a.set_ylabel(yl, fontsize=14)
            a.axhline(1, color="k", lw=0.6); a.grid(alpha=0.3)
        ax[0].set_ylim(0, 1.02); ax[1].set_ylim(0, 1.3); ax[0].legend(fontsize=11)
        fig.suptitle("Same cube, same data, same noise: score against the N-body truth (500 Mpc/h cube, LRG z = 0.5)",
                     fontsize=13)
        fig.tight_layout()
        fig.savefig(RESDIR / f"abacus_lrg_cube_wiener_vs_{tag}_rk.png", dpi=150, facecolor="white")
    json.dump(rec, open(RESDIR / f"abacus_lrg_cube_wiener_vs_{tag}_rk.json", "w"), indent=1)
    for i, k in enumerate(kc):
        log(f"[figure] k {k:.3f}: " + "  ".join(f"{nm} r {rec[nm]['r'][i]:.3f} T {rec[nm]['T'][i]:.2f}" for nm in fields))
    log(f"[figure] wrote {out} (+ .pdf) and the r(k) figure/json")


if __name__ == "__main__":
    {"prep": prep, "prep_fine": prep_fine, "calib": calib, "map": mapstage, "map_rb": map_rb, "calib_sat": calib_sat, "figure": figure}[STAGE]()
