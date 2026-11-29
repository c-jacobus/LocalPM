"""ZOOM SUITE: our nested multi-resolution forward against multi-resolution N-body codes on ONE universe with an independent truth
(documentation/CODE_AUDIT_2026-11-02.md addendum 2026-11-24; user: "compare our multi-scale method to other codes like Gadget, RAMSES ...
matched accuracy at faster speeds and appropriate gradient handling").

Universe: Quijote fiducial #0 (1 Gpc/h, its OWN IC phases: psi_1 / psi_2 on the 512^3 lattice, unit growth). Truth: its Gadget-III
z = 0 snapshot (512^3, dx = 1.95 Mpc/h), CIC on the 512^3 grid. Zoom: the central 500 Mpc/h cube at the truth's resolution (512 per
Gpc/h), everything outside at half of it (256 per Gpc/h).

  prep        (CPU) delta_L from psi_1 (spectral divergence), the WHITENED noise of the true phases for our IC stage (per-mode division by
              the FFT reference's own transfer), the nested model's parameters (root noise = coif3 restriction, child detail
              coefficients on its box), the truth re-convolved with the CIC window, absolute checks.
  ours        (GPU) hyppm.lightcone.nested.Nested, snapshot at a = 1: 256 tier on the whole box + 512 tier on the central 500 Mpc/h;
              forward and gradient timed; fields saved.
  gadget_ic   (CPU) multi-mass zoom ICs for Gadget-4 from the SAME psi_1 / psi_2 (2LPT at a = 0.1, our start): fine lattice inside
              the cube, 2^3-averaged displacements and 8x the mass outside.
  gadget_post (CPU) a Gadget-4 snapshot -> mass-weighted CIC on the 512^3 grid.
  compare     (CPU) every arm against the truth under the same smooth window on the central cube, k-resolved (power and cross power
              aggregated per shell first), + the cost table -> results/zoom_suite.json
"""
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as onp

OUT = Path(os.environ.get("ZS_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/zoom_suite"))
OUT.mkdir(parents=True, exist_ok=True)
QJ = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
PSI1 = QJ / "quijote_realphase_wholebox_compare" / "gp_grid_512.npy"
PSI2 = QJ / "gravity_split_quijote" / "psi2_grid_512.npy"
TRUE = QJ / "quijote_realphase_wholebox_compare" / "quijote_true_delta_deconv_res512_z0.npy"
N, BOX = 512, 1000.0
DX = BOX / N
Z0, Z1 = 128, 384                                           # the zoom cube in fine cells (central 500 Mpc/h)
A_INI = 0.1
MODE = sys.argv[1]
log = lambda *a: print(f"[zs {MODE}]", *a, flush=True)


def kvec(n, d):
    k = 2 * onp.pi * onp.fft.fftfreq(n, d)
    return k[:, None, None], k[None, :, None], (2 * onp.pi * onp.fft.rfftfreq(n, d))[None, None, :]


def cic_window(n, d):
    kx, ky, kz = kvec(n, d)
    return (onp.sinc(kx * d / (2 * onp.pi)) * onp.sinc(ky * d / (2 * onp.pi)) * onp.sinc(kz * d / (2 * onp.pi))) ** 2


def moments(d):
    d = onp.asarray(d, onp.float64)
    s = d.std()
    return dict(sigma=float(s), skew=float(((d - d.mean()) ** 3).mean() / s ** 3), max=float(d.max()), frac_gt10=float((d > 10).mean()))


def cic_deposit(pos, mass, n, box):
    """mass-weighted CIC on an n^3 periodic grid (cell i covers [i, i + 1) d; a particle at x deposits around x / d), in slabs of
    particles; -> density in units of the mean."""
    g = onp.zeros((n, n, n), onp.float64)
    d = box / n
    for s0 in range(0, len(pos), 1 << 24):
        x = onp.asarray(pos[s0:s0 + (1 << 24)], onp.float64) / d
        w = onp.asarray(mass[s0:s0 + (1 << 24)], onp.float64) if not onp.isscalar(mass) else onp.full(len(x), float(mass))
        i0 = onp.floor(x).astype(onp.int64)
        f = x - i0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    ww = w * (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if c else 1 - f[:, 2])
                    onp.add.at(g, ((i0[:, 0] + a) % n, (i0[:, 1] + b) % n, (i0[:, 2] + c) % n), ww)
    return (g / g.mean()).astype(onp.float32)


if MODE == "prep":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("HYPPM_PHYSICS", "diffpm")
    t0 = time.time()
    psi1 = onp.load(PSI1, mmap_mode="r")
    kx, ky, kz = kvec(N, DX)
    dk = sum(-1j * k_ * onp.fft.rfftn(onp.asarray(psi1[..., a], onp.float64)) for a, k_ in enumerate((kx, ky, kz)))     # delta = -div psi
    nyq = onp.pi / DX
    dk = onp.where((abs(kx) >= nyq * 0.9999) | (abs(ky) >= nyq * 0.9999) | (abs(kz) >= nyq * 0.9999), 0.0, dk)          # Nyquist planes: ambiguous
    dL = onp.fft.irfftn(dk, s=(N,) * 3)
    log(f"delta_L from psi_1: std {dL.std():.4f} (prep.json of the matched harness: 2.6128)")
    # the FFT reference of OUR IC stage for a test noise: its per-mode transfer T = delta_k / eps_k (linear, translation invariant)
    from hyppm.ic import gauss_fit as gf, twolevel as tl
    pk = gf.load_pk()
    et = onp.random.default_rng(3).standard_normal((N,) * 3)
    rd, _ = tl.global_reference(et, DX, pk)
    Tk = onp.fft.rfftn(onp.asarray(rd, onp.float64)) / onp.fft.rfftn(et)
    good = abs(Tk) > 1e-6 * abs(Tk).max()
    eps = onp.fft.irfftn(onp.where(good, dk / onp.where(good, Tk, 1.0), 0.0), s=(N,) * 3)
    e_ = eps.ravel()
    log(f"reference transfer: imaginary part / real {abs(Tk.imag).max() / abs(Tk.real).max():.1e}; reference delta std {onp.asarray(rd).std():.4f}; "
        f"whitened noise: mean {e_.mean():+.2e}, std {e_.std():.5f}, excess kurtosis {((e_ - e_.mean()) ** 4).mean() / e_.var() ** 2 - 3:+.4f} "
        f"(unit white = the IC's power matches our spectrum)")
    chk = onp.asarray(tl.global_reference(eps, DX, pk)[0], onp.float64)
    log(f"round trip (reference IC of the whitened noise vs delta_L): rel rms {onp.sqrt(((chk - dL) ** 2).mean() / (dL ** 2).mean()):.2e}")
    # the nested parameters: one coif3 analysis level (orthonormal: restriction + 7 detail sub-bands)
    import jax, jax.numpy as jnp
    from hyppm.ic import wavelet as wv
    c, det = wv.analyze(jnp.asarray(eps, jnp.float32), 1)
    c, d1 = onp.asarray(c), onp.asarray(det[0])
    h0, h1 = Z0 // 2, Z1 // 2
    onp.save(OUT / "eps_512.npy", eps.astype(onp.float32))
    onp.save(OUT / "P0_root_256.npy", c)
    onp.save(OUT / "P1_detail_zoom.npy", d1[:, h0:h1, h0:h1, h0:h1])
    log(f"nested parameters: root noise {c.shape} std {c.std():.4f}; zoom details {d1[:, h0:h1, h0:h1, h0:h1].shape} std {d1.std():.4f}")
    # the truth, re-convolved with the CIC window (every arm is compared as a CIC field on the 512^3 grid)
    tr = onp.load(TRUE).astype(onp.float64)
    trc = onp.fft.irfftn(onp.fft.rfftn(tr) * cic_window(N, DX), s=(N,) * 3)
    onp.save(OUT / "truth_cic_512.npy", (1.0 + trc).astype(onp.float32))
    rec = dict(std_dL=float(dL.std()), eps_std=float(e_.std()), truth_deconv=moments(tr), truth_cic=moments(trc), t_s=time.time() - t0)
    log(f"ABSOLUTE truth z = 0 (CIC, dx = {DX:.2f}): sigma(delta) {rec['truth_cic']['sigma']:.3f}, skewness {rec['truth_cic']['skew']:+.1f}, "
        f"max {rec['truth_cic']['max']:.0f}, cells > 10: {100 * rec['truth_cic']['frac_gt10']:.2f}%")
    (OUT / "prep.json").write_text(json.dumps(rec, indent=1))


if MODE == "ours":
    # ZS_ARM = nested (256 tier whole box + 512 tier zoom) | uni512 (the 512 tier on the whole box: the all-fine run of the same model)
    ARM = os.environ.get("ZS_ARM", "nested")
    NDEV = int(os.environ.get("ZS_NDEV", 4))
    import jax, jax.numpy as jnp
    from hyppm.lightcone import nested as NS
    ENVX = json.loads(os.environ.get("ZS_ENV", "{}"))        # extra engine settings (e.g. {"LH_NP": "16"}) -- recorded in the tag
    TAG = ARM + os.environ.get("ZS_TAG", "")
    t0 = time.time()
    if ARM == "nested":
        specs = [NS.TierSpec(256, 128, 2, buffer=8, ghost=8, env=ENVX), NS.TierSpec(512, 128, 2, buffer=16, ghost=16, offset=(Z0 // 2,) * 3, env=ENVX)]
        P = [onp.load(OUT / "P0_root_256.npy"), onp.load(OUT / "P1_detail_zoom.npy")]
    else:
        specs = [NS.TierSpec(512, 128, 4, buffer=16, ghost=16, env=ENVX)]
        P = [onp.load(OUT / "eps_512.npy")]
    M = NS.Nested(specs, devices=NDEV, snapshot=1.0)
    t_build = time.time() - t0
    ts = []
    for rep in range(3):
        ta = time.time(); out = M.forward(P); jax.block_until_ready(out[-1][1]); tb = time.time()
        cts = [jnp.ones_like(o[0]) * 1e-3 for o in out]
        g = M.vjp(cts); jax.block_until_ready(g); tc = time.time()
        ts.append((tb - ta, tc - tb))
        log(f"{TAG} rep {rep}: forward {tb - ta:.2f} s, gradient {tc - tb:.2f} s")
    rec = dict(arm=TAG, ndev=NDEV, env=ENVX, build_s=t_build, forward_s=min(t[0] for t in ts[1:]), gradient_s=min(t[1] for t in ts[1:]),
               tiles=[int(sp.tiles ** 3) for sp in specs], grad_norms=[float(jnp.sqrt(jnp.sum(jnp.asarray(x) ** 2))) for x in g],
               grad_finite=bool(all(bool(jnp.all(jnp.isfinite(jnp.asarray(x)))) for x in g)), absolute=[])
    for i, o in enumerate(out):
        m = onp.asarray(o[1], onp.float32)
        onp.save(OUT / f"ours_{TAG}_tier{i}.npy", m)
        rec["absolute"].append(dict(tier=i, mean=float(m.mean()), **moments(m / m.mean() - 1)))
        log(f"{TAG} tier {i} ABSOLUTE (z = 0 snapshot, dx = {M.tiers[i]['dx']:.2f}): mean {m.mean():.6f}, sigma(delta) {rec['absolute'][-1]['sigma']:.3f}, "
            f"skewness {rec['absolute'][-1]['skew']:+.1f}, max {rec['absolute'][-1]['max']:.0f}")
    try:
        import subprocess
        rec["gpu_mem_mib"] = [int(v) for v in subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()]
    except Exception:
        pass
    (OUT / f"ours_{TAG}.json").write_text(json.dumps(rec, indent=1))
    log(f"{TAG}: build {t_build:.0f} s; warm forward {rec['forward_s']:.2f} s, gradient {rec['gradient_s']:.2f} s on {NDEV} GPUs; gradient finite {rec['grad_finite']}")


def lpt_state(p1, p2, q, a):
    """the model's own 2LPT start (driver.initial_state): x = q + D psi_1 + D_2 psi_2; peculiar velocity a dx/dt in km/s
    (positions in Mpc/h: a^2 E(a) 100 x d/da)."""
    from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
    c = Cosmology(QUIJOTE_FIDUCIAL)
    aa = onp.array([a])
    D, D2, dD, dD2, E = (float(onp.asarray(f(aa))[0]) for f in (c.Dplus, c.D2plus, c.Dplusda, c.D2plusda, c.E))
    return q + D * p1 + D2 * p2, a * a * E * 100.0 * (dD * p1 + dD2 * p2)


if MODE == "gadget_ic":
    # ZS_GIC = zoom (fine lattice in the cube, 2^3-averaged outside) | lo (the 256^3 averaged lattice everywhere: the cheap uniform run)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import h5py
    KIND = os.environ.get("ZS_GIC", "zoom")
    p1 = onp.load(PSI1).astype(onp.float64); p2 = onp.load(PSI2).astype(onp.float64)
    ax = onp.arange(N) * DX
    q = onp.stack(onp.meshgrid(ax, ax, ax, indexing="ij"), -1)
    blk = lambda f: f.reshape(N // 2, 2, N // 2, 2, N // 2, 2, 3).mean(axis=(1, 3, 5))
    p1c, p2c, qc = blk(p1), blk(p2), blk(q)                 # the coarse lattice: block-mean displacement at the block's centre
    inz = onp.zeros((N // 2,) * 3, bool)
    if KIND == "zoom":
        inz[Z0 // 2:Z1 // 2, Z0 // 2:Z1 // 2, Z0 // 2:Z1 // 2] = True
    xf, vf = lpt_state(p1[Z0:Z1, Z0:Z1, Z0:Z1].reshape(-1, 3), p2[Z0:Z1, Z0:Z1, Z0:Z1].reshape(-1, 3), q[Z0:Z1, Z0:Z1, Z0:Z1].reshape(-1, 3), A_INI)
    xc, vc = lpt_state(p1c[~inz], p2c[~inz], qc[~inz], A_INI)
    if KIND == "hi":                                        # the uniform 512^3 box at the truth's resolution (code-comp bars, 2026-11-24)
        xf, vf = lpt_state(p1.reshape(-1, 3), p2.reshape(-1, 3), q.reshape(-1, 3), A_INI)
        xc, vc = xc[:0], vc[:0]
    elif KIND != "zoom":
        xf, vf = xf[:0], vf[:0]
    rhoc = 27.7536627                                         # 1e10 Msun/h per (Mpc/h)^3
    m_f = 0.3175 * rhoc * DX ** 3
    pos = onp.mod(onp.concatenate([xf, xc]), BOX); vel = onp.concatenate([vf, vc]) / onp.sqrt(A_INI)
    mass = onp.concatenate([onp.full(len(xf), m_f), onp.full(len(xc), 8 * m_f)])
    assert abs(mass.sum() / (0.3175 * rhoc * BOX ** 3) - 1) < 1e-10
    d = OUT / f"gadget_{KIND}"
    (d / "output").mkdir(parents=True, exist_ok=True)
    with h5py.File(d / "ics.hdf5", "w") as f:
        h = f.create_group("Header")
        npart = onp.array([0, len(pos)], onp.uint64)
        for k, v in dict(NumPart_ThisFile=npart, NumPart_Total=npart, NumPart_Total_HighWord=onp.zeros(2, onp.uint32), MassTable=onp.zeros(2),
                         Time=A_INI, Redshift=1 / A_INI - 1, BoxSize=BOX, NumFilesPerSnapshot=onp.int32(1), Omega0=0.3175, OmegaLambda=0.6825,
                         OmegaBaryon=0.049, HubbleParam=0.6711).items():
            h.attrs[k] = v
        g = f.create_group("PartType1")
        g["Coordinates"] = pos; g["Velocities"] = vel; g["Masses"] = mass
        g["ParticleIDs"] = onp.arange(1, len(pos) + 1, dtype=onp.uint32)
    soft = DX / 25.0
    tpl = open("/pscratch/sd/c/cjacobus/ext_codes/refruns/gadget4_param.txt.template").read()
    (d / "outputs.txt").write_text("1.0\n")
    for a_, b_ in (("@ICFILE@", str(d / "ics")), ("@OUTDIR@", str(d / "output")), ("@OUTLIST@", str(d / "outputs.txt")), ("@BOX@", repr(BOX)),
                   ("@SOFT@", repr(soft)), ("@AINI@", repr(A_INI))):
        tpl = tpl.replace(a_, b_)
    (d / "param.txt").write_text(tpl)
    disp = onp.sqrt(((xf - (q.reshape(-1, 3) if KIND == "hi" else q[Z0:Z1, Z0:Z1, Z0:Z1].reshape(-1, 3))) ** 2).sum(1).mean()) if len(xf) else float("nan")
    log(f"{KIND}: {len(xf)} fine + {len(xc)} coarse particles (masses {m_f:.3f} / {8 * m_f:.3f} e10 Msun/h), softening {soft:.4f} Mpc/h; "
        f"ABSOLUTE at a = {A_INI}: rms 2LPT displacement of the fine particles {disp:.3f} Mpc/h, rms velocity {onp.sqrt((vel ** 2).sum(1).mean()) * onp.sqrt(A_INI):.1f} km/s")

if MODE == "gadget_post":
    import h5py
    KIND = sys.argv[2]
    d = OUT / f"gadget_{KIND}"
    f = sorted((d / "output").glob("snapshot_*.hdf5"))[-1]
    with h5py.File(f, "r") as h:
        pos, mass, a = h["PartType1/Coordinates"][:], h["PartType1/Masses"][:], float(h["Header"].attrs["Time"])
    assert abs(a - 1.0) < 1e-6, a
    rho = cic_deposit(pos, mass, N, BOX)
    onp.save(OUT / f"gadget_{KIND}_cic_512.npy", rho)
    log(f"{KIND}: {f.name} a = {a:.4f}, {len(pos)} particles -> CIC 512^3; ABSOLUTE {moments(rho - 1)}")

if MODE == "ramses_ic":
    # the SAME multi-mass particle load as Gadget-4's (read back from its IC file), as RAMSES 'ascii' particles (code units of
    # ref_hydro_ics.write_ramses_ics: x / L - 1/2, v a / (100 L), mass / total), + the grafic header file init_cosmo reads.
    import h5py
    sys.path.insert(0, str(REPO / "investigations"))
    import ref_hydro_ics as RH
    RK = os.environ.get("ZS_GIC", "zoom")                   # zoom | hi (the uniform 512^3 box: base level 9, refinement everywhere)
    d = OUT / f"ramses_{RK}"
    (d / "ics").mkdir(parents=True, exist_ok=True)
    with h5py.File(OUT / f"gadget_{RK}" / "ics.hdf5", "r") as h:
        pos, vel, mass = h["PartType1/Coordinates"][:], h["PartType1/Velocities"][:] * onp.sqrt(A_INI), h["PartType1/Masses"][:]
    arr = onp.empty((len(pos), 7))
    arr[:, :3] = onp.mod(pos, BOX) / BOX - 0.5
    arr[:, 3:6] = vel * A_INI / (100.0 * BOX)
    arr[:, 6] = mass / mass.sum()
    onp.savetxt(d / "ics" / "ic_part", arr, fmt="%.10e")
    LEV = 9 if RK == "hi" else 8
    hdr = (2 ** LEV,) * 3 + (BOX / 2 ** LEV / 0.6711, 0.0, 0.0, 0.0, A_INI, 0.3175, 0.6825, 67.11)
    z = onp.zeros((2 ** LEV,) * 3, onp.float32)
    for nm in ("ic_velcx", "ic_velcy", "ic_velcz", "ic_deltab"):
        RH._write_grafic(str(d / "ics" / nm), z, hdr)
    LMAX = int(os.environ.get("ZS_RLMAX", 12))
    nml = f"""! RAMSES zoom, DM only: base 256^3 (level 8) on the 1 Gpc/h box, quasi-Lagrangian refinement (8 fine-particle masses per cell) allowed
! only inside the central 500 Mpc/h cube (exp_refine = 10: a rounded cube of half width r_refine), up to level {LMAX} (dx = {BOX / 2 ** LMAX:.3f} Mpc/h).
&RUN_PARAMS
cosmo=.true.
pic=.true.
poisson=.true.
hydro=.false.
nrestart=0
nremap=5
nsubcycle=1,1,2
ncontrol=10
verbose=.false.
/
&OUTPUT_PARAMS
noutput=1
aout=1.0
exact_output_time=.true.
/
&INIT_PARAMS
filetype='ascii'
initfile(1)='{d / "ics"}'
/
&AMR_PARAMS
levelmin={LEV}
levelmax={LMAX}
ngridmax=1500000
npartmax=6000000
nexpand=1
/
&REFINE_PARAMS
m_refine={",".join(["8."] * (LMAX - LEV + 1))}
mass_sph={float(mass.min() / mass.sum()):.10e}
x_refine={",".join(["0.5"] * (LMAX - LEV + 1))}
y_refine={",".join(["0.5"] * (LMAX - LEV + 1))}
z_refine={",".join(["0.5"] * (LMAX - LEV + 1))}
r_refine={",".join([("10." if RK == "hi" else "0.25")] * (LMAX - LEV + 1))}
exp_refine={",".join(["10."] * (LMAX - LEV + 1))}
interpol_var=1
interpol_type=0
/
&POISSON_PARAMS
/
"""
    (d / "run.nml").write_text(nml)
    log(f"ramses zoom: {len(pos)} particles -> {d / 'ics' / 'ic_part'}; levelmin {LEV}, levelmax {LMAX}; mass_sph {mass.min() / mass.sum():.3e}")

if MODE == "compare":
    tr = onp.load(OUT / "truth_cic_512.npy")[Z0:Z1, Z0:Z1, Z0:Z1].astype(onp.float64)
    n = Z1 - Z0
    kx, ky, kz = kvec(n, DX)
    K = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    KE = [0.03, 0.06, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.61]
    arms = {}
    for name, f, crop in (("ours nested (256 + 512 zoom)", "ours_nested_tier1.npy", False), ("ours uniform 512", "ours_uni512_tier0.npy", True),
                          ("Gadget-4 TreePM zoom", "gadget_zoom_cic_512.npy", True), ("RAMSES AMR zoom", "ramses_zoom_cic_512.npy", True),
                          ("ours nested np16", "ours_nestednp16_tier1.npy", False), ("ours nested 2x mesh", "ours_nestedmf2_tier1.npy", False), ("ours nested 2x mesh, 24 steps from a = 0.05", "ours_nestedmf2a05_tier1.npy", False),
                          ("Gadget-4 PM-only zoom", "gadget_zoompm_cic_512.npy", True)):
        if (OUT / f).exists():
            a = onp.load(OUT / f).astype(onp.float64)
            if name.startswith("ours"):
                # the mosaic PAINTS its output with TSC (paint_gather.scatter_multi_scan order 3); the truth and the other codes are CIC
                # fields here. One sinc per axis is divided out on the field's own periodic grid (first version of this suite did not:
                # a spurious extra power loss of -2 / -5 / -11% at k 0.25 / 0.4 / 0.65 in every one of our arms).
                na = a.shape[0]
                qx, qy, qz = kvec(na, DX)
                S = onp.sinc(qx * DX / (2 * onp.pi)) * onp.sinc(qy * DX / (2 * onp.pi)) * onp.sinc(qz * DX / (2 * onp.pi))
                a = onp.fft.irfftn(onp.fft.rfftn(a) / S, s=(na,) * 3)
            arms[name] = a[Z0:Z1, Z0:Z1, Z0:Z1] if crop else a
            assert arms[name].shape == (n,) * 3, (name, arms[name].shape)
    rec = dict(truth=moments(tr - 1), arms={})
    x = (onp.minimum(onp.arange(n), n - 1 - onp.arange(n)) + 0.5) * DX
    for name, a in arms.items():
        r_ = dict(absolute=moments(a / a.mean() - 1), mean_in_cube=float(a.mean()), truth_mean_in_cube=float(tr.mean()), windows={})
        for apron in (50.0, 100.0, 150.0):
            w1 = onp.clip((x - apron) / 30.0, 0, 1); w1 = w1 * w1 * (3 - 2 * w1)
            W = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]
            fa, fb = onp.fft.rfftn((a - 1) * W), onp.fft.rfftn((tr - 1) * W)
            sh = []
            for lo, hi in zip(KE[:-1], KE[1:]):
                q = (K >= lo) & (K < hi)
                pa, pb, xc = (abs(fa[q]) ** 2).sum(), (abs(fb[q]) ** 2).sum(), (fa[q] * fb[q].conj()).real.sum()
                sh.append(dict(k_lo=lo, k_hi=hi, P_ratio_minus_1=float(pa / pb - 1), one_minus_r=float(1 - xc / onp.sqrt(pa * pb)), modes=int(q.sum())))
            r_["windows"][f"apron{int(apron)}"] = dict(fraction=float(W.mean()), shells=sh)
            log(f"{name}, window {apron:.0f} Mpc/h inside the zoom faces (P / P_truth - 1 | 1 - r): " + "  ".join(
                f"{s_['k_lo']:g}-{s_['k_hi']:g}: {s_['P_ratio_minus_1']:+.3f} | {s_['one_minus_r']:.1e}" for s_ in sh))
        # cell-level agreement by distance to the zoom's faces (a diagnostic: where each arm's zoom becomes valid)
        D3 = onp.minimum.reduce(onp.meshgrid(x, x, x, indexing="ij"))
        r_["by_distance"] = []
        for lo, hi in ((0, 15), (15, 31), (31, 62), (62, 94), (94, 125), (125, 188), (188, 250)):
            q = (D3 >= lo) & (D3 < hi)
            r_["by_distance"].append(dict(d_lo=lo, d_hi=hi, one_minus_r=float(1 - onp.corrcoef(a[q], tr[q])[0, 1]), mean_ratio_minus_1=float(a[q].mean() / tr[q].mean() - 1)))
        log(f"{name}, cell-level 1 - r vs truth by distance to the zoom faces: " + "  ".join(f"{b['d_lo']}-{b['d_hi']}: {b['one_minus_r']:.3f}" for b in r_["by_distance"]))
        rec["arms"][name] = r_
    # costs
    cost = {}
    for f in sorted(OUT.glob("ours_*.json")):
        j = json.load(open(f))
        cost[j["arm"]] = dict(forward_s=j["forward_s"], gradient_s=j["gradient_s"], gpus=j["ndev"], tiles=j["tiles"], build_s=j["build_s"])
    for kind in ("zoom", "zoompm"):
        tl_ = OUT / f"gadget_{kind}" / "time.log"
        if tl_.exists() and "Elapsed" in tl_.read_text():
            import re
            m_ = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([0-9:.]+)", tl_.read_text())
            p_ = [float(v) for v in m_.group(1).split(":")]
            cost[f"gadget_{kind}"] = dict(wall_s=sum(v * 60 ** i for i, v in enumerate(reversed(p_))))
    tl_ = OUT / "ramses_zoom" / "time.log"
    if tl_.exists() and "Elapsed" in tl_.read_text():
        import re
        m_ = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([0-9:.]+)", tl_.read_text())
        p_ = [float(v) for v in m_.group(1).split(":")]
        cost["ramses_zoom"] = dict(wall_s=sum(v * 60 ** i for i, v in enumerate(reversed(p_))))
    rec["cost"] = cost
    log("cost: " + json.dumps(cost))
    (REPO / "results" / "zoom_suite.json").write_text(json.dumps(rec, indent=1))

if MODE == "ramses_post":
    sys.path.insert(0, str(REPO / "visualizations"))
    import ramses_read as RR
    d = OUT / "ramses_zoom"
    outs = sorted(d.glob("output_*"))
    P, info = RR.read_particles(str(outs[-1]), fields=("position_x", "position_y", "position_z", "mass"))
    assert abs(info["aexp"] - 1.0) < 2e-3, info["aexp"]
    pos = onp.stack([P["position_x"], P["position_y"], P["position_z"]], 1)
    rho = cic_deposit(onp.mod(pos, BOX), P["mass"], N, BOX)
    onp.save(OUT / "ramses_zoom_cic_512.npy", rho)
    log(f"{outs[-1].name}: a = {info['aexp']:.5f}, {len(pos)} particles, positions in [{pos.min():.2f}, {pos.max():.2f}] Mpc/h, "
        f"levelmax reached {info.get('levelmax')}; ABSOLUTE {moments(rho - 1)}")
