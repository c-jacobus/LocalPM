"""Per-tier cost of the zoom-capable N-body codes (Gadget-4 TreePM, RAMSES AMR) for the 10 Gpc/h light-cone panel of
code-comp/codes_Tk_rk_matched_times_combined (user, 2026-11-25: "For the 10 Gpc lightcones, measure uniform-512 and nested for the
zoom-capable codes"). A nested run of the onion (DIFFPM_DESIGN.md sec 20: 256 -> 512 -> 1024 -> 2048 per Gpc/h, 2.6e10 particles) does not
fit our CPU allocation; its cost is the sum over tiers of (particles of the tier) x (the code's measured cost per particle AT THAT TIER'S
RESOLUTION). This script makes the self-similar uniform boxes that measure the latter: 256^3 particles in a box of 256 / RES Gpc/h for
RES = 256 / 512 / 1024 / 2048 per Gpc/h (1000 / 500 / 250 / 125 Mpc/h), Gaussian ICs from the run's CAMB table, 2LPT at a = 0.1 (the
model's own convention, zoom_suite.lpt_state), Gadget-4 softening dx / 25, RAMSES levelmin 8 / levelmax 11 (3 refinement levels, as the
measured 512^3 uniform run's 9 / 12).

    python tier_cost_ics.py gate             -> results/gate_tier_cost_ics.json (our 2LPT psi_2 vs Quijote's own, on its psi_1)
    python tier_cost_ics.py make RES [SEED]  -> /pscratch/.../zoom_suite/tiercost/{gadget,ramses}_res<RES>/
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/zoom_suite/tiercost")
A_INI, N = 0.1, 256
OM, OL, OB, H = 0.3175, 0.6825, 0.049, 0.6711
log = lambda *a: print("[tierics]", *a, flush=True)


def kvec(n, d):
    k = 2 * onp.pi * onp.fft.fftfreq(n, d)
    return k[:, None, None], k[None, :, None], (2 * onp.pi * onp.fft.rfftfreq(n, d))[None, None, :]


def lpt_from_delta(dk, n, d):
    """delta_k (rfftn, unit growth) -> (psi_1, psi_2) on the lattice, x = q + D psi_1 + D2 psi_2 with D2 = D2plus (~ -3/7 D^2):
    psi_1 = -grad phi_1, lap phi_1 = delta; psi_2 = +grad phi_2, lap phi_2 = sum_{i<j} (phi_ii phi_jj - phi_ij^2) (bare)."""
    kx, ky, kz = kvec(n, d)
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[0, 0, 0] = 1.0
    phi = -dk / k2                                          # lap phi = delta
    ks = (kx, ky, kz)
    psi1 = onp.stack([onp.fft.irfftn(-1j * ks[a] * phi, s=(n,) * 3) for a in range(3)], -1)
    hh = {}
    for a in range(3):
        for b in range(a, 3):
            hh[a, b] = onp.fft.irfftn(-ks[a] * ks[b] * phi, s=(n,) * 3)
    src = (hh[0, 0] * hh[1, 1] - hh[0, 1] ** 2) + (hh[0, 0] * hh[2, 2] - hh[0, 2] ** 2) + (hh[1, 1] * hh[2, 2] - hh[1, 2] ** 2)
    del hh
    phi2 = -onp.fft.rfftn(src) / k2
    phi2[0, 0, 0] = 0.0
    psi2 = onp.stack([onp.fft.irfftn(1j * ks[a] * phi2, s=(n,) * 3) for a in range(3)], -1)
    return psi1, psi2


def lpt_state(p1, p2, q, a):
    from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL
    c = Cosmology(QUIJOTE_FIDUCIAL)
    aa = onp.array([a])
    D, D2, dD, dD2, E = (float(onp.asarray(f(aa))[0]) for f in (c.Dplus, c.D2plus, c.Dplusda, c.D2plusda, c.E))
    return q + D * p1 + D2 * p2, a * a * E * 100.0 * (dD * p1 + dD2 * p2)


MODE = sys.argv[1]
os.environ.setdefault("JAX_PLATFORMS", "cpu")

if MODE == "gate":
    QJ = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
    p1 = onp.load(QJ / "quijote_realphase_wholebox_compare" / "gp_grid_512.npy").astype(onp.float64)
    p2q = onp.load(QJ / "gravity_split_quijote" / "psi2_grid_512.npy").astype(onp.float64)
    n, d = 512, 1000.0 / 512
    kx, ky, kz = kvec(n, d)
    dk = -sum(1j * k_ * onp.fft.rfftn(p1[..., a]) for a, k_ in enumerate((kx, ky, kz)))     # delta = -div psi_1 (spectral)
    q1, q2 = lpt_from_delta(dk, n, d)
    rel = lambda u, v: float(onp.sqrt(((u - v) ** 2).sum() / (v ** 2).sum()))
    rec = dict(psi1_rel=rel(q1, p1), psi2_rel=rel(q2, p2q), psi2_amp_ratio=float(onp.sqrt((q2 ** 2).sum() / (p2q ** 2).sum())),
               psi2_corr=float((q2 * p2q).sum() / onp.sqrt((q2 ** 2).sum() * (p2q ** 2).sum())), rms_psi1=float(onp.sqrt((p1 ** 2).sum(-1).mean())),
               rms_psi2=float(onp.sqrt((p2q ** 2).sum(-1).mean())))
    log(json.dumps(rec))
    (REPO / "results" / "gate_tier_cost_ics.json").write_text(json.dumps(rec, indent=1))
    sys.exit()

if MODE == "make":
    import h5py
    RES = int(sys.argv[2]); SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 20261125
    BOX = N * 1000.0 / RES
    d = BOX / N
    tab = onp.load(REPO / "diffpm" / "data" / "pk_quijote_fiducial_camb_cb.npz")
    kx, ky, kz = kvec(N, d)
    kk = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    P = onp.exp(onp.interp(onp.log(onp.maximum(kk, 1e-8)), onp.log(tab["k"]), onp.log(tab["P"])))
    P[0, 0, 0] = 0.0
    w = onp.random.default_rng(SEED).standard_normal((N,) * 3)
    dk = onp.fft.rfftn(w) * onp.sqrt(P / d ** 3)
    delta = onp.fft.irfftn(dk, s=(N,) * 3)
    # ABSOLUTE checks (CLAUDE.md READ FIRST): the field's sigma at the cell scale and sigma_8 against the table's own band-limited values
    wt = onp.full(kk.shape, 2.0); wt[..., 0] = 1.0; wt[..., -1] = 1.0
    x = kk * 8.0
    W8 = onp.where(x > 1e-6, 3 * (onp.sin(x) - x * onp.cos(x)) / onp.maximum(x, 1e-6) ** 3, 1.0)
    s8_field = float(onp.sqrt((wt * abs(dk) ** 2 * W8 ** 2).sum()) / N ** 3)
    s8_band = float(onp.sqrt((wt * P * W8 ** 2).sum() / BOX ** 3))
    sig_exp = float(onp.sqrt((wt * P).sum() / BOX ** 3))
    log(f"res {RES}: box {BOX:.1f} Mpc/h, dx {d:.4f}; ABSOLUTE unit growth: sigma(delta) {delta.std():.4f} (expected {sig_exp:.4f}), sigma_8 field "
        f"{s8_field:.4f} vs table band-limited {s8_band:.4f} (cosmology 0.834)")
    assert abs(delta.std() / sig_exp - 1) < 0.05 and abs(s8_field / s8_band - 1) < 0.1
    p1, p2 = lpt_from_delta(dk, N, d)
    ax = onp.arange(N) * d
    q = onp.stack(onp.meshgrid(ax, ax, ax, indexing="ij"), -1)
    xf, vf = lpt_state(p1.reshape(-1, 3), p2.reshape(-1, 3), q.reshape(-1, 3), A_INI)
    disp = float(onp.sqrt(((xf - q.reshape(-1, 3)) ** 2).sum(1).mean()))
    log(f"res {RES}: ABSOLUTE at a = {A_INI}: rms 2LPT displacement {disp:.3f} Mpc/h ({disp / d:.3f} cells), rms velocity {onp.sqrt((vf ** 2).sum(1).mean()):.1f} km/s")
    rhoc = 27.7536627
    m = OM * rhoc * d ** 3
    pos = onp.mod(xf, BOX); vel = vf / onp.sqrt(A_INI)
    g = OUT / f"gadget_res{RES}"
    (g / "output").mkdir(parents=True, exist_ok=True)
    with h5py.File(g / "ics.hdf5", "w") as f:
        h = f.create_group("Header")
        npart = onp.array([0, len(pos)], onp.uint64)
        for k_, v_ in dict(NumPart_ThisFile=npart, NumPart_Total=npart, NumPart_Total_HighWord=onp.zeros(2, onp.uint32), MassTable=onp.zeros(2),
                           Time=A_INI, Redshift=1 / A_INI - 1, BoxSize=BOX, NumFilesPerSnapshot=onp.int32(1), Omega0=OM, OmegaLambda=OL,
                           OmegaBaryon=OB, HubbleParam=H).items():
            h.attrs[k_] = v_
        gp = f.create_group("PartType1")
        gp["Coordinates"] = pos; gp["Velocities"] = vel; gp["Masses"] = onp.full(len(pos), m)
        gp["ParticleIDs"] = onp.arange(1, len(pos) + 1, dtype=onp.uint32)
    tpl = open("/pscratch/sd/c/cjacobus/ext_codes/refruns/gadget4_param.txt.template").read()
    (g / "outputs.txt").write_text("1.0\n")
    for a_, b_ in (("@ICFILE@", str(g / "ics")), ("@OUTDIR@", str(g / "output")), ("@OUTLIST@", str(g / "outputs.txt")), ("@BOX@", repr(BOX)),
                   ("@SOFT@", repr(d / 25.0)), ("@AINI@", repr(A_INI))):
        tpl = tpl.replace(a_, b_)
    (g / "param.txt").write_text(tpl)
    sys.path.insert(0, str(REPO / "investigations"))
    import ref_hydro_ics as RH
    r = OUT / f"ramses_res{RES}"
    (r / "ics").mkdir(parents=True, exist_ok=True)
    arr = onp.empty((len(pos), 7))
    arr[:, :3] = pos / BOX - 0.5
    arr[:, 3:6] = vf * A_INI / (100.0 * BOX)
    arr[:, 6] = 1.0 / len(pos)
    onp.savetxt(r / "ics" / "ic_part", arr, fmt="%.10e")
    LEV, LMAX = 8, 11
    hdr = (2 ** LEV,) * 3 + (BOX / 2 ** LEV / H, 0.0, 0.0, 0.0, A_INI, OM, OL, 100 * H)
    z = onp.zeros((2 ** LEV,) * 3, onp.float32)
    for nm in ("ic_velcx", "ic_velcy", "ic_velcz", "ic_deltab"):
        RH._write_grafic(str(r / "ics" / nm), z, hdr)
    nl = LMAX - LEV + 1
    nml = f"""! RAMSES uniform DM box for the per-tier cost (tier_cost_ics.py): 256^3 particles, {BOX:.1f} Mpc/h, levels {LEV}-{LMAX}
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
initfile(1)='ics'
/
&AMR_PARAMS
levelmin={LEV}
levelmax={LMAX}
ngridmax=1000000
npartmax=2000000
nexpand=1
/
&REFINE_PARAMS
m_refine={",".join(["8."] * nl)}
mass_sph={1.0 / len(pos):.10e}
x_refine={",".join(["0.5"] * nl)}
y_refine={",".join(["0.5"] * nl)}
z_refine={",".join(["0.5"] * nl)}
r_refine={",".join(["10."] * nl)}
exp_refine={",".join(["10."] * nl)}
interpol_var=1
interpol_type=0
/
&POISSON_PARAMS
/
"""
    (r / "run.nml").write_text(nml)       # initfile RELATIVE (run from this directory): RAMSES' initfile is character(80), and ascii
                                          # reading needs npartmax > 1e6 on the reading rank
    json.dump(dict(res=RES, box=BOX, n=N, seed=SEED, sigma_delta=float(delta.std()), sigma_expected=sig_exp, sigma8_field=s8_field,
                   sigma8_band=s8_band, rms_disp_mpc=disp), open(OUT / f"ics_res{RES}.json", "w"), indent=1)
    log(f"res {RES}: wrote {g} and {r}")
