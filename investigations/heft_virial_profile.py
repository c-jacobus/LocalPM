"""SAMPLING_RESULTS 9.76 (user, 2026-11-03: "experiment further with using HEFT with some virial boost as a function of the local potential
rather than some FoG kernel ... profile potential methods and estimate impacts on HEFT inference at the P(k) and field level").

One forward STATE per (box, theta) -- the corrected production forward of 9.74 (cb normalisation, OM_MF = 2 short-range mesh, 2LPT a = 0.1 +
12 BullFrog steps, CIC, z = 0.2, redshift space along z) -- holding the HEFT operators at the Lagrangian particles, the redshift-space
positions, the evolved potential's well depth D_R = Phi_R - Phi (grad^2 Phi = delta of the forward's own CIC density, Phi_R its Gaussian
smoothing at R = 2 / 4 / 8 cells) read at each particle, the PGD band potential, and delta_L smoothed at 3 Mpc/h. Every kernel VARIANT then
displaces particles along the LOS by u_i = sigma_i z_i (a fraction f of them), with COMMON random numbers per box (smooth profiles), deposits
the five operators there, and stores per (k shell, mu bin) the cross sums  Q_ij = sum_k w Re(F_i F_j^*) V / N^6  of the 5 channels and the
Abacus data field (channel 5), plus the L2-weighted shell sums. From these the P(k) multipoles AND the bias-marginalised field likelihood
with any piecewise-constant N(k, mu) follow exactly, on the CPU (`heft_virial_analyse.py`).

Families (sigma in Mpc/h, D in Mpc^2/h^2; cap 15):
  none        no LOS dispersion (HEFT, no FoG)
  mix         sigma fixed, fraction f                                     (the production Gaussian mixture, 9.50)
  k951        sigma = sigma_p exp(beta (p_L - 1.5)), fraction f_s        (the 9.51 kernel: stack-B / suite prior / free-chain values)
  vir_R       sigma = alpha sqrt(D_R / 3), fraction f                     (7.56 virial kick from the well depth, R = 2, 4, 8 cells)
  pow         sigma = alpha sqrt(D_4 / 3) (D_4 / 30)^((p - 1)/2), all     (a power of the depth)
  thr         sigma = alpha sqrt(max(D_4 - D0, 0) / 3), all               (only particles in wells deeper than D0: the collapsed ones)
  band        sigma = alpha sqrt(-psi_band / 3), fraction f               (the PGD band-passed potential, no displacement)
  pgdvir      PGD displacement (alpha 0.1) + band width alpha_v, f 0.7    (7.57 b)
    python heft_virial_profile.py run  W NW      (env HV_PASS=grid|theta, HV_BOXES, HV_THETA="name:Om,s8,h;...", HV_VARIANTS=name,... for pass theta)
"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as onp
MODE = sys.argv[1]; W_, NW_ = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
sys.argv = [sys.argv[0], "import"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax                                             # noqa: E402
import jax.numpy as jnp                                # noqa: E402
import cosmo3 as C3                                    # noqa: E402
from hyppm.paint import deposit_plain                  # noqa: E402
from hyppm.tracer import heft_local as HL              # noqa: E402
M = C3.M; log = M.log; t0 = time.time()
RUN = Path("/pscratch/sd/c/cjacobus/hyppm_runs/heft_virial" + os.environ.get("HV_TAG", "")); RUN.mkdir(exist_ok=True)   # 9.83: HV_TAG separates forwards (mesh, in-loop PGD)
RES, BOX, DX, LOS = M.RES, M.BOX, M.DX, 2
assert M.FWD == "split" and M.A_END != 1.0 and "camb_table_cb" in os.environ.get("C3_CAMB", ""), "9.74's forward: split, z = 0.2, CB CAMB table"
T3 = C3.Theta3(); nbody, lpt2 = M.make_split_nbody(); CH = 1048576
OMT, S8T, HT = 0.31522, 0.8079, 0.6736
kf = 2 * onp.pi / BOX; k1 = onp.fft.fftfreq(RES, 1.0 / RES) * kf; k3 = onp.fft.rfftfreq(RES, 1.0 / RES) * kf
KX, KY, KZ = onp.meshgrid(k1, k1, k3, indexing="ij"); KM = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2); MU = onp.where(KM > 0, onp.abs(KZ) / onp.where(KM > 0, KM, 1.0), 0.0)
WR = onp.full(KM.shape, 2.0); WR[..., 0] = 1.0; WR[..., -1] = 1.0
KMAX, DKF, NMU = 0.4, 2, 8
ED = kf * (0.5 + DKF * onp.arange(int((KMAX / kf - 0.5) / DKF) + 1)); NB = len(ED) - 1; KC = 0.5 * (ED[1:] + ED[:-1])
IB = onp.digitize(KM, ED) - 1; OK = (IB >= 0) & (IB < NB) & (KM > 0); IMU = onp.minimum((MU * NMU).astype(int), NMU - 1)
CELL = onp.where(OK, IB * NMU + IMU, NB * NMU); SHELL = onp.where(OK, IB, NB)
L2 = 0.5 * (3 * MU ** 2 - 1); NORM = BOX ** 3 / RES ** 6
CNT = onp.bincount(CELL.ravel(), WR.ravel(), NB * NMU + 1)[:-1].reshape(NB, NMU)
MUC = onp.array([onp.bincount(CELL.ravel(), (WR * MU ** 2).ravel(), NB * NMU + 1)[:-1]]).reshape(NB, NMU) / onp.maximum(CNT, 1e-30)   # <mu^2> per cell
CELLj, SHELLj, WRj, L2j = jnp.asarray(CELL), jnp.asarray(SHELL), jnp.asarray(WR), jnp.asarray(L2)
k2 = jnp.asarray(KM ** 2); INV = jnp.where(k2 > 0, -1.0 / jnp.where(k2 > 0, k2, 1.0), 0.0)
k2s = jnp.where(k2 > 0, k2, 1.0); FILT = jnp.where(k2 > 0, -jnp.exp(-0.35 ** 2 / k2s - k2s ** 2 / 1.6 ** 4) / k2s, 0.0)
KV = (jnp.asarray(k1)[:, None, None], jnp.asarray(k1)[None, :, None], jnp.asarray(k3)[None, None, :])
GS3 = jnp.exp(-0.5 * k2 * 3.0 ** 2)
RCELLS = (2.0, 4.0, 8.0)
from hyppm.ic import sepconv as SCV                    # noqa: E402
from hyppm.gravity import pgd as PGDM                  # noqa: E402
from hyppm.gravity.split import short_range_gsum as SGS   # noqa: E402
SPLIT = 1.8 * 4 * DX                                   # the split force's Gaussian scale (fit_kernel_potential(1.8, DX): sigma = alpha F h)
SPEC_SPLIT = SGS.fit_kernel_potential(1.8, DX)[0][0]; SPEC_BAND = PGDM.fit_kernel(DX)[0][0]


def gather(grid, pos):
    u = pos / DX; i0 = jnp.floor(u).astype(jnp.int32); f = u - i0; i0 = i0 % RES; i1 = (i0 + 1) % RES; out = 0.0
    for cx in (0, 1):
        for cy in (0, 1):
            for cz in (0, 1):
                w = (f[:, 0] if cx else 1 - f[:, 0]) * (f[:, 1] if cy else 1 - f[:, 1]) * (f[:, 2] if cz else 1 - f[:, 2])
                out = out + w * grid[(i1 if cx else i0)[:, 0], (i1 if cy else i0)[:, 1], (i1 if cz else i0)[:, 2]]
    return out


@jax.jit
def state(s, th, vfs=1.0):
    Sv, vf, tb = T3.pack(th); vf = vf * vfs          # 9.76: vfs scales the RSD velocity factor (the f test, pass "vf")
    dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * Sv, s=(RES,) * 3); p1, p2 = lpt2(dL); x, pi = nbody(p1, p2, tb); gz = tb["ini"][3]
    spos = x.at[:, LOS].add(vf * pi[:, LOS]); ops = HL.operators(dL * gz, p1.reshape((RES,) * 3 + (3,)) * gz, DX).reshape(5, -1)
    xm = jnp.mod(x, BOX); dens = deposit_plain(xm, jnp.ones((x.shape[0], 1), x.dtype), RES, BOX, worder=2, chunk_size=CH); dk = jnp.fft.rfftn(dens / jnp.mean(dens) - 1.0)
    phi = jnp.fft.irfftn(dk * INV, s=(RES,) * 3)
    D = jnp.stack([gather(jnp.fft.irfftn(dk * INV * jnp.exp(-0.5 * k2 * (r * DX) ** 2), s=(RES,) * 3) - phi, xm) for r in RCELLS])
    psik = dk * FILT; Sd = -jnp.stack([gather(jnp.fft.irfftn(1j * kj * psik, s=(RES,) * 3), xm) for kj in KV], 1)     # PGD displacement per unit alpha
    psi = jnp.fft.irfftn(psik, s=(RES,) * 3); band0 = -gather(psi, xm); band_pgd = -gather(psi, jnp.mod(xm + 0.1 * Sd, BOX))
    pL = jnp.fft.irfftn(jnp.fft.rfftn(dL * gz) * GS3, s=(RES,) * 3).reshape(-1)
    # 9.83 depth candidates: D at the force split scale (the short-range potential kernel (1 - e^{-k^2 s^2/2})/k^2, s = 1.8 x 4 dx), by FFT;
    # the same and PGD's band potential K delta through the production Gaussian-sum operators (sepconv synthesis, linear, no tape)
    Dsplit = gather(jnp.fft.irfftn(dk * INV * (jnp.exp(-0.5 * k2 * SPLIT ** 2) - 1.0), s=(RES,) * 3), xm)
    dreal = dens / jnp.mean(dens) - 1.0
    Dsplit_gs = gather(SCV.synthesize_periodic(dreal, SPEC_SPLIT, fields=("delta",))["delta"], xm)
    band_gs = gather(SCV.synthesize_periodic(dreal, SPEC_BAND, fields=("delta",))["delta"], xm)
    return dict(spos=spos, ops=ops, D=D, band0=band0, band_pgd=band_pgd, Sd=Sd, pL=pL, vf=vf, Dsplit=Dsplit, Dsplit_gs=Dsplit_gs, band_gs=band_gs)


@jax.jit
def paint_q(spos, ops, sig, frac_mask, z, Fd):
    """the five channels deposited at spos + LOS sigma z (masked), their rfft and the data's, reduced to cell sums Q (NB, NMU, 6, 6) and shell L2 sums Q2 (NB, 6, 6)."""
    pos = jnp.mod(spos.at[:, LOS].add(sig * z * frac_mask), BOX)
    G = jax.lax.map(lambda w: deposit_plain(pos, w.reshape(-1, 1), RES, BOX, worder=2, chunk_size=CH), ops)
    Fs = jnp.concatenate([jax.vmap(jnp.fft.rfftn)(G), Fd[None]]); mean = jnp.mean(G, axis=(1, 2, 3))
    Q, Q2 = [], []
    for i in range(6):
        for j in range(i, 6):
            P = (Fs[i] * jnp.conj(Fs[j])).real * WRj * NORM
            Q.append(jax.ops.segment_sum(P.ravel(), CELLj.ravel(), NB * NMU + 1)[:-1]); Q2.append(jax.ops.segment_sum((P * L2j).ravel(), SHELLj.ravel(), NB + 1)[:-1])
    return jnp.stack(Q), jnp.stack(Q2), mean


IU = [(i, j) for i in range(6) for j in range(i, 6)]


def unpack(Qp, shape):
    out = onp.zeros(shape + (6, 6))
    for n, (i, j) in enumerate(IU):
        out[..., i, j] = Qp[n].reshape(shape); out[..., j, i] = Qp[n].reshape(shape)
    return out


def variants():
    V = {"none": ("none",)}
    for sg in (6.0, 8.0, 10.0, 12.0):
        for f in (0.2, 0.3):
            V[f"mix_s{sg:g}_f{f:g}"] = ("mix", sg, f)
    V["k951_stackB"] = ("k951", 5.0, 0.75, 0.5); V["k951_suite"] = ("k951", 3.67, 1.355, 0.558); V["k951_free"] = ("k951", 2.6, 1.88, 0.56)
    for ir, r in enumerate(RCELLS):
        for a in (0.4, 0.6, 0.8, 1.0):
            for f in (0.7, 1.0):
                V[f"vir_R{r:g}_a{a:g}_f{f:g}"] = ("vir", ir, a, f)
    for p in (0.5, 1.5):
        for a in (0.4, 0.6, 0.8, 1.0):
            V[f"pow_p{p:g}_a{a:g}"] = ("pow", p, a)
    for d0 in (10.0, 30.0, 60.0):
        for a in (0.6, 0.8, 1.0):
            V[f"thr_d{d0:g}_a{a:g}"] = ("thr", d0, a)
    for a in (0.6, 0.8, 1.0, 1.2):
        for f in (0.7, 1.0):
            V[f"band_a{a:g}_f{f:g}"] = ("band", a, f)
    for a in (0.8, 1.0, 1.2):
        V[f"pgdvir_a{a:g}"] = ("pgdvir", a)
    if os.environ.get("HV_EXTRA") == "1":               # 9.83 best-practice pass: alpha grids wide enough to profile alpha continuously in every family
        for d0 in (30.0, 45.0):
            for a in (0.7, 0.9, 1.0):
                V[f"thr2_d{d0:g}_a{a:g}"] = ("thr2", d0, a)
        for d0 in (60.0, 90.0, 130.0):
            for a in (0.45, 0.6, 0.75, 0.9):
                V[f"thr_d{d0:g}_a{a:g}"] = ("thr", d0, a)
        for d0 in (15.0, 30.0, 50.0):
            V[f"thrb_d{d0:g}_a1.05"] = ("thrb", d0, 1.05)
    if os.environ.get("HV_BEXT") == "1":               # 9.83: the band threshold's alpha beyond the first grid's edge (its CV pick was alpha 1.05 = the edge)
        for d0 in (15.0, 30.0, 50.0):
            for a in (1.2, 1.35, 1.5):
                V[f"thrb_d{d0:g}_a{a:g}"] = ("thrb", d0, a)
    if os.environ.get("HV_NORM") == "1":
        for d0 in (10.0, 20.0, 35.0):
            for a in (0.6, 0.75, 0.9, 1.05, 1.2):
                V[f"thrbn_d{d0:g}_a{a:g}"] = ("thrbn", d0, a)
    if os.environ.get("HV_D0S"):                       # 9.83: threshold grids on the new depths, D0 lists from the probe's percentiles
        for fam, key in (("thrs", "HV_D0S"), ("thrb", "HV_D0B")):
            for d0 in [float(q) for q in os.environ[key].split(",")]:
                for a in (0.45, 0.6, 0.75, 0.9):
                    V[f"{fam}_d{d0:g}_a{a:g}"] = (fam, d0, a)
    if os.environ.get("HV_PASS") == "refine" or os.environ.get("HV_ALLV") == "1":   # 9.76 second grid around the first pass's optimum (threshold at the grid edge)
        for d0 in (45.0, 60.0, 90.0, 130.0):
            for a in (0.45, 0.6, 0.75):
                V[f"thr_d{d0:g}_a{a:g}"] = ("thr", d0, a)
        for d0 in (15.0, 30.0, 45.0):
            for a in (0.6, 0.8):
                V[f"thr2_d{d0:g}_a{a:g}"] = ("thr2", d0, a)
        for a in (0.5, 0.7):
            V[f"vir_R2_a{a:g}_f1"] = ("vir", 0, a, 1.0)
        for a in (0.7, 0.9):
            V[f"band_a{a:g}_f1"] = ("band", a, 1.0)
        if os.environ.get("HV_PASS") == "refine":
            base = set(variants_first())
            V = {k: v for k, v in V.items() if k not in base}
    return V


def variants_first():
    e = os.environ.get("HV_PASS"); os.environ["HV_PASS"] = "grid"; a = os.environ.pop("HV_ALLV", None)
    try:
        return variants()
    finally:
        os.environ["HV_PASS"] = e if e is not None else ""
        if a is not None:
            os.environ["HV_ALLV"] = a


def sigma_of(v, St):
    """(sigma per particle, fraction, positions) for a variant."""
    fam = v[0]; cap = 15.0
    if fam == "none":
        return jnp.zeros_like(St["pL"]), 1.0, St["spos"]
    if fam == "mix":
        return jnp.full_like(St["pL"], v[1]), v[2], St["spos"]
    if fam == "k951":
        return jnp.minimum(v[1] * jnp.exp(v[2] * (St["pL"] - 1.5)), cap), v[3], St["spos"]
    if fam == "vir":
        return jnp.minimum(v[2] * jnp.sqrt(jnp.maximum(St["D"][v[1]], 0.0) / 3.0), cap), v[3], St["spos"]
    if fam == "pow":
        d = jnp.maximum(St["D"][1], 0.0); return jnp.minimum(v[2] * jnp.sqrt(d / 3.0) * (d / 30.0 + 1e-12) ** ((v[1] - 1.0) / 2.0), cap), 1.0, St["spos"]
    if fam == "thr":
        return jnp.minimum(v[2] * jnp.sqrt(jnp.maximum(St["D"][1] - v[1], 0.0) / 3.0), cap), 1.0, St["spos"]
    if fam == "thrbn":                                # 9.83: AMPLITUDE-NORMALISED band depth -- divided by its own particle mean of the positive part (x 10), so the
        d = St["band_gs"]; d = d * (10.0 / jnp.mean(jnp.maximum(d, 0.0))); w_ = 0.05 * v[1]   # width follows the potential's SHAPE, not sigma_8
        return jnp.minimum(v[2] * jnp.sqrt(w_ * jax.nn.softplus((d - v[1]) / w_) / 3.0), cap), 1.0, St["spos"]
    if fam in ("thrs", "thrb"):                       # 9.83: smooth threshold (softplus width 5% of D0) on D_split (Gaussian-sum) / PGD band potential (Gaussian-sum)
        d = St["Dsplit_gs"] if fam == "thrs" else St["band_gs"]; w_ = 0.05 * v[1]
        return jnp.minimum(v[2] * jnp.sqrt(w_ * jax.nn.softplus((d - v[1]) / w_) / 3.0), cap), 1.0, St["spos"]
    if fam == "thr2":
        return jnp.minimum(v[2] * jnp.sqrt(jnp.maximum(St["D"][0] - v[1], 0.0) / 3.0), cap), 1.0, St["spos"]
    if fam == "band":
        return jnp.minimum(v[1] * jnp.sqrt(jnp.maximum(St["band0"], 0.0) / 3.0), cap), v[2], St["spos"]
    if fam == "pgdvir":
        return jnp.minimum(v[1] * jnp.sqrt(jnp.maximum(St["band_pgd"], 0.0) / 3.0), 10.0), 0.7, St["spos"] + 0.1 * St["Sd"]
    raise ValueError(fam)


if MODE == "run":
    PASS = os.environ.get("HV_PASS", "grid"); BX = os.environ.get("HV_BOXES", "3000,3001,3002,3003,3004,3005,3007,3009,3011,3012,3013,3014").split(",")
    TH = {"truth": (OMT, S8T, HT)}
    if PASS in ("theta", "theta2", "theta3", "real"):
        for it_ in [v for v in os.environ["HV_THETA"].split(";") if v]:
            nk, v_ = it_.split(":"); TH[nk] = tuple(float(q) for q in v_.split(","))
    if PASS == "vf":                                  # the truth theta with the RSD velocity factor scaled: names vf<scale>
        for v_ in os.environ["HV_VFS"].split(","):
            TH[f"vf{v_}"] = (OMT, S8T, HT)
        os.environ["HV_ALLV"] = "1"; VA = None
    VA = variants()
    if PASS in ("theta", "theta2", "theta3", "vf", "real"):
        os.environ["HV_ALLV"] = "1"; VA = variants(); VA = {k: VA[k] for k in os.environ["HV_VARIANTS"].split(",")}
    log(f"[hv] pass {PASS}: worker {W_}/{NW_}, {len(BX)} boxes, {len(TH)} theta, {len(VA)} variants; MF {os.environ.get('OM_MF')}; table {os.environ['C3_CAMB']}")
    jobs = [(nk, ph) for nk in TH for ph in BX][W_::NW_]
    for nk, ph in jobs:
        fo = RUN / f"{PASS}_{nk}_ph{ph}.npz"
        if fo.exists():
            continue
        Om, s8, h = TH[nk]; wm = Om * h * h; th = onp.array([wm, float(T3.lnA_at_sigma8(Om, s8, h)), h])
        z_ = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/data_ph{ph}_cbmf2.npz"); s = jnp.asarray(z_["s"].astype(onp.float64))
        T = (onp.load(Path("/pscratch/sd/c/cjacobus/hyppm_runs/heft_virial") / f"realT_ph{ph}.npz")["T_real"] if PASS == "real" else onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val/ph{ph}.npz")["T_sat"]).astype(onp.float64)
        Fd = jnp.asarray(onp.fft.rfftn(T / T.mean() - 1.0))          # pass "real": the same galaxies in REAL space, and the model with no RSD (vfs 0)
        t1 = time.time(); St = state(s, jnp.asarray(th), 0.0 if PASS == "real" else (float(nk[2:]) if nk.startswith("vf") else 1.0)); jax.block_until_ready(St["ops"])
        if nk == "truth" and PASS == "grid":
            d1 = St["D"][1]; log(f"[hv] ABSOLUTE ph{ph}: sigma_8 {float(T3.jit_s8(jnp.asarray(th))):.4f}; depth D_4 at particles: mean {float(jnp.mean(d1)):.2f}, frac > 0 {float(jnp.mean(d1 > 0)):.3f}, "
                f"p50 / p90 / p99 of positive {onp.round(onp.percentile(onp.asarray(d1[d1 > 0][::97]), [50, 90, 99]), 2)} Mpc^2; implied sigma at alpha 0.6, p99: {0.6 * onp.sqrt(onp.percentile(onp.asarray(d1[d1 > 0][::97]), 99) / 3):.2f} Mpc/h")
        key = jax.random.PRNGKey(int(ph)); k1_, k2_ = jax.random.split(key); n = St["pL"].shape[0]
        zz = jax.random.normal(k1_, (n,), jnp.float64); uu = jax.random.uniform(k2_, (n,), jnp.float64)
        out = dict(theta=onp.array([Om, s8, h]), names=onp.array(list(VA.keys())))
        Qs, Q2s, ms = [], [], []
        for vn, v in VA.items():
            sig, fr, sp = sigma_of(v, St); Q, Q2, mean = paint_q(sp, St["ops"], sig, (uu < fr).astype(jnp.float64), zz, Fd)
            Qs.append(onp.asarray(Q)); Q2s.append(onp.asarray(Q2)); ms.append(onp.asarray(mean))
        out["Q"], out["Q2"], out["m"] = onp.array(Qs), onp.array(Q2s), onp.array(ms)
        onp.savez(str(fo) + ".tmp.npz", **out); os.replace(str(fo) + ".tmp.npz", fo)
        log(f"[hv] {nk} ph{ph}: state {time.time() - t1:.0f}s incl. {len(VA)} variants ({time.time() - t0:.0f}s total)")
        del St
    meta = RUN / "meta.npz"
    if not meta.exists():
        onp.savez(meta, ED=ED, KC=KC, CNT=CNT, MUC=MUC, NMU=NMU, IU=onp.array(IU))
    log(f"[hv] worker {W_} done ({time.time() - t0:.0f}s)")
