"""SAMPLING_RESULTS 9.116 (user, 2026-11-12: "establish, using the Potential-boosted HEFT galaxies, how well-resolved our forward model has to be in
time and space compared to abacus in the likelihood up to k=0.3 and 0.4 ... matched ICs at 128^3, 256^3, 512^3 per Gpc at 2,4,8 forward steps ...
show in T(k) and r(k)").

One configuration per process (omega_hmc_open fixes its grid at import): OM_RES = OM_NC = N particles (and 1x mesh) per 500 Mpc/h box = 2N per Gpc,
OM_NP steps (2LPT at a = 0.1, the production periodic split forward, no PGD), potential-width HEFT (cosmo3_gal_env.sh heft: D0 60, alpha 0.6) with the
depth's smoothing radius meant to be held PHYSICAL at 7.8 Mpc/h -- BUT the queues of 2026-11-12/13 passed OM_VIR_RCELLS = 4 x 256 / N, which is
INVERTED (8 cells = 31 Mpc/h at N = 128, 16 cells = 125 Mpc/h at N = 64; correct only at N = 256). Every N < 256 record made before 2026-11-17 carries that
error (rcells is stored in each npz). Since 2026-11-17: pass OM_VIR_R_MPC=7.8125 (omega_hmc_open, physical on every grid) and OM_HEFT_RS in Mpc/h. Matched ICs: each Abacus box's own whitened phases
(256^3) cut to N by exact Fourier truncation, white-noise amplitude x (N / 256)^1.5 (checked: the linear delta_L shell power is recorded per config
and must agree across grids). The Abacus fields (galaxies, matter) are brought to N the same way (x (N / 256)^3, Nyquist planes zeroed) and RE-WINDOWED to the
model's mesh (/ CIC window of 256^3, x CIC window of N^3: as if painted on the model's own mesh, minus that mesh's extra aliasing), so model and data
share one assignment window; k <= 0.4 lies inside every grid's Nyquist (0.402 at N = 64).
Per box, at the truth theta:
  galaxies (redshift space): the free HEFT coefficients (c_1 held at 1) fitted to the Abacus galaxies on k <= KFIT (0.3 and 0.4 separately; wide
    prior sd 2/2/2/5; white weights, then the post-fit shell noise, as galprep), model = held part + x . channels; shell P_model, P_data, P_cross,
    P_resid on width-2k_f shells to k 0.4;
  matter (real space, ph3001 only: the Abacus subsample prep): forward CIC matter vs Abacus matter, no fitting.
    OM_RES=N OM_NC=N OM_NP=n OM_VIR_R_MPC=7.8125 [OM_HEFT_RS=1.2433] python heft_res_convergence.py boxes...   -> $R/heft_resconv/conf_N{N}_np{n}.npz
"""
import os, sys, time
from pathlib import Path
import numpy as onp
sys.argv = [sys.argv[0], "import"] + sys.argv[1:]
BOXES = sys.argv[2:] or ["3000", "3001", "3002", "3003"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax, jax.numpy as jnp                           # noqa: E402
import cosmo3 as C3                                    # noqa: E402
M = C3.M; log = M.log; RR = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); OUTD = Path(os.environ.get("RC_OUT", RR / "heft_resconv")); OUTD.mkdir(exist_ok=True)
N, BOX, NP = M.RES, M.BOX, M.SPLIT_NP; NH = 256; t0 = time.time(); MF = int(os.environ.get("OM_MF", 1)); SFX = os.environ.get("RC_TAG", "") + (f"_mf{MF}" if MF > 1 else "") + (f"_pgd{os.environ['OM_PGDL']}" if os.environ.get("OM_PGDL") else "")
assert M.FWD == "split" and M.NC == N, "periodic split forward on the whole box"
T3 = C3.Theta3(); nbody, lpt2 = M.make_split_nbody(); M.make_model(M.pack(M.OM_TRUE)); GCH, SPF = M.GALAXY_CH, M.SPLIT_FIXED
km = M.kgrid(); kf = 2 * onp.pi / BOX; W = onp.full(km.shape[-1], 2.0); W[0] = 1.0; W[-1] = 1.0; W = onp.broadcast_to(W, km.shape); NORM = BOX ** 3 / N ** 6
e = kf * onp.arange(0.5, 0.4 / kf + 0.5 + 1e-9, 2); e = e[e <= 0.4 + 1e-12]; KC = 0.5 * (e[:-1] + e[1:]); NB = len(KC)
lab = onp.full(km.shape, -1)
for i, (a, b) in enumerate(zip(e[:-1], e[1:])):
    lab[(km >= a) & (km < b)] = i
seg = onp.where(lab >= 0, lab, NB).ravel(); WS = onp.bincount(seg, W.ravel(), NB + 1)[:NB]
shell = lambda X: onp.bincount(seg, (W * X).ravel(), NB + 1)[:NB] / WS * NORM
k3_ = 2 * onp.pi * onp.fft.rfftfreq(N, BOX / N); MU = onp.where(km > 0, onp.abs(k3_)[None, None, :] / onp.where(km > 0, km, 1.0), 0.0)   # LOS = axis 2
NMU = int(os.environ.get("RC_NMU", 2)); MUE = onp.linspace(0.0, 1.0, NMU + 1); MUE[-1] = 1.0 + 1e-9                               # 9.118: mu bins (default 2: < 0.5 / >= 0.5)
SEGMU = [onp.where((lab >= 0) & (MU >= a) & (MU < b), lab, NB).ravel() for a, b in zip(MUE[:-1], MUE[1:])]
WSMU = [onp.bincount(sg, W.ravel(), NB + 1)[:NB] for sg in SEGMU]
shell_mu = lambda X, j: onp.bincount(SEGMU[j], (W * X).ravel(), NB + 1)[:NB] / onp.maximum(WSMU[j], 1e-30) * NORM
FREE = onp.asarray(M.BM_FREE); KF = len(FREE); BMU = onp.asarray(M.BM_MU)[FREE]; BSDW = onp.r_[[2.0, 2.0, 2.0, 5.0], [5.0] * max(KF - 4, 0)][:KF]   # extra HEFT channels (OM_HEFT_EXTRA): wide sd 5
FEXTRA = [v for v in os.environ.get("RC_FEXTRA", "").split(",") if v]   # 9.116 add-on: Fourier counterterms on the held (matter) channel: k2m = (k/0.3)^2 fix, k4m = (k/0.3)^4 fix


def trunc(Fh, scale):
    """rfft of an NH^3 field -> the rfft of its exact Fourier truncation to N^3 (x scale), Nyquist planes zeroed."""
    h = N // 2; idx = onp.r_[0:h, NH - h + 1:NH] if N < NH else onp.r_[0:h, h + 1:NH]
    out = onp.zeros((N, N, h + 1), complex); dst = onp.r_[0:h, h + 1:N]
    out[onp.ix_(dst, dst, onp.arange(h))] = Fh[onp.ix_(idx, idx, onp.arange(h))]
    return out * scale


def cic_window(n):
    """CIC assignment window on an n^3 rfft grid of this box (product of sinc^2 per axis)."""
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, BOX / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, BOX / n); h = BOX / n / 2
    sc = lambda k: onp.sinc(k * h / onp.pi) ** 2
    return sc(k1)[:, None, None] * sc(k1)[None, :, None] * sc(k3)[None, None, :]


WH, WN = cic_window(NH), cic_window(N)
rewin = lambda Fh: trunc(Fh / WH, (N / NH) ** 3) * WN       # an Abacus field painted on the model's own N^3 mesh (CIC), without the extra aliasing


def fit(Gk, dk, kfit):
    wN = onp.where((lab >= 0) & (km <= kfit), W, 0.0)
    for _ in range(2):
        A = onp.array([[float((wN * (Gk[i].conj() * Gk[j]).real).sum()) for j in range(len(Gk))] for i in range(len(Gk))])
        b = onp.array([float((wN * (Gk[i].conj() * dk).real).sum()) for i in range(len(Gk))])
        nx = len(Gk); sd_ = onp.r_[BSDW, [5.0] * (nx - KF)]; mu_ = onp.r_[BMU, [0.0] * (nx - KF)]
        x = onp.linalg.solve(A + onp.diag(1 / sd_ ** 2), b + mu_ / sd_ ** 2); rk = dk - onp.tensordot(x, Gk, 1)
        Ns = shell(abs(rk) ** 2); wN = onp.where((lab >= 0) & (km <= kfit), W * NORM / Ns[onp.maximum(lab, 0)], 0.0)
    return x


th0 = T3.theta_of(M.OM_TRUE); Sv, vf, tb = T3.pack(jnp.asarray(th0)); out = dict(k=KC, mu_edges=MUE, N=N, NP=NP, MF=MF, rcells=M.VIR_RCELLS, r_mpc=float(M.VIR_RCELLS * M.DX), heft_rs=float(M.HEFT_RS) if M.HEFT_RS else 2.0 * M.DX / onp.pi, boxes=onp.array(BOXES, dtype="U8"))
if os.environ.get("RC_TIME") == "1":                   # cycle time: one warm galaxy forward and one backward (VJP w.r.t. the phases), alone on the GPU
    import json
    sh = onp.load(RR / "cosmo3_dm/s_ph3001_cb.npz")["s"]; s = jnp.asarray(onp.fft.irfftn(trunc(onp.fft.rfftn(sh), (N / NH) ** 1.5), s=(N,) * 3))
    fwd = lambda s_: GCH(s_, Sv, vf, tb)
    def tm(f, reps=3):
        jax.block_until_ready(f()); ts = []
        for _ in range(reps):
            a = time.time(); jax.block_until_ready(f()); ts.append(time.time() - a)
        return float(onp.median(ts))
    tf = tm(lambda: fwd(s)); y, vjp = jax.vjp(fwd, s); ct = jax.tree_util.tree_map(lambda a: jnp.ones_like(a) * 1e-3, y)
    vj = jax.jit(lambda c: vjp(c)); tb_ = tm(lambda: vj(ct)); tv = tm(lambda: jax.vjp(fwd, s)[1](ct))
    rec = dict(N=N, per_gpc=2 * N, NP=NP, MF=MF, fwd_s=tf, bwd_s=tb_, fwd_plus_bwd_s=tv, peak_gib=float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", float("nan"))) / 2 ** 30, reversible=os.environ.get("OM_REVERSIBLE", "0"))
    log(f"[resconv-time] {2 * N}/Gpc x{MF} mesh, {NP} steps: forward {tf:.3f} s, backward {tb_:.3f} s, forward + backward {tv:.3f} s, peak {rec['peak_gib']:.1f} GiB")
    json.dump(rec, open(OUTD / f"time_N{N}_np{NP}{SFX}.json", "w")); sys.exit(0)
log(f"[resconv] N {N} ({2 * N}^3 per Gpc, dx {BOX / N:.2f} Mpc/h, force mesh x{MF}{', in-loop PGD ' + os.environ['OM_PGDL'] + ' g ' + os.environ.get('OM_PGDL_A', '0.6') + ' from step ' + os.environ.get('OM_PGDL_K', '6') if os.environ.get('OM_PGDL') else ''}), {NP} steps, depth radius {M.VIR_RCELLS:g} cells = {M.VIR_RCELLS * BOX / N:.2f} Mpc/h, D0 {M.VIR_D0:g}, HEFT operator smoothing {(M.HEFT_RS or 2.0 * M.DX / onp.pi):.3f} Mpc/h; boxes {BOXES}  ({time.time() - t0:.0f}s)")
for B in BOXES:
    sh = onp.load(RR / f"cosmo3_dm/s_ph{B}_cb.npz")["s"]; s = jnp.asarray(onp.fft.irfftn(trunc(onp.fft.rfftn(sh), (N / NH) ** 1.5), s=(N,) * 3))
    dLk = onp.fft.rfftn(onp.asarray(jnp.fft.irfftn(jnp.fft.rfftn(s) * Sv, s=(N,) * 3))); out[f"PL_{B}"] = shell(abs(dLk) ** 2)    # linear field check
    f_ = RR / f"abacus_heft_fixed_a1.0177/data_ph{B}_sat_camb.npz"; gd = onp.load(f_ if f_.exists() else RR / f"cosmo3_dm/galdata_sat_ph{B}.npz")["data"]
    Fd = rewin(onp.fft.rfftn(gd - 1.0)); dN = 1.0 + onp.fft.irfftn(Fd, s=(N,) * 3)
    G = GCH(s, Sv, vf, tb); Gf, dd = SPF(G, jnp.asarray(dN)); Gk = onp.fft.rfftn(onp.asarray(Gf), axes=(1, 2, 3)); dk = onp.fft.rfftn(onp.asarray(dd)); fix = Fd - dk
    if FEXTRA:
        Gk = onp.concatenate([Gk] + [((km / 0.3) ** {"k2m": 2, "k4m": 4}[e] * fix)[None] for e in FEXTRA], 0)
    for kfit in (0.3, 0.4):
        x = fit(Gk, dk, kfit); mk = fix + onp.tensordot(x, Gk, 1); tag = f"{B}_k{kfit:g}"
        if os.environ.get("RC_SAVEFIELD") == B and kfit == 0.4:   # 9.118 field-level figure: the fitted model galaxy field and the data, this grid
            onp.savez(OUTD / f"field{SFX}_ph{B}.npz", model=onp.fft.irfftn(mk, s=(N,) * 3).astype(onp.float32), data=onp.fft.irfftn(Fd, s=(N,) * 3).astype(onp.float32), x=x)
        out[f"gPm_{tag}"], out[f"gPd_{tag}"], out[f"gPx_{tag}"], out[f"gPr_{tag}"], out[f"gx_{tag}"] = shell(abs(mk) ** 2), shell(abs(Fd) ** 2), shell((mk.conj() * Fd).real), shell(abs(Fd - mk) ** 2), x
        for j in range(NMU):                           # per mu bin: the FoG acts along the line of sight
            out[f"gPm_mu{j}_{tag}"], out[f"gPd_mu{j}_{tag}"], out[f"gPx_mu{j}_{tag}"] = shell_mu(abs(mk) ** 2, j), shell_mu(abs(Fd) ** 2, j), shell_mu((mk.conj() * Fd).real, j)
    if B == "3001":                                    # matter control vs Abacus (subsample A, real space)
        xp, _pi = nbody(*lpt2(jnp.fft.irfftn(jnp.fft.rfftn(s) * Sv, s=(N,) * 3)), tb)
        dm = M.deposit_plain(jnp.mod(xp, BOX), jnp.ones((N ** 3, 1)), N, BOX, worder=2); Fm = onp.fft.rfftn(onp.asarray(dm) - 1.0)
        Fa = rewin(onp.fft.rfftn(onp.load(RR / "cosmo3_dm/data_ph3001.npz")["abacus"] - 1.0))
        out["mPm"], out["mPa"], out["mPx"] = shell(abs(Fm) ** 2), shell(abs(Fa) ** 2), shell((Fm.conj() * Fa).real)
        dmh = onp.asarray(dm) - 1.0; out["m_stats"] = onp.array([dmh.std(), ((dmh - dmh.mean()) ** 3).mean() / dmh.std() ** 3, dmh.max()])
    r4 = out[f"gPx_{B}_k0.4"] / onp.sqrt(out[f"gPm_{B}_k0.4"] * out[f"gPd_{B}_k0.4"]); T4 = onp.sqrt(out[f"gPm_{B}_k0.4"] / out[f"gPd_{B}_k0.4"])
    log(f"[resconv] ph{B}: galaxies (fit k<=0.4) T at k 0.1/0.2/0.3/0.39: " + " ".join(f"{T4[onp.argmin(abs(KC - v))]:.3f}" for v in (0.1, 0.2, 0.3, 0.39))
        + " | r: " + " ".join(f"{r4[onp.argmin(abs(KC - v))]:.3f}" for v in (0.1, 0.2, 0.3, 0.39)) + f"  ({time.time() - t0:.0f}s)")
if "mPm" in out:
    Tm = onp.sqrt(out["mPm"] / out["mPa"]); rm = out["mPx"] / onp.sqrt(out["mPm"] * out["mPa"])
    log(f"[resconv] matter ph3001: sigma {out['m_stats'][0]:.3f} skew {out['m_stats'][1]:.2f} max {out['m_stats'][2]:.0f} | T 0.1/0.2/0.3/0.39 "
        + " ".join(f"{Tm[onp.argmin(abs(KC - v))]:.4f}" for v in (0.1, 0.2, 0.3, 0.39)) + " | r " + " ".join(f"{rm[onp.argmin(abs(KC - v))]:.4f}" for v in (0.1, 0.2, 0.3, 0.39)))
onp.savez(OUTD / f"conf_N{N}_np{NP}{SFX}.npz", **out); log(f"[resconv] -> {OUTD}/conf_N{N}_np{NP}{SFX}.npz  ({time.time() - t0:.0f}s)")
