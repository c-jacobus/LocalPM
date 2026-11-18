"""SAMPLING_RESULTS 9.117 (user, 2026-11-12): the phase MAP at fixed cosmology accelerated by a resolution / time-step / mesh ladder up to the target
(512^3 per Gpc, 2x force mesh, 12 steps, k <= 0.4), and how to climb it SMOOTHLY. Read first: LADDER_RESULTS secs 3-4 and 9 (band slaved to the
model's validated range, widened taper, final-rung budget) -- this driver follows them.

Objective (cosmo3_muse.py runc's form): U(s) = 1/2 |s|^2 + the HEFT galaxy chi^2 with the free coefficients HELD at the prior mean, whitened phases,
L-BFGS (joint_shear.lbfgs) with the k-diagonal preconditioner 1 / (1 + F(k)), F = the radial profile of the 512^3/Gpc Fisher on this grid.
ph3001's galaxy field cut to this grid (heft_res_cycle.py prep). The particle grid is fixed at import (one process per grid); the STEP COUNT and the
FORCE MESH change IN-PROCESS between stages (OM_NP / OM_MF globals reset, the step table rebuilt, the model recompiled; gated against fresh processes:
LD_MODE=gate).

    LD_STAGES="np:mf:kv:iters:taper:ramp;..."   per stage: steps, mesh factor, the band edge kv (validated range), L-BFGS iterations, taper width
                                                 factor (<= 1: hard mask k <= kv; w > 1: smoothstep in ln k from kv / w to kv -- the upper edge pinned at
                                                 kv so no weight falls where the model is not validated), ramp R (the stage's iterations split into R
                                                 sub-stages whose kv grows geometrically from the previous stage's kv to this one; history reset per sub-stage).
    LD_IN (phases from a previous grid or run; promoted by exact Fourier zero-padding, x (N_new / N_old)^1.5, new modes 0), LD_OUT (stem: <stem>_s{i}.npz
    per stage end + the trace), LD_SNAP (snapshot every k its of the LAST stage).
    LD_MODE=eval LD_EVAL="a.npz,b.npy,..." : the target-model energies of saved states: U(k <= 0.4), per fixed band kc in (0.08, 0.15, 0.3, 0.4) the
    prior and chi^2 per mode (resolution-invariant), and the preconditioned gradient norm.  -> LD_OUT.json
    LD_MODE=gate : U of one state at stage A, after an in-process switch to stage B, vs a fresh process at B (LD_GATE_REF)."""
import json, os, sys, time
from pathlib import Path
import numpy as onp
os.environ.setdefault("OM_PARAM", "whitened")
sys.argv = sys.argv[:1] + ["import"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
STAGES = [tuple(x.split(":")) for x in os.environ.get("LD_STAGES", "").split(";") if x]
if STAGES:                                             # the first stage's steps / mesh before the import builds anything
    os.environ["OM_NP"], os.environ["OM_MF"] = STAGES[0][0], STAGES[0][1]
import jax, jax.numpy as jnp                           # noqa: E402
import cosmo3 as C3                                    # noqa: E402
from hyppm.inference import joint_shear as JS          # noqa: E402
M = C3.M; log = M.log; t0 = time.time(); N = M.RES; BOX = M.BOX
PO = M.Posterior(); D = jnp.asarray(PO.data)
assert M.BIAS_MARG and M.BM_FIX == [0], "HEFT mean-1 form, c_1 held"
C = jnp.asarray(onp.asarray(M.BM_MU)[M.BM_FREE])     # coefficients held at the prior mean (MUSE data mode)
KM = M.kgrid(); W = onp.full(KM.shape[-1], 2.0); W[0] = 1.0; W[-1] = 1.0; W = onp.broadcast_to(W, KM.shape)
STATE = {}


def build(np_, mf):
    """(re)build the forward at np_ steps and mf mesh in this process; returns (theta pack, value_and_grad of U(s, Tk))."""
    if STATE.get("cfg") != (np_, mf):
        M.SPLIT_NP = int(np_); os.environ["OM_MF"] = str(mf); os.environ["OM_NP"] = str(np_); M._SPLIT.clear()
        M.make_model(M.pack(M.OM_TRUE)); T3 = C3.Theta3(); th = jnp.asarray(T3.theta_of(M.OM_TRUE)); GCH = M.GALAXY_CH; BN = M.BIAS_NORMAL_TK

        def U(s, Tk, beta=1.0, xi=None):               # beta: likelihood temperature; xi: the prior centre (LD_PRIOR=cr, runbook sec 1.5; None = zero-centred)
            Sv, vf, tb = T3.pack(th); G = GCH(s, Sv, vf, tb); A, B, Cc = BN(G, D, Tk)
            r0 = s if xi is None else s - xi
            return 0.5 * jnp.sum(r0 * r0) + beta * 0.5 * (Cc - 2 * C @ B + C @ A @ C)
        STATE.update(cfg=(np_, mf), vg=jax.jit(jax.value_and_grad(U)), U=jax.jit(U))
    return STATE["vg"], STATE["U"]


def taper(kv, w):
    """likelihood weight on |k|. w < 0 (9.117, user: "band-limited via convolution in real space"): the residual compared through a real-space
    GAUSSIAN of radius R = |w| / kv, i.e. weight exp(-(k R)^2) -- a positive kernel, no ringing (a hard or compact-in-k band rings in real space);
    0 <= w <= 1: hard mask k <= kv; w > 1: smoothstep in ln k from kv / w to kv."""
    if w < 0:
        return onp.exp(-(KM * (-w) / kv) ** 2)
    if w <= 1.0:
        return (KM <= kv).astype(onp.float64)
    lo = kv / w; u = onp.clip((onp.log(onp.maximum(KM, 1e-30)) - onp.log(lo)) / (onp.log(kv) - onp.log(lo)), 0.0, 1.0)
    return 1.0 - u * u * (3.0 - 2.0 * u)


# preconditioner: radial profile of the 256-grid (512/Gpc) Fisher on this grid
F256 = onp.load(os.environ.get("LD_FISHER", "/pscratch/sd/c/cjacobus/hyppm_runs/omega_fisher_per256_heft_abacus_g3.npy"))
k1 = 2 * onp.pi * onp.fft.fftfreq(256, BOX / 256); k3 = 2 * onp.pi * onp.fft.rfftfreq(256, BOX / 256)
K256 = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
edges = onp.linspace(0, K256.max() + 1e-9, 200); lab = onp.digitize(K256.ravel(), edges)
prof = onp.array([onp.median(F256.ravel()[lab == i]) if (lab == i).any() else onp.nan for i in range(1, len(edges))])
kc_ = 0.5 * (edges[1:] + edges[:-1]); ok = onp.isfinite(prof); Mk = jnp.asarray(1.0 + onp.interp(KM, kc_[ok], prof[ok]))
pre = lambda gx, gt: (JS.kfilter(gx, 1.0 / Mk, M.SHAPE), gt)
gnorm = lambda g: float(jnp.vdot(g, JS.kfilter(g, 1.0 / Mk, M.SHAPE)))       # preconditioned gradient norm g' P^-1 g


def promote(s_old, n_new):
    n_old = s_old.shape[0]
    if n_old == n_new:
        return s_old
    F = onp.fft.rfftn(s_old); h = n_old // 2
    out = onp.zeros((n_new, n_new, n_new // 2 + 1), complex); src = onp.r_[0:h, h + 1:n_old]; dst = onp.r_[0:h, n_new - h + 1:n_new]
    out[onp.ix_(dst, dst, onp.arange(h))] = F[onp.ix_(src, src, onp.arange(h))]
    return onp.fft.irfftn(out * (n_new / n_old) ** 1.5, s=(n_new,) * 3)


def load_state(p):
    a = onp.load(p)
    return promote(a["s"] if hasattr(a, "files") else a, N).astype(onp.float64)


PRIOR = os.environ.get("LD_PRIOR", "zero")           # 9.117 (user: "implement the runbook prior"): cr = 0.5 |s - xi|^2 + pCN kicks + WF-CR start (runbook 1.5-1.6)
RHO = float(os.environ.get("LD_PCN_RHO", 0.9)); NM = 256


def down(x_m, n):
    """the master 256^3 whitened field cut to n^3 (exact Fourier truncation, white-noise amplitude x (n / 256)^1.5)."""
    if n == NM:
        return onp.asarray(x_m, onp.float64)
    F = onp.fft.rfftn(x_m); h = n // 2; out = onp.zeros((n, n, h + 1), complex); src = onp.r_[0:h, NM - h + 1:NM]; dst = onp.r_[0:h, h + 1:n]
    out[onp.ix_(dst, dst, onp.arange(h))] = F[onp.ix_(src, src, onp.arange(h))]
    return onp.fft.irfftn(out * (n / NM) ** 1.5, s=(n,) * 3)


def promote_fill(s_old, xi_new):
    """promotion with the prior draw in the new modes (LADDER_RESULTS sec 3's named amendment): the old grid's modes from s_old, every mode above its
    Nyquist from the prior centre xi_new (this grid's cut of the master draw)."""
    n_old, n_new = s_old.shape[0], xi_new.shape[0]
    if n_old == n_new:
        return s_old
    F = onp.fft.rfftn(xi_new); Fo = onp.fft.rfftn(s_old) * (n_new / n_old) ** 1.5; h = n_old // 2
    src = onp.r_[0:h, h + 1:n_old]; dst = onp.r_[0:h, n_new - h + 1:n_new]
    F[onp.ix_(dst, dst, onp.arange(h))] = Fo[onp.ix_(src, src, onp.arange(h))]
    return onp.fft.irfftn(F, s=(n_new,) * 3)


XI_M = None
if PRIOR == "cr":
    XI_M = onp.load(os.environ["LD_XI_IN"])["xi"].astype(onp.float64) if os.environ.get("LD_XI_IN") else onp.random.default_rng(int(os.environ.get("LD_XI_SEED", 7))).standard_normal((NM,) * 3)
MODE = os.environ.get("LD_MODE", "run")
if MODE == "eval":                                     # target-model energies of saved states (this process = the target: OM_NP / OM_MF of the target)
    vg, Uf = build(int(os.environ.get("OM_NP", 12)), int(os.environ.get("OM_MF", 2)))
    BANDS = (0.08, 0.15, 0.3, 0.4); TKS = {kc: jnp.asarray(taper(kc, 1.0)) for kc in BANDS}; out = {}
    nmode = {kc: float(W[(KM <= kc) & (KM > 0)].sum() / 2) for kc in BANDS}
    for p in [x for x in os.environ["LD_EVAL"].split(",") if x]:
        s = jnp.asarray(load_state(p)); Fs = onp.fft.rfftn(onp.asarray(s)) / N ** 1.5; rec = {}
        u4, g4 = vg(s, TKS[0.4]); rec["U"] = float(u4); rec["gnorm"] = gnorm(g4)
        for kc in BANDS:
            m = (KM <= kc) & (KM > 0); ep = 0.5 * float((W[m] * abs(Fs[m]) ** 2).sum()) / nmode[kc]
            uk, gk = vg(s, TKS[kc]); ul = float(uk) - 0.5 * float(jnp.sum(s * s))         # the band-limited chi^2 / 2 (prior removed)
            gm = jnp.asarray(((KM <= kc) & (KM > 0)).astype(onp.float64))
            rec[f"gnorm_{kc:g}"] = gnorm(jnp.fft.irfftn(jnp.fft.rfftn(gk) * gm, s=M.SHAPE))   # |g|_P of the band-kc objective, restricted to modes k <= kc
            rec[f"e_prior_{kc:g}"] = ep; rec[f"e_lik_{kc:g}"] = ul / nmode[kc]; rec[f"e_{kc:g}"] = ep + ul / nmode[kc]
        out[p] = rec; log(f"[eval] {Path(p).name}: U {rec['U']:.1f} |g|_P {rec['gnorm']:.1f} | e(kc) " + " ".join(f"{kc:g}:{rec[f'e_{kc:g}']:.4f}" for kc in BANDS))
    Path(os.environ["LD_OUT"]).write_text(json.dumps(dict(nmode=nmode, states=out), indent=1)); sys.exit(0)

if MODE == "frames":
    TR = onp.load(os.environ["OM_DATA_FILE"])["s"]; yc = N // 2; th_ = max(1, int(round(10.0 / M.DX))); Y0, Y1 = yc - th_ // 2, yc - th_ // 2 + th_
    slab = lambda a: onp.asarray(a)[:, Y0:Y1, :].mean(axis=1).astype(onp.float32)
    SH_E = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6]; FTr = onp.fft.rfftn(TR)
    def cosd(sv):
        Fa = onp.fft.rfftn(sv); out_ = []
        for a, b in zip(SH_E[:-1], SH_E[1:]):
            m = (KM >= a) & (KM < b) & (KM > 0)
            out_.append(float((W[m] * (Fa[m].conj() * FTr[m]).real).sum() / onp.sqrt((W[m] * abs(Fa[m]) ** 2).sum() * (W[m] * abs(FTr[m]) ** 2).sum())) if m.any() else None)
        return out_
    snaps = json.loads(Path(os.environ["LD_SNAPLIST"]).read_text()); res_ = {}; meta_ = []
    Fd = onp.fft.rfftn(onp.asarray(PO.data) - 1.0)
    order = sorted(range(len(snaps)), key=lambda i: (snaps[i]["np"], snaps[i]["mf"]))          # one build per configuration
    for i in order:
        sp = snaps[i]; vg, Uf = build(sp["np"], sp["mf"]); T3 = C3.Theta3(); thj = jnp.asarray(T3.theta_of(M.OM_TRUE)); Sv, vf, tb = T3.pack(thj)
        nbody, lpt2 = M.split_table()["fns"]
        sv = load_state(sp["file"]); sj = jnp.asarray(sv); dL = jnp.fft.irfftn(jnp.fft.rfftn(sj) * Sv, s=M.SHAPE)
        xp, _pi = nbody(*lpt2(dL), tb); rho = M.deposit_plain(jnp.mod(xp, BOX), jnp.ones((N ** 3, 1)), N, BOX, worder=2)
        G = M.GALAXY_CH(sj, Sv, vf, tb); Gf, dd = M.SPLIT_FIXED(G, D); model = (onp.asarray(D) - 1.0) - onp.asarray(dd) + onp.tensordot(onp.asarray(C), onp.asarray(Gf), 1)
        Wk = taper(sp["kv"], sp["w"]); filt = lambda F: onp.fft.irfftn(F * Wk, s=M.SHAPE)
        RAW = os.environ.get("LD_FRAMES_RAW") == "1"     # 9.117 (user: "galaxies and ICs shown with no blurring"): the model / data galaxy fields unfiltered
        res_[i] = dict(ic=slab(dL), dm=slab(rho), gsm=slab(model if RAW else filt(onp.fft.rfftn(model))), dsm=slab(onp.asarray(D) - 1.0 if RAW else filt(Fd)))
        meta_.append(dict(index=i, it=sp["it"], stage=sp["stage"], sub=sp["sub"], np=sp["np"], mf=sp["mf"], kv=sp["kv"], w=sp["w"], beta=sp["beta"], U=sp["U"], cos=cosd(sv), N=int(N), dx=float(M.DX)))
        log(f"[frames] {Path(sp['file']).name}: {sp['np']} steps x{sp['mf']} kv {sp['kv']:.3f}")
    extra = {}
    if os.environ.get("LD_TRUTH_CFG"):                 # the TARGET row: true IC and the true DM under the target model
        tn, tm = [int(v) for v in os.environ["LD_TRUTH_CFG"].split(":")]; build(tn, tm); T3 = C3.Theta3(); Sv, vf, tb = T3.pack(jnp.asarray(T3.theta_of(M.OM_TRUE)))
        nbody, lpt2 = M.split_table()["fns"]; dL = jnp.fft.irfftn(jnp.fft.rfftn(jnp.asarray(TR)) * Sv, s=M.SHAPE); xp, _pi = nbody(*lpt2(dL), tb)
        extra = dict(truth_ic=slab(dL), truth_dm=slab(M.deposit_plain(jnp.mod(xp, BOX), jnp.ones((N ** 3, 1)), N, BOX, worder=2)))
    onp.savez(os.environ["LD_OUT"], **{f"{k}{i}": v for i, d_ in res_.items() for k, v in d_.items()}, **extra)
    Path(os.environ["LD_OUT"].replace(".npz", ".json")).write_text(json.dumps(meta_, indent=1)); log(f"[frames] {len(res_)} frames -> {os.environ['LD_OUT']}"); sys.exit(0)

if MODE == "gate":                                     # in-process switch == fresh process?
    s = jnp.asarray(load_state(os.environ["LD_IN"])); T = jnp.asarray(taper(0.4, 1.0))
    a, b = STAGES[0], STAGES[1]; _vg, Ua = build(int(a[0]), int(a[1])); ua = float(Ua(s, T)); _vg, Ub = build(int(b[0]), int(b[1])); ub = float(Ub(s, T))
    log(f"[gate] U at {a[0]}:{a[1]} {ua:.6f}; after the in-process switch to {b[0]}:{b[1]} {ub:.6f}; fresh-process reference {os.environ.get('LD_GATE_REF', '?')}"); sys.exit(0)

# ---- run: stages in this process ----
if PRIOR == "cr":
    xiN = down(XI_M, N)
    if os.environ.get("LD_IN"):
        a_ = onp.load(os.environ["LD_IN"]); s = jnp.asarray(promote_fill(onp.asarray(a_["s"] if hasattr(a_, "files") else a_, onp.float64), xiN))
    else:                                              # Wiener constrained realisation (omega_hmc_open.Posterior.wfcr_pcg), never zero, never a bare prior draw
        build(int(STAGES[0][0]), int(STAGES[0][1])); s = jnp.asarray(PO.wfcr_pcg(M.OM_TRUE, int(os.environ.get("LD_XI_SEED", 7)) + 1000))
        log(f"[ladder] WF-CR start: rms {float(jnp.std(s)):.3f}")
else:
    s = jnp.zeros(M.SHAPE) if not os.environ.get("LD_IN") else jnp.asarray(load_state(os.environ["LD_IN"]))
NKICK = [0]
OUT = os.environ["LD_OUT"]; SNAP = int(os.environ.get("LD_SNAP", 0)); SNAPALL = int(os.environ.get("LD_SNAPALL", 0)); SNAPS = []; trace = []; stages_rec = []; kv_prev = float(os.environ.get("LD_KV0", 0.0)); tglob = [None]
log(f"[ladder] {2 * N}/Gpc grid, stages {STAGES}, from {'LD_IN' if os.environ.get('LD_IN') else 'zero'}; import + data {time.time() - t0:.0f} s")
SOFF = int(os.environ.get("LD_STAGE_OFFSET", 0))      # resume mid-ladder: stage indices (snapshot names, kick seeds) continue from this offset
for si0, st in enumerate(STAGES):
    si = si0 + SOFF
    np_, mf, kv, its, w, R = int(st[0]), int(st[1]), float(st[2]), int(st[3]), float(st[4]), int(st[5])
    beta = float(st[6]) if len(st) > 6 else 1.0; tol = float(st[7]) if len(st) > 7 else 0.0
    rho_s = float(st[8]) if len(st) > 8 else RHO       # per-stage pCN correlation (1 = no kick before this stage)
    tb0 = time.time(); vg, Uf = build(np_, mf)
    kvs = [kv] if R <= 1 or kv_prev <= 0 else list(kv_prev * (kv / kv_prev) ** (onp.arange(1, R + 1) / R))
    itl = [its // len(kvs) + (1 if i < its % len(kvs) else 0) for i in range(len(kvs))]
    for j, (kvj, itj) in enumerate(zip(kvs, itl)):
        T = jnp.asarray(taper(kvj, w)); last = (si0 == len(STAGES) - 1) and (j == len(kvs) - 1)
        XIJ = None
        if PRIOR == "cr":
            if (si0 > 0 or j > 0 or os.environ.get("LD_IN")) and rho_s < 1.0:  # every stop after the first (the start already holds the draw)
                n_ = onp.random.default_rng(int(os.environ.get("LD_XI_SEED", 7)) * 1000 + 37 * N + 7 * si + j).standard_normal((NM,) * 3)
                xi_new = rho_s * XI_M + onp.sqrt(1 - rho_s ** 2) * n_
                gk = 1.0 / (1.0 + onp.asarray(Mk - 1.0) * taper(kvj, w))
                dx_ = onp.fft.irfftn(onp.fft.rfftn(down(xi_new, N) - down(XI_M, N)) * gk, s=M.SHAPE); s = s + jnp.asarray(dx_); XI_M = xi_new; NKICK[0] += 1
            XIJ = jnp.asarray(down(XI_M, N))
        u_in, g_in = vg(s, T, beta, XIJ); jax.block_until_ready(u_in); t_build = time.time() - tb0 if j == 0 else 0.0; tb0 = time.time()
        if tglob[0] is None:
            tglob[0] = time.time()
        nm = float(W[(KM <= kvj) & (KM > 0)].sum() / 2); hist = []
        rec = dict(stage=si, sub=j, np=np_, mf=mf, kv=float(kvj), w=w, beta=beta, tol=tol, rho=rho_s, its=itj, U_in=float(u_in), gnorm_in=gnorm(g_in), build_s=t_build)

        if SNAPALL:                                    # the state handed to this (sub)stage, for the movie
            fn = f"{OUT}_snap_s{si}_{j}_it0000.npy"; onp.save(fn, onp.asarray(s, onp.float32)); SNAPS.append(dict(file=fn, stage=si, sub=j, it=0, np=np_, mf=mf, kv=float(kvj), w=w, beta=beta, U=float(u_in)))

        def cb(k, x, f, si=si, j=j, last=last, np_=np_, mf=mf, kvj=kvj, w=w, beta=beta):
            trace.append((si, j, k, float(f), time.time() - tglob[0]))
            if SNAPALL and k % SNAPALL == 0:
                fn = f"{OUT}_snap_s{si}_{j}_it{k:04d}.npy"; onp.save(fn, onp.asarray(x, onp.float32))
                SNAPS.append(dict(file=fn, stage=si, sub=j, it=k, np=np_, mf=mf, kv=float(kvj), w=w, beta=beta, U=float(f)))
            if SNAP and last and k % SNAP == 0:
                onp.save(f"{OUT}_it{k:04d}.npy", onp.asarray(x, onp.float32))
            hist.append(float(f))                       # convergence: intensive energy drop over the last 5 its below tol (per mode of the stage's band)
            return bool(tol > 0 and len(hist) > 5 and (hist[-6] - hist[-1]) / nm < tol)

        def fg(x, _t, T=T, beta=beta, XIJ=XIJ):
            u, g = vg(x, T, beta, XIJ); return float(u), g, onp.zeros(1)
        x, _t, f, _tr = JS.lbfgs(fg, s, onp.zeros(1), pre, itj, move_theta=False, log=log, every=max(itj // 3, 1), tag=f" s{si}.{j} {np_}st x{mf} kv{kvj:.3f}", callback=cb)
        s = x; u_out, g_out = vg(s, T, beta, XIJ)
        rec.update(U_out=float(u_out), gnorm_out=gnorm(g_out), wall_s=time.time() - tb0, its_done=len(hist)); stages_rec.append(rec)
        log(f"[ladder] stage {si}.{j} ({np_} steps, x{mf}, kv {kvj:.3f}, w {w:g}): U {rec['U_in']:.1f} -> {rec['U_out']:.1f}; |g|_P {rec['gnorm_in']:.3g} -> {rec['gnorm_out']:.3g}; "
            f"{itj} its in {rec['wall_s']:.0f} s (+ build {t_build:.0f} s)")
    kv_prev = kv
    onp.savez(f"{OUT}_s{si}.npz", s=onp.asarray(s, onp.float32), np=np_, mf=mf, kv=kv)
Path(f"{OUT}_trace.json").write_text(json.dumps(dict(N=int(N), setup_s=float(tglob[0] - t0 - sum(r['build_s'] for r in stages_rec)) if tglob[0] else None,
                                                     total_s=time.time() - t0, stages=stages_rec, trace=trace), indent=1))
if SNAPALL:
    Path(f"{OUT}_snaps.json").write_text(json.dumps(SNAPS, indent=1))
if PRIOR == "cr":
    onp.savez(f"{OUT}_xi.npz", xi=onp.asarray(XI_M, onp.float32)); log(f"[ladder] prior centre after {NKICK[0]} pCN kicks -> {OUT}_xi.npz")
log(f"[ladder] done in {time.time() - t0:.0f} s -> {OUT}_s*.npz, {OUT}_trace.json")
