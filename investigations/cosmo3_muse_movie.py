"""A MUSE-like run on the DM-only self-mock, saving the field slices of every MAP step for the animation (SAMPLING_RESULTS 9.157; user: "show a similar
animation for a MUSE-like MAP find on the same volume").

    RES=128; source cosmo3_sbi_env.sh; export OM_LIK_GPYR=2 OM_NBAR=0.0687 OM_FISHER=<matter Fisher, L2>; SB_N=0 SB_RUN=x python cosmo3_muse_movie.py

Same data as the chain animation (self-mock seed 1000 of the DM-only model: real-space matter, pyramid likelihood at 15.6 Mpc/h, white noise 1/OM_NBAR), same
displaced start theta_0. MUSE (Millea & Seljak): at theta_k the phase MAP of the data and of N simulations made AT theta_k; score g = dU/dtheta at each MAP;
theta_{k+1} = theta_k - H^-1 (g_data - <g_sim>), H = -d<g_sim>/dtheta_gen by finite differences with common random numbers (MAPs at the fixed estimating
theta, warm-started), measured once at theta_0. The data MAP starts from 0.05 x white noise (s = 0 is a stationary point for unit weights, 9.152 b) and is
warm-started afterwards. Snapshots (the data MAP's linear-field and matter slices + theta) every few L-BFGS iterations ->
$R/cosmo3_muse_jdm_self_L2/jhmc/snap_muse/ in the chain animation's format; the theta path and scores -> results/cosmo3_muse_movie.json."""
import json, os, sys, time
from pathlib import Path
import numpy as onp
sys.argv = [sys.argv[0], "none"]
import jax, jax.numpy as jnp                           # noqa: E402
import cosmo3_sbi_score as S                           # noqa: E402
M = S.M; T3 = S.T3; JS = S.JS; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); JD = R / "cosmo3_muse_jdm_self_L2/jhmc"; TAGM = os.environ.get("MM_TAG", "muse"); OUT = JD / f"snap_{TAGM}"; OUT.mkdir(exist_ok=True); t0 = time.time()
TH_T = onp.array([0.14302696453119998, 3.0366466285505247, 0.6736]); NS = int(os.environ.get("MM_NS", 4)); NIT0, NITS, NITW, NITH, NK = [int(os.environ.get(k, d)) for k, d in (("MM_NIT0", 150), ("MM_NITS", 120), ("MM_NITW", 30), ("MM_NITH", 25), ("MM_ITERS", 6))]
DEL = onp.array([0.003, 0.05, 0.010]); LO, HI = onp.array([0.115, 2.6, 0.56]), onp.array([0.175, 3.5, 0.80]); SZ = (60, 64); END = float(os.environ.get("MM_END", 1e18))


def chan(s, th):
    Sv, vf, tb = T3.pack(th); return Sv, S.GCH(s, Sv, vf * 0.0, dict(tb, vir_alpha=0.0))


def U(s, th, d):
    _Sv, G = chan(s, th); _A, _B, C = M.BIAS_NORMAL(G, d); return 0.5 * jnp.sum(s * s) + 0.5 * C


vg = jax.jit(jax.value_and_grad(U, argnums=(0, 1)))


def sim(seed, th):                                     # cosmo3_muse.sim_at's random stream (phases, 4 unused normals, noise)
    rng = onp.random.default_rng(seed); s = jnp.asarray(rng.standard_normal(M.SHAPE)); _ = rng.standard_normal(4); _Sv, G = chan(s, jnp.asarray(th)); _Gf, dd = S.SPF(G, jnp.zeros(M.SHAPE))
    return -dd + jnp.asarray(rng.standard_normal(M.SHAPE) / onp.sqrt(M.N_BAR * M.DX ** 3)), s


def slices(s, th):
    Sv, G = chan(s, jnp.asarray(th)); dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * Sv, s=M.SHAPE); return onp.asarray(dL[:, :, SZ[0]:SZ[1]].mean(2), onp.float32), onp.asarray(G[0][:, :, SZ[0]:SZ[1]].mean(2), onp.float32)


def derived(th):
    return float(th[0] / th[2] ** 2), float(T3.jit_s8(jnp.asarray(th))), float(th[2])


def mapfind(d, th, x0, nit, cb=None):
    pj = jnp.asarray(th)

    def fg(x_, _t):
        u, (gs, _gp) = vg(x_, pj, d); return float(u), gs, onp.zeros(1)
    x, _t, f, _tr = JS.lbfgs(fg, x0, onp.zeros(1), S.pre, nit, move_theta=False, log=None, callback=cb); u, (_gs, gp) = vg(x, pj, d); return x, float(u), onp.asarray(gp)


d, s_true = sim(1000, TH_T); a_, b_ = slices(s_true, TH_T); onp.savez(OUT / "truth.npz", dL=a_, dm=b_, data=onp.asarray(d[:, :, SZ[0]:SZ[1]].mean(2), onp.float32), p=TH_T)
ref = onp.load(JD / "snap_mov/truth.npz"); print(f"[muse] data check against the chain animation's mock: max |data slice difference| {float(onp.abs(ref['data'] - onp.asarray(d[:, :, SZ[0]:SZ[1]].mean(2))).max()):.2e}; sigma {float(d.std()):.4f}", flush=True)
th = onp.asarray(onp.load(JD / "snap_mov/snap_start.npz")["p"][:3], float); AMP0 = float(os.environ.get("MM_START_AMP", 0.05))    # 9.158: MM_START_AMP=1 = the data MAP starts from a RANDOM-PHASE guess (a unit prior draw, seed 42; not the truth)
x = AMP0 * jnp.asarray(onp.random.default_rng(42).standard_normal(M.SHAPE)); xs = [0.05 * jnp.asarray(onp.random.default_rng(100 + i).standard_normal(M.SHAPE)) for i in range(NS)]
frame = [0]; path = []


def snap(xc, thc, lab):
    a1, b1 = slices(xc, thc); om, s8, h = derived(thc); onp.savez(OUT / f"snap_{frame[0]:05d}.npz", dL=a1, dm=b1, p=thc, Om=om, s8=s8, h=h, acc=True, lab=lab); frame[0] += 1


snap(x, th, "MUSE iteration 0: start of the data MAP"); H = None
for k in range(NK):
    if time.time() > END:
        break
    nit = NIT0 if k == 0 else NITW; every = 3 if k == 0 else 2; om, s8, h = derived(th)

    def cb(it_, x_, f_, k=k, th=th.copy(), every=every):
        if it_ % every == 0:
            snap(x_, th, f"MUSE iteration {k}: data MAP, L-BFGS step {it_}")
    x, u_d, g_d = mapfind(d, th, x, nit, cb); snap(x, th, f"MUSE iteration {k}: data MAP converged"); gs = []
    for i in range(NS):
        ds, _ = sim(2000 + i, th); xs[i], _u, g_ = mapfind(ds, th, xs[i], NITS if k == 0 else NITW); gs.append(g_)
    gs = onp.array(gs); gbar = gs.mean(0)
    if H is None:                                      # H = -d<g_sim>/dtheta_gen at fixed estimating theta, common random numbers, warm MAPs
        H = onp.zeros((3, 3))
        for j in range(3):
            gp_, gm_ = [], []
            for i in range(NS):
                for sg, acc_ in ((1, gp_), (-1, gm_)):
                    ds, _ = sim(2000 + i, th + sg * DEL[j] * onp.eye(3)[j]); _x, _u, g_ = mapfind(ds, th, xs[i], NITH); acc_.append(g_)
            H[:, j] = -(onp.mean(gp_, 0) - onp.mean(gm_, 0)) / (2 * DEL[j])
        print(f"[muse] H (rows: score of omega_m, lnA, h; columns: generating omega_m, lnA, h):\n{onp.round(H, 1)}\n[muse] eigenvalues of the symmetrised H {onp.round(onp.linalg.eigvalsh(0.5 * (H + H.T)), 1)}  ({time.time() - t0:.0f}s)", flush=True)
    step = -onp.linalg.solve(H, g_d - gbar); fac = min(1.0, float(onp.min(3.0 * DEL / onp.maximum(onp.abs(step), 1e-12)))); thn = onp.clip(th + fac * step, LO + 1e-4, HI - 1e-4)
    path.append(dict(k=k, theta=th.tolist(), Om=om, s8=s8, h=h, U_data=u_d, g_data=g_d.tolist(), g_sim_mean=gbar.tolist(), g_sim=gs.tolist(), step=step.tolist(), damp=fac, theta_next=thn.tolist()))
    print(f"[muse] iteration {k}: theta {onp.round(th, 4)} (Omega_m {om:.4f} sigma_8 {s8:.4f} h {h:.4f}); U {u_d:.0f}; score data - sims {onp.round(g_d - gbar, 1)} (sim scatter {onp.round(gs.std(0), 1)}); step {onp.round(step, 4)} x {fac:.2f} -> {onp.round(thn, 4)}  ({time.time() - t0:.0f}s)", flush=True)
    th = thn
    (Path(__file__).resolve().parents[1] / "results" / f"cosmo3_muse_movie{'' if TAGM == 'muse' else '_' + TAGM}.json").write_text(json.dumps(dict(truth=TH_T.tolist(), H=H.tolist(), path=path, nsim=NS), indent=1))
om, s8, h = derived(th); print(f"[muse] final theta {onp.round(th, 4)}: Omega_m {om:.4f} sigma_8 {s8:.4f} h {h:.4f} (truth 0.3152 0.8079 0.6736); {frame[0]} snapshots  ({time.time() - t0:.0f}s)")
