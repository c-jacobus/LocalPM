"""SAMPLING_RESULTS.md 9.12: WHAT limits the leapfrog step? Power iteration for the largest eigenvalue lambda_max of the
mass-preconditioned Hessian A = M^-1/2 H M^-1/2 of U in the phases (whitened s, M = Mk = 1 + F(k) from OM_FISHER, the
chain's own mass) at a saved chain state; leapfrog is unstable for eps > 2 / sqrt(lambda_max). Two H's:
  * gn  -- Gauss-Newton, H v = v + n dx^3 J^T P J v (J v by a central difference of the forward, J^T by the adjoint, P the
           likelihood's projector): the SMOOTH curvature;
  * fd  -- a central difference of the full gradient at step h (OM_STIFF_H): includes the CIC kinks the GN product
           cannot see.
The top eigenvector is characterised: power per log-k bin, participation ratio, its share within 4 cells of the
chunk-core faces (the footprint faces; in the periodic geometry the box faces, where the wrapped-ghost buffer starts),
and the galaxy density at its peak cell. Reads $PSCRATCH/hyppm_runs/omega_hmc_<TAG>/chain<C>/state.npz with the run's
own OM_* environment.
    OM_... python omega_stiff_direction.py TAG CHAIN gn|fd [N_ITER=25]  -> results/omega_stiff_<TAG>_c<C>_<mode>.json"""
import json, sys, time
from pathlib import Path
import numpy as onp
import jax, jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_hmc_open as OH                                   # noqa: E402

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
tag, c, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
n_it = int(sys.argv[4]) if len(sys.argv) > 4 else 25
t0 = time.time()
PO = OH.Posterior()
z = onp.load(R / f"omega_hmc_{tag}" / f"chain{c}" / "state.npz", allow_pickle=True)
da = json.loads(str(z["da"])); om = float(z["om"])
sp = onp.asarray(z["s"], onp.float64)
Cf = R / f"omega_hmc_{tag}" / f"chain{c}" / "shear_C_current.npy"
th = float(da.get("theta_ref", om))
if Cf.exists() and da.get("relax_done"):
    sp = sp + onp.load(Cf) * (om - th)                        # physical s = s' + C (Om - theta_ref)
s = jnp.asarray(sp)
Mk = jnp.asarray(z["Mk"])
p = OH.pack(om); fe = PO.fe(om); ninv = OH.N_BAR * OH.DX ** 3
SH = OH.SHAPE
K = lambda v: jnp.fft.irfftn(jnp.fft.rfftn(v) / jnp.sqrt(Mk), s=SH)          # M^-1/2 (symmetric, k-diagonal)
if OH.os.environ.get("OM_STIFF_WLOCAL"):
    # 9.12: a LOCAL mass, G = B K B with B = ((1 + w_mean) / (1 + w(x)))^1/2 from the measured per-cell information density
    # (omega_sensitivity_map.py), optionally smoothed over OM_STIFF_WSMOOTH cells: M = G^-2 puts extra mass where the
    # likelihood is locally stiff. Symmetric positive definite for any w >= 0, so it is an exact HMC mass.
    from scipy.ndimage import uniform_filter
    wl = onp.load(OH.os.environ["OM_STIFF_WLOCAL"])
    sm = int(OH.os.environ.get("OM_STIFF_WSMOOTH", 1))
    if sm > 1:
        wl = uniform_filter(wl, size=sm, mode="wrap")
    Bl = jnp.asarray(onp.sqrt((1.0 + wl.mean()) / (1.0 + wl)))
    K0 = K
    K = lambda v: Bl * K0(Bl * v)
    mode = mode + "_wlocal" + (f"s{sm}" if sm > 1 else "")

if mode.startswith("gn"):
    fwd = lambda x: PO.galaxy(x, fe, p["vfac"], p["tab"])
    _, vjp = jax.vjp(fwd, s)
    hJ = float(OH.os.environ.get("OM_STIFF_H", 1e-4))
    P = (lambda r: OH.gpyr_proj_quad(r, OH.GPYR)[1]) if OH.GPYR else (lambda r: r)

    def Hv(v):
        Jv = (fwd(s + hJ * v) - fwd(s - hJ * v)) / (2 * hJ)
        return v + ninv * vjp(P(Jv))[0]
else:
    g = lambda x: PO.vg_(x, p["sqrt_var"], p["vfac"], p["tab"], PO.data)[1]
    hF = float(OH.os.environ.get("OM_STIFF_H", 1e-3))

    def Hv(v):
        return (g(s + hF * v) - g(s - hF * v)) / (2 * hF)

mode = mode + OH.os.environ.get("OM_STIFF_LABEL", "")
A = lambda v: K(Hv(K(v)))
v = jax.random.normal(jax.random.PRNGKey(5), SH); v = v / jnp.linalg.norm(v)
hist = []
for i in range(n_it):
    w = A(v); lam = float(jnp.vdot(v, w)); v = w / jnp.linalg.norm(w)
    hist.append(lam)
    print(f"[stiff {mode}] it {i:2d} lambda {lam:.4e} -> eps_max {2 / onp.sqrt(max(lam, 1e-30)):.4f}  ({time.time() - t0:.0f}s)", flush=True)
if hist[-1] < 0:
    # the largest-MAGNITUDE eigenvalue is negative (non-convex direction): shift by it and iterate again, so the
    # result is the largest POSITIVE eigenvalue, which is what bounds the leapfrog step
    lam_neg = hist[-1]
    v = jax.random.normal(jax.random.PRNGKey(6), SH); v = v / jnp.linalg.norm(v)
    for i in range(n_it):
        w = A(v) - lam_neg * v; lam = float(jnp.vdot(v, w)) + lam_neg; v = w / jnp.linalg.norm(w)
        hist.append(lam)
        print(f"[stiff {mode}] shifted it {i:2d} lambda {lam:.4e} -> eps_max {2 / onp.sqrt(max(lam, 1e-30)):.4f}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"[stiff {mode}] most negative eigenvalue {lam_neg:.4e}")
else:
    lam_neg = None
# characterise the eigenvector in the PHASE coordinates (x = M^-1/2 v: the displacement direction of s)
x = onp.asarray(K(v)); x = x / onp.linalg.norm(x); vv = onp.asarray(v)
km = OH.kgrid(); kb = onp.geomspace(km[km > 0].min() * 0.999, km.max() * 1.001, 13); kc = onp.sqrt(kb[1:] * kb[:-1])
bi = onp.clip(onp.digitize(km, kb) - 1, 0, 11)
wH = onp.full(km.shape[-1], 2.0); wH[0] = 1.0; wH[-1] = 1.0; wH = onp.broadcast_to(wH, km.shape)
xk = onp.abs(onp.fft.rfftn(x)) ** 2 * wH; kfrac = onp.bincount(bi.ravel(), xk.ravel(), 12) / xk.sum()
N, O, NC = OH.RES, OH.ORIGIN, OH.NC
ax = onp.arange(N); din = onp.minimum(ax - O, O + NC - 1 - ax)              # distance to the core face, inside >= 0
dface = onp.minimum(onp.minimum(din[:, None, None], din[None, :, None]), din[None, None, :])
e2 = x ** 2
near = float(e2[(dface >= 0) & (dface < 4)].sum()); inside = float(e2[dface >= 0].sum())
pr = float(1.0 / (N ** 3 * (e2 ** 2).sum()))
imax = onp.unravel_index(onp.argmax(e2), e2.shape)
gal = onp.asarray(PO.galaxy(s, fe, p["vfac"], p["tab"]))                     # footprint galaxy field (NC^3)
gi = tuple(int(i_ - O) for i_ in imax)
g_at = float(gal[gi]) if all(0 <= q < NC for q in gi) else float("nan")
top = onp.sort(e2.ravel())[::-1]
rec = dict(tag=tag, chain=c, mode=mode, om=om, lam_most_negative=lam_neg, res=N, nc=NC, lam_hist=hist, lam=hist[-1], eps_max=2 / onp.sqrt(max(hist[-1], 1e-30)),
           k=kc.tolist(), k_frac=kfrac.tolist(), share_within_4_of_core_face=near, share_inside_core=inside,
           participation_ratio=pr, peak_cell=[int(i_) for i_ in imax], peak_share=float(top[0]), top10_share=float(top[:10].sum()),
           galaxy_at_peak=g_at, galaxy_mean=float(gal.mean()), galaxy_rank_of_peak=float((gal < g_at).mean()) if g_at == g_at else None)
print(json.dumps({k_: rec[k_] for k_ in ("lam", "eps_max", "share_within_4_of_core_face", "share_inside_core", "participation_ratio",
                                         "peak_cell", "peak_share", "top10_share", "galaxy_at_peak", "galaxy_mean", "galaxy_rank_of_peak")}))
print("k-fraction: " + " ".join(f"{a:.3f}:{b:.2f}" for a, b in zip(kc, kfrac)))
(RES / f"omega_stiff_{tag}_c{c}_{mode}.json").write_text(json.dumps(rec, indent=1))
