"""SAMPLING_RESULTS 9.61: the exact check of the prior in partial coordinates. Given theta, the prior says the white field w = s R^a is N(0, I), so u = w R^-a is an exact, independent draw of u | theta. If the marginal of theta is flat, E[dU/dtheta | theta] = 0 at every theta. No chain, no autocorrelation."""
import os, sys, time, json
import numpy as onp
sys.argv = [sys.argv[0], "import"]; import cosmo3 as C3; import jax, jax.numpy as jnp; M = C3.M; t0 = time.time()
assert M.PRIOR_ONLY and M.PARAM == "partial"
PO, T3, Ut, vgt = C3.build(); Ndraw = int(os.environ.get("PT_N", 32)); th0 = T3.theta_of(M.OM_TRUE); sf = PO.p0["sqrt_var"]; rg = onp.random.default_rng(11)
LO = onp.array([T3.camb["W"][0] + 0.002, 1.6, T3.camb["H"][0] + 0.002]) if T3.camb else onp.array([0.082, 1.6, 0.505]); HI = onp.array([T3.camb["W"][-1] - 0.002, 4.4, T3.camb["H"][-1] - 0.002]) if T3.camb else onp.array([0.248, 4.4, 0.895]); pts = [th0]
while len(pts) < 12:
    p = LO + rg.random(3) * (HI - LO)
    if 0.11 < p[0] / p[2] ** 2 < 0.69:
        pts.append(p)
F_ = onp.load(M.FISHER_FILE); A_K = jnp.asarray(F_ / (1.0 + F_)); rows = []
@jax.jit
def ustat(w, th):
    Sv, _, _ = T3.pack(th); R = jnp.where(Sv > 0, sf / jnp.where(Sv > 0, Sv, 1.0), 1.0); return jnp.fft.irfftn(jnp.fft.rfftn(w) / R ** A_K, s=M.SHAPE)
for th in pts:
    g = []
    for i in range(Ndraw):
        w = jnp.asarray(rg.standard_normal(M.SHAPE)); u = ustat(w, jnp.asarray(th)); uu, (gs, gt) = vgt(u, jnp.asarray(th)); g.append(onp.asarray(gt))
    g = onp.array(g); m = g.mean(0); e = g.std(0, ddof=1) / onp.sqrt(Ndraw); z = m / e; rows.append(dict(th=th.tolist(), mean=m.tolist(), err=e.tolist(), z=z.tolist()))
    print(f"theta {onp.round(th, 3)} Om {th[0] / th[2] ** 2:.3f}: E[dU/dtheta] {onp.round(m, 1)} +- {onp.round(e, 1)}  z {onp.round(z, 2)}; per-draw sd {onp.round(g.std(0), 0)}  ({time.time() - t0:.0f}s)", flush=True)
Z = onp.array([r["z"] for r in rows]); print(f"all z: mean {Z.mean():+.2f}, rms {onp.sqrt((Z ** 2).mean()):.2f} (expected 0, 1), largest |z| {abs(Z).max():.2f} of {Z.size}; per parameter rms {onp.round(onp.sqrt((Z ** 2).mean(0)), 2)}", flush=True)
json.dump(rows, open(os.environ["PT_OUT"], "w"))
