"""SAMPLING_RESULTS 9.51 gate: the sampled kernel against the convolved one on one box, per channel, per (k, mu). f_s = 0 must reproduce the deposited channels exactly; a Gaussian mixture must have mean transfer K(k_par)."""
import os, sys
from pathlib import Path
import numpy as onp
ph = sys.argv[1]; sys.argv = sys.argv[:1]; os.environ["OM_PARAM"] = "whitened"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax, jax.numpy as jnp
import omega_hmc_open as M, abacus_tracer_validation as AV, fog_sampled as FS
PO = M.Posterior(); BOX, RES = 500.0, 256; kf = 2 * onp.pi / BOX; k1 = onp.fft.fftfreq(RES, 1.0 / RES) * kf; k3 = onp.fft.rfftfreq(RES, 1.0 / RES) * kf; kx, ky, kz = onp.meshgrid(k1, k1, k3, indexing="ij"); km = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2); sel = (km > 0) & (km <= 0.5); selj = jnp.asarray(sel); w = onp.full(km.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
p = M.pack(M.OM_TRUE); sv = onp.asarray(p["sqrt_var"]); c_ = M.build_cosmo(M.OM_TRUE).cosmo; fac = float(c_.Dplus(1.0)) / float(c_.Dplus(0.01)) / 1.0165; modes = jax.jit(lambda G: jax.vmap(lambda g: jnp.fft.rfftn(g)[selj])(G) / RES ** 3); state, channels = FS.make(M)
dL = AV.load_ic(ph) * fac; s = jnp.asarray(onp.fft.irfftn(onp.where(sv > 0, onp.fft.rfftn(dL) / onp.where(sv > 0, sv, 1.0), 0.0), s=M.SHAPE)); spos, ops, pL = state(s, p["sqrt_var"], p["vfac"], p["tab"])
O0 = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_trueic_modes/ph{ph}.npz")["O"]; key = jax.random.PRNGKey(1)
G0 = onp.asarray(modes(channels(spos, ops, pL, 0.0, 0.0, 0.0, key))); print("f_s = 0 vs the deposited channels: max |diff| / rms per channel", onp.array([abs(G0[i] - O0[i]).max() / onp.sqrt((abs(O0[i]) ** 2).mean()) for i in range(5)]), flush=True)
k_, kz_, w_ = km[sel], kz[sel], w[sel]; K = 0.72 + 0.28 * onp.exp(-0.5 * (kz_ * 7.5) ** 2); mu = abs(kz_) / k_
GS = onp.asarray(modes(channels(spos, ops, pL, onp.log(7.5), 0.0, 0.28, key))); GC = O0 * K
for i, nm in enumerate(("1", "delta", "d2", "s2", "lap")):
    print(f"channel {nm}: (sampled x O0*) / |O0|^2 vs K: ", end="")
    for a, b in ((0.1, 0.2), (0.2, 0.3), (0.3, 0.4)):
        q = (k_ > a) & (k_ <= b) & (mu > 0.7); T = (w_[q] * (GS[i][q] * O0[i][q].conj()).real).sum() / (w_[q] * abs(O0[i][q]) ** 2).sum(); print(f"k {a}-{b}: {T:.4f} / {(w_[q] * K[q] * abs(O0[i][q]) ** 2).sum() / (w_[q] * abs(O0[i][q]) ** 2).sum():.4f}; ", end="")
    pr = (w_ * abs(GS[i] - GC[i]) ** 2)[(k_ > 0.1) & (k_ <= 0.3)].sum() / (w_ * abs(GC[i]) ** 2)[(k_ > 0.1) & (k_ <= 0.3)].sum(); print(f"| |sampled - conv|^2 / |conv|^2, k .1-.3: {pr:.3e}", flush=True)
print("channel weights: mean, rms, max |w|:", [(round(float(jnp.mean(o)), 3), round(float(jnp.std(o)), 3), round(float(jnp.abs(o).max()), 1)) for o in ops])
