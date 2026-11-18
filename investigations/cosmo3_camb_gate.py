"""SAMPLING_RESULTS 9.59: gate of the differentiable CAMB map, and the true phases rewhitened for it: the true linear field is unchanged except for the amplitude measured against CAMB (1.0165 vs EH's 1.0177), s = delta_L / S_CAMB(theta_true). Writes data_ph{PH}_{HOD}_camb.npz."""
import os, sys, time
import numpy as onp
sys.argv = [sys.argv[0], "import"]; import cosmo3 as C3; import jax, jax.numpy as jnp; M = C3.M; t0 = time.time(); log = M.log
from scipy.interpolate import make_interp_spline
PO, T3, Ut, vgt = C3.build(); th0 = T3.theta_of(M.OM_TRUE); km = M.kgrid(); pos = km > 0; assert T3.camb is not None
log(f"[gate] ABSOLUTE theta_true: omega_m {th0[0]:.5f}, ln 10^10 A_s {th0[1]:.4f} (CAMB's A_s at c000: 3.0364), h {th0[2]:.4f}; sigma_8 back {float(T3.jit_s8(jnp.asarray(th0))):.5f} (0.8079)")
CT = onp.load(os.environ["C3_CAMB"]); lnk = onp.log(CT["k"]); sw = make_interp_spline(CT["W"], CT["lnP"], axis=0, k=3); s8w = make_interp_spline(CT["W"], onp.log(CT["s8"]), axis=0, k=3)
for wm, lnA, h in ((0.1430142, 3.0364, 0.6736), (0.1123, 3.5, 0.68), (0.1234, 3.2, 0.72), (0.161, 2.9, 0.63)):
    th = jnp.asarray([wm, lnA, h]); ref = make_interp_spline(CT["H"], sw(wm), axis=0, k=3)(h); kq = onp.asarray(T3.ku); ref = onp.interp(onp.log(kq), lnk, ref) + lnA - onp.log(2.083e-9 * 1e10); mine = onp.asarray(T3.lnP_camb_u(th)); rs8 = float(onp.exp(make_interp_spline(CT["H"], s8w(wm), axis=0, k=3)(h)) * onp.exp(0.5 * (lnA - onp.log(20.83))))
    log(f"[gate] (1) (omega_m {wm}, lnA {lnA}, h {h}): ln P vs the scipy spline of cosmo3_pk, max |diff| {onp.abs(mine - ref).max():.2e}; sigma_8 {float(T3.jit_s8(th)):.5f} vs {rs8:.5f}")
sE = onp.asarray(PO.p0["sqrt_var"]); sC = onp.asarray(T3.jit_S(jnp.asarray(th0))); r = onp.where(pos, (sC / onp.where(sE > 0, sE, 1.0)) ** 2, 1.0)
edges = [0.02, 0.05, 0.08, 0.11, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0, 2.0]; 
def shell(a):
    return [float(a[(km > l) & (km <= u)].mean()) for l, u in zip(edges[:-1], edges[1:])]
log(f"[gate] (2) P_CAMB / P_EH at the truth, k bands {edges}: {onp.round(shell(r), 4)}")
s = onp.asarray(PO.s_true); Fs = onp.fft.rfftn(s); AMPR = 1.0177 / float(os.environ.get("C3_AMP_CAMB", 1.0165)); Fn = onp.where(pos, Fs * sE / onp.where(sC > 0, sC, 1.0) * AMPR, 0.0); sn = onp.fft.irfftn(Fn, s=M.SHAPE); N3 = M.RES ** 3
log(f"[gate] (3) ABSOLUTE whitened power of the true phases per band (1 = the prior), EH: {onp.round(shell(onp.abs(Fs) ** 2 / N3), 3)}"); log(f"[gate] (3) CAMB: {onp.round(shell(onp.abs(Fn) ** 2 / N3), 3)}"); log(f"[gate] (3) sum s^2 / 2: EH {0.5 * (s ** 2).sum():.0f}, CAMB {0.5 * (sn ** 2).sum():.0f}, a typical draw {0.5 * s.size:.0f}")
dz = onp.load(os.environ["OM_DATA_FILE"]); f = os.environ["OM_DATA_FILE"].replace(".npz", "_camb.npz"); onp.savez(f, data=dz["data"], s=sn); log(f"[gate] wrote {f}")
if os.environ.get("C3_GATE_FD", "1") == "1":       # 9.65: the adjoint-vs-FD check is optional (the re-whitened file is already written above)
    snj = jnp.asarray(sn); th0j = jnp.asarray(th0); u0, (gs, gt) = vgt(snj, th0j); gt = onp.asarray(gt); log(f"[gate] (4) U(true phases, truth) CAMB {float(u0):.1f}; dU/dtheta {onp.round(gt, 2)}; Stein-like s . g / N {float(jnp.sum(snj * gs)) / s.size:.4f}")
    for i, hs in enumerate(((1e-3, 3e-4), (3e-3, 1e-3), (3e-3, 1e-3))):
        for h_ in hs:
            e = onp.zeros(3); e[i] = h_; fd = (float(Ut(snj, th0j + e)) - float(Ut(snj, th0j - e))) / (2 * h_); log(f"[gate] (4) dU/d{C3.NAMES[i]}, h {h_}: FD {fd:.3f} adjoint {gt[i]:.3f} rel {abs(fd / gt[i] - 1):.1e}")
log(f"[gate] done ({time.time() - t0:.0f}s)")
