"""SAMPLING_RESULTS.md 9.8 item 7 (CPU): the Fisher-expected Omega_m marginal precision of the linear-Gaussian model at fixed sigma_8: sum over real dof of
1/2 (F/(1+F))^2 (dlnP/dOm)^2 (the power-spectrum-shape Fisher with the data weight). Two window brackets:
(a) box-averaged F on every mode; (b) F/f_in on the inside fraction f_in of the modes, 0 elsewhere."""
import os, sys, numpy as np
os.environ.setdefault("JAX_PLATFORMS", "cpu"); sys.path.insert(0, "/global/u1/c/cjacobus/LocalPM")
import jax; jax.config.update("jax_enable_x64", True); import jax.numpy as jnp
from hyppm.inference import heft_common as hc
from discodj import DiscoDJ
RES, BOX, NC = int(os.environ["OM_RES"]), float(os.environ["OM_BOX"]), int(os.environ["OM_NC"]); DX = BOX / RES; f_in = (NC / RES) ** 3
k1 = 2 * np.pi * np.fft.fftfreq(RES, DX); kz = 2 * np.pi * np.fft.rfftfreq(RES, DX)
km = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
wH = np.full(km.shape[-1], 2.0); wH[0] = 1.0; wH[-1] = 1.0; wH = np.broadcast_to(wH, km.shape) * (km > 0)
def P_of(om):
    kw = dict(hc.QUIJOTE_COSMO_KWARGS); kw["Omega_c"] = om - kw["Omega_b"]
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOX, cosmo=kw, precision="double").with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
    return np.where(km > 0, np.asarray(dj.evaluate_linear_ps(1.0, jnp.asarray(np.where(km > 0, km, 1.0)))), 1.0)
om0, h = 0.3175, 0.01
L1 = (np.log(P_of(om0 + h)) - np.log(P_of(om0 - h))) / (2 * h)
F = np.load(sys.argv[1]); Fin = F / f_in
Ka = float((wH * 0.5 * (F / (1 + F)) ** 2 * L1 ** 2).sum()); Kb = float((f_in * wH * 0.5 * (Fin / (1 + Fin)) ** 2 * L1 ** 2).sum())
print(f"{os.path.basename(sys.argv[1])} RES {RES} BOX {BOX} NC {NC} f_in {f_in:.4f}: K_marg (a) {Ka:8.1f} sigma {1/np.sqrt(Ka):.4f} | (b) {Kb:8.1f} sigma {1/np.sqrt(Kb):.4f}")
EDGES = [0, 0.075, 0.125, 0.2, 0.3, 0.4, 0.6, 1.0, 1.61, 9]
for lo, hi in zip(EDGES[:-1], EDGES[1:]):
    sel = (km > lo) & (km <= hi)
    if wH[sel].sum() == 0: continue
    ca = float((wH * 0.5 * (F / (1 + F)) ** 2 * L1 ** 2)[sel].sum()); cb = float((f_in * wH * 0.5 * (Fin / (1 + Fin)) ** 2 * L1 ** 2)[sel].sum())
    print(f"   {lo:5.3f}-{hi:5.3f} N {wH[sel].sum():8.0f} <F_avg> {np.average(F[sel], weights=wH[sel]):9.2f} <dlnP/dOm> {np.average(L1[sel], weights=wH[sel]):+6.2f}  K(a) {ca:7.1f}  K(b) {cb:7.1f}")
