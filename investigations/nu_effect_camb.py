"""SAMPLING_RESULTS 9.63: how much do c000's massive neutrinos (one, 0.06 eV, omega_nu 0.000644) change what our model compares with Abacus? Run with the JaxCosmo python (CAMB), CPU.
Abacus evolves CDM + baryons as particles with the neutrinos a smooth, non-clustering background (header Omega_Smooth 0.00142, ZD_f_cluster 0.9955); its z = 0.2 field is the cb field. Our forward evolves ALL of Omega_m as clustering
matter, normalised by sigma_8 of the TOTAL linear power (the CAMB delta_tot table). So the linear-scale mismatch is P_cb / P_tot, plus the growth-rate difference for RSD. -> results/nu_effect_camb.npz"""
import numpy as onp, camb
OB, OC, ONU, NS, AS, H = 0.02237, 0.12, 0.0006442, 0.9649, 2.083e-9, 0.6736; KH = onp.geomspace(1e-3, 2.0, 400)
def run(mnu, zs=(0.0, 0.19, 0.2, 0.21)):
    p = camb.CAMBparams(); oc = OC if mnu > 0 else OC + ONU
    p.set_cosmology(H0=100 * H, ombh2=OB, omch2=oc, mnu=mnu, num_massive_neutrinos=1 if mnu > 0 else 0, nnu=3.046, tau=0.0544); p.InitPower.set_params(As=AS, ns=NS); p.set_matter_power(redshifts=list(zs), kmax=10.0); p.NonLinear = camb.model.NonLinear_none
    R = camb.get_results(p); out = {}
    for v in ("delta_tot", "delta_nonu"):
        k, z, P = R.get_matter_power_spectrum(minkh=1e-3, maxkh=2.0, npoints=400, var1=v, var2=v); out[v] = {round(zz, 3): onp.interp(KH, k, P[i]) for i, zz in enumerate(z)}
    return out, R.get_sigma8_0(), R
m, s8m, Rm = run(0.06); z0, s80, R0 = run(0.0)
r_cb_tot = m["delta_nonu"][0.2] / m["delta_tot"][0.2]
f = lambda d: -(onp.log(d[0.21]) - onp.log(d[0.19])) / (2 * onp.log(1.21 / 1.19)) * 0.5 * (1.2 / 1.0)    # f = dlnD/dlna = -dlnD/dln(1+z); P ~ D^2
fcb = -(0.5 * (onp.log(m["delta_nonu"][0.21]) - onp.log(m["delta_nonu"][0.19]))) / (onp.log(1.21) - onp.log(1.19)); ftot = -(0.5 * (onp.log(m["delta_tot"][0.21]) - onp.log(m["delta_tot"][0.19]))) / (onp.log(1.21) - onp.log(1.19)); f0 = -(0.5 * (onp.log(z0["delta_tot"][0.21]) - onp.log(z0["delta_tot"][0.19]))) / (onp.log(1.21) - onp.log(1.19))
s8cb = float(onp.sqrt(onp.trapezoid(m["delta_nonu"][0.0] * KH ** 2 * (3 * (onp.sin(8 * KH) - 8 * KH * onp.cos(8 * KH)) / (8 * KH) ** 3) ** 2, KH) / (2 * onp.pi ** 2))); s8t = float(onp.sqrt(onp.trapezoid(m["delta_tot"][0.0] * KH ** 2 * (3 * (onp.sin(8 * KH) - 8 * KH * onp.cos(8 * KH)) / (8 * KH) ** 3) ** 2, KH) / (2 * onp.pi ** 2)))
print(f"sigma_8 at z = 0: tot {s8t:.5f} (CAMB {s8m:.5f}; c000 0.8079), cb {s8cb:.5f} (Abacus header's cb normalisation 0.81243); ratio {s8cb / s8t:.5f}")
for kk in (0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5):
    i = onp.argmin(abs(KH - kk)); print(f"k {kk:5.3f}: P_cb / P_tot (z 0.2) {r_cb_tot[i]:.5f}; f_cb {fcb[i]:.4f} f_tot {ftot[i]:.4f} f(massless, same omega_m) {f0[i]:.4f}; P_tot(mnu) / P_tot(0) at equal A_s {m['delta_tot'][0.2][i] / z0['delta_tot'][0.2][i]:.4f}")
onp.savez("/global/u1/c/cjacobus/LocalPM/results/nu_effect_camb.npz", k=KH, r_cb_tot=r_cb_tot, fcb=fcb, ftot=ftot, f0=f0)
