"""SAMPLING_RESULTS 9.48: CAMB's linear spectrum (the JaxCosmo env's install, as ATLAS uses it): c000 for the gate against Abacus's IC power, and a (omega_m, h) table of ln(P_CAMB shape) for the correction to EH.
Run with the JaxCosmo python, no JAX:  python camb_vs_ic.py  ->  $PSCRATCH/hyppm_runs/cosmo3_pk_sat/camb_{c000,table}.npz"""
import time
import numpy as onp
import camb
D = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat"; OB, OC, ONUH2, NS, AS = 0.02237, 0.12, 0.0006442, 0.9649, 2.083e-9
KH = onp.geomspace(1e-4, 15.0, 1500)


def pk(omega_m, h, var="delta_tot"):
    """P(k, z = 0) in (Mpc/h)^3 at A_s = AS, massive neutrino fixed at c000's, omega_cdm taking the rest of omega_m."""
    pars = camb.CAMBparams(); pars.set_cosmology(H0=100 * h, ombh2=OB, omch2=omega_m - OB - ONUH2, mnu=0.06, num_massive_neutrinos=1, nnu=3.046, tau=0.0544); pars.InitPower.set_params(As=AS, ns=NS)
    pars.set_matter_power(redshifts=[0.0], kmax=20.0); pars.NonLinear = camb.model.NonLinear_none
    R = camb.get_results(pars); k_, _, p_ = R.get_matter_power_spectrum(minkh=1e-4, maxkh=15.0, npoints=1500, var1=var, var2=var)
    return k_, p_[0], float(R.get_sigma8()[0])


t0 = time.time(); w0 = OB + OC + ONUH2; h0 = 0.6736
out = {}
for v in ("delta_tot", "delta_nonu"):
    k_, p_, s8 = pk(w0, h0, v); out[f"k"] = k_; out[f"P_{v}"] = p_; out["s8"] = s8
onp.savez(f"{D}/camb_c000.npz", **out); print(f"c000: CAMB sigma_8 {out['s8']:.5f}  ({time.time() - t0:.0f}s)", flush=True)
W = onp.linspace(0.085, 0.235, 13); H = onp.linspace(0.54, 0.86, 9); T = onp.empty((len(W), len(H), 1500)); S = onp.empty((len(W), len(H)))
for i, w_ in enumerate(W):
    for j, h_ in enumerate(H):
        k_, p_, s8 = pk(float(w_), float(h_), "delta_tot"); T[i, j] = onp.log(p_); S[i, j] = s8
    print(f"table row {i + 1}/{len(W)} ({time.time() - t0:.0f}s)", flush=True)
onp.savez(f"{D}/camb_table.npz", k=k_, W=W, H=H, lnP=T, s8=S); print("done", flush=True)
