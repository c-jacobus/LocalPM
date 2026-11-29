"""CAMB linear-spectrum table for the QUIJOTE fiducial's fixed parameters (SAMPLING_RESULTS 9.171): Omega_b = 0.049 (omega_b = 0.049 h_fid^2 held), n_s = 0.9624,
massless neutrinos; a (omega_m, h) table of ln P(k, z = 0) at A_s = 2.083e-9 and its sigma_8, the format cosmo3.py reads through C3_CAMB (camb_vs_ic.py).
Run with the JaxCosmo python:  python camb_table_quijote.py -> $PSCRATCH/hyppm_runs/cosmo3_pk_sat/camb_table_quijote.npz"""
import time
import numpy as onp
import camb
D = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat"; OB, NS, AS = 0.049 * 0.6711 ** 2, 0.9624, 2.083e-9


def pk(omega_m, h):
    pars = camb.CAMBparams(); pars.set_cosmology(H0=100 * h, ombh2=OB, omch2=omega_m - OB, mnu=0.0, num_massive_neutrinos=0, nnu=3.046, tau=0.0544); pars.InitPower.set_params(As=AS, ns=NS)
    pars.set_matter_power(redshifts=[0.0], kmax=20.0); pars.NonLinear = camb.model.NonLinear_none
    R = camb.get_results(pars); k_, _, p_ = R.get_matter_power_spectrum(minkh=1e-4, maxkh=15.0, npoints=1500); return k_, p_[0], float(R.get_sigma8()[0])


t0 = time.time(); W = onp.linspace(0.085, 0.235, 13); H = onp.linspace(0.54, 0.86, 9); T = onp.empty((len(W), len(H), 1500)); S = onp.empty((len(W), len(H)))
for i, w_ in enumerate(W):
    for j, h_ in enumerate(H):
        k_, p_, s8 = pk(float(w_), float(h_)); T[i, j] = onp.log(p_); S[i, j] = s8
    print(f"table row {i + 1}/{len(W)} ({time.time() - t0:.0f}s)", flush=True)
kf, pf, sf = pk(0.3175 * 0.6711 ** 2, 0.6711); lnA = float(onp.log(AS * 1e10) + 2 * onp.log(0.834 / sf))
onp.savez(f"{D}/camb_table_quijote.npz", k=k_, W=W, H=H, lnP=T, s8=S, lnA_fid=lnA, s8_fid_at_ref=sf); print(f"done; fiducial sigma_8 at the reference A_s {sf:.5f} -> ln(1e10 A_s) for sigma_8 = 0.834: {lnA:.6f}", flush=True)
