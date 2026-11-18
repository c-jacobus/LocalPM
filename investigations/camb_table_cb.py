"""SAMPLING_RESULTS 9.74: the CAMB (omega_m, h) table of camb_vs_ic.py, but lnP = the CB (cdm + baryon, `delta_nonu`) linear power at z = 0
-- what Abacus evolves as particles (its neutrinos are a smooth background) -- with s8 = sigma_8 of the TOTAL matter (so theta's derived
sigma_8 keeps its usual meaning, and Theta3.theta_of puts the truth at c000's A_s). Same grid as camb_table.npz. JaxCosmo python, CPU.
    python camb_table_cb.py  ->  $PSCRATCH/hyppm_runs/cosmo3_pk_sat/camb_table_cb.npz"""
import time
import numpy as onp
import camb
D = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat"; OB, ONUH2, NS, AS = 0.02237, 0.0006442, 0.9649, 2.083e-9


def pk(omega_m, h):
    p = camb.CAMBparams(); p.set_cosmology(H0=100 * h, ombh2=OB, omch2=omega_m - OB - ONUH2, mnu=0.06, num_massive_neutrinos=1, nnu=3.046, tau=0.0544)
    p.InitPower.set_params(As=AS, ns=NS); p.set_matter_power(redshifts=[0.0], kmax=20.0); p.NonLinear = camb.model.NonLinear_none
    R = camb.get_results(p); k_, _, pc = R.get_matter_power_spectrum(minkh=1e-4, maxkh=15.0, npoints=1500, var1="delta_nonu", var2="delta_nonu")
    return k_, pc[0], float(R.get_sigma8()[0])


t0 = time.time(); W = onp.linspace(0.085, 0.235, 13); H = onp.linspace(0.54, 0.86, 9); T = onp.empty((len(W), len(H), 1500)); S = onp.empty((len(W), len(H)))
for i, w_ in enumerate(W):
    for j, h_ in enumerate(H):
        k_, p_, s8 = pk(float(w_), float(h_)); T[i, j] = onp.log(p_); S[i, j] = s8
    print(f"row {i + 1}/{len(W)} ({time.time() - t0:.0f}s)", flush=True)
onp.savez(f"{D}/camb_table_cb.npz", k=k_, W=W, H=H, lnP=T, s8=S, var="delta_nonu", s8_var="delta_tot"); print("done", flush=True)
