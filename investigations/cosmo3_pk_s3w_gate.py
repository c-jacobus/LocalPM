"""SAMPLING_RESULTS 9.68 gate for the S3 width factors (omega_hmc_open s3_channels(wf), tab["s3_wf"]): on ph3001's true phases at the truth,
(a) wf absent vs wf = 1 at every level: the satellite channels agree to the tap kernel's reach (3 sigma -> 3 sigma x OM_S3W_MAX), the central and
matter channels bit-identically; (b) wf = 1.5 / 0.7 changes ONLY the satellite channels, in the expected direction (P2 of each satellite channel
falls for wider widths); (c) one evaluation's time and GPU memory. Run with the S3 P(k) env (as the fixedscan)."""
import os, sys, time, subprocess
import numpy as onp
sys.argv = [sys.argv[0], "import"]; import cosmo3 as C3; import jax, jax.numpy as jnp; M = C3.M; log = M.log
R = "/pscratch/sd/c/cjacobus/hyppm_runs"; PO, T3, Ut, vgt = C3.build(); th0 = T3.theta_of(M.OM_TRUE); Sc, vf, tb = T3.pack(jnp.asarray(th0))
s = jnp.asarray(onp.load(f"{R}/abacus_heft_fixed_a1.0177/data_ph3001_sat_camb.npz")["s"].astype(onp.float64))
gpu = lambda: subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0")], capture_output=True, text=True).stdout.strip()
t0 = time.time(); G0 = onp.asarray(M.GALAXY_CH(s, Sc, vf, tb)); log(f"[s3w] held widths: {G0.shape}, {time.time() - t0:.1f}s, GPU {gpu()}")
ones = jnp.ones(10); t0 = time.time(); G1 = onp.asarray(M.GALAXY_CH(s, Sc, vf, dict(tb, s3_wf=ones))); log(f"[s3w] wf = 1 (traced taps, static reach): {time.time() - t0:.1f}s, GPU {gpu()}")
t0 = time.time(); G1b = onp.asarray(M.GALAXY_CH(s, Sc, vf, dict(tb, s3_wf=ones * 1.0))); log(f"[s3w] second wf = 1 call (compiled): {time.time() - t0:.1f}s")
rel = lambda a, b: float(onp.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))
log("[s3w] (a) wf = 1 vs held, per channel (3 central, 3 satellite, matter): " + " ".join(f"{rel(G1[i], G0[i]):.1e}" for i in range(7)))
km = M.kgrid(); kz = onp.fft.rfftfreq(M.RES, 1.0 / M.RES) * 2 * onp.pi / M.BOX; mu2 = onp.where(km > 0, (kz[None, None, :] / onp.where(km > 0, km, 1.0)) ** 2, 0.0); L2 = 0.5 * (3 * mu2 - 1)
sh = (km > 0.2) & (km <= 0.3)
def p02(g):
    F = onp.abs(onp.fft.rfftn(g)) ** 2; return float(F[sh].mean()), float((F * L2)[sh].mean() * 5)
for wf in (1.5, 0.7):
    Gw = onp.asarray(M.GALAXY_CH(s, Sc, vf, dict(tb, s3_wf=ones * wf)))
    log(f"[s3w] (b) wf = {wf}: central / matter channels vs held " + " ".join(f"{rel(Gw[i], G0[i]):.1e}" for i in (0, 1, 2, 6)) + "; satellite channels rel change " + " ".join(f"{rel(Gw[i], G0[i]):.3f}" for i in (3, 4, 5))
        + "; satellite (P0, P2) at k 0.2-0.3, held -> wf: " + " ".join(f"[{p02(G0[i])[0]:.3g},{p02(G0[i])[1]:+.3g} -> {p02(Gw[i])[0]:.3g},{p02(Gw[i])[1]:+.3g}]" for i in (3, 4, 5)))
wl = jnp.asarray(onp.exp(0.0 + 0.5 * (onp.arange(4, 14) - 8.5) / 4.5)); Gs = onp.asarray(M.GALAXY_CH(s, Sc, vf, dict(tb, s3_wf=wl)))
log(f"[s3w] (b') slope w1 = 0.5 (factors {onp.round(onp.asarray(wl), 2)}): satellite channels rel change " + " ".join(f"{rel(Gs[i], G0[i]):.3f}" for i in (3, 4, 5)) + f"; GPU {gpu()}")
