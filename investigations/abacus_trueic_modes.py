"""SAMPLING_RESULTS 9.49: true-IC HEFT channels (FoG off) and the real-HOD field, per Abacus small box, at the true cosmology: the modes at k <= 0.5.  python abacus_trueic_modes.py W NW PHASEFILE  (GPU; env abacus_heft_chain_env.sh, OM_FS=0, OM_ABA_AMP)
 -> $PSCRATCH/hyppm_runs/abacus_trueic_modes/{meta,ph<P>}.npz. Whitening by the EH S_k is undone by the forward, so delta_L is Abacus's own at any input spectrum."""
import os, sys, time
from pathlib import Path
import numpy as onp
W, NW, PF = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; sys.argv = sys.argv[:1]; os.environ["OM_PARAM"] = "whitened"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax, jax.numpy as jnp
import omega_hmc_open as M, abacus_tracer_validation as AV
from hyppm.paint import deposit_plain
assert float(os.environ["OM_FS"]) == 0.0
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_trueic_modes"); OUT.mkdir(exist_ok=True); PO = M.Posterior(); BOX, RES, KS = 500.0, 256, 0.5; t0 = time.time(); AMP = float(os.environ["OM_ABA_AMP"])
kf = 2 * onp.pi / BOX; k1 = onp.fft.fftfreq(RES, 1.0 / RES) * kf; k3 = onp.fft.rfftfreq(RES, 1.0 / RES) * kf; kx, ky, kz = onp.meshgrid(k1, k1, k3, indexing="ij"); km = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2); w = onp.full(km.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0; sel = (km > 0) & (km <= KS); selj = jnp.asarray(sel)
if W == 0:
    onp.savez(OUT / "meta.npz", k=km[sel], kz=kz[sel], w=w[sel])
p = M.pack(M.OM_TRUE); sv = onp.asarray(p["sqrt_var"]); c_ = M.build_cosmo(M.OM_TRUE).cosmo; fac = float(c_.Dplus(1.0)) / float(c_.Dplus(0.01)) / AMP; modes = jax.jit(lambda G: jax.vmap(lambda g: jnp.fft.rfftn(g)[selj])(G) / RES ** 3)
ph_all = [l.strip() for l in open(PF) if l.strip()][W::NW]
for n, ph in enumerate(ph_all):
    f = OUT / f"ph{ph}.npz"
    if f.exists():
        continue
    dL = AV.load_ic(ph) * fac; s = jnp.asarray(onp.fft.irfftn(onp.where(sv > 0, onp.fft.rfftn(dL) / onp.where(sv > 0, sv, 1.0), 0.0), s=M.SHAPE))
    G = M.GALAXY_CH(s, p["sqrt_var"], p["vfac"], p["tab"]); O = onp.asarray(modes(G)); m = onp.asarray(jnp.mean(G, axis=(1, 2, 3)))
    Mh, hx, hv, ps, pn, sp, sv_, mp = AV.halo_catalog(ph); sg, info = AV.hod_galaxies("sat", Mh, hx, hv, ps, pn, sp, sv_, seed=int(ph) * 7 + 3)
    T = onp.asarray(deposit_plain(jnp.asarray(sg), jnp.ones((len(sg), 1)), RES, BOX, worder=AV.WORDER)).astype(onp.float64); d = T / T.mean() - 1.0
    onp.savez(str(f) + ".tmp.npz", O=O, m=m, T=(onp.fft.rfftn(d) / RES ** 3)[sel], n=float(T.sum())); os.replace(str(f) + ".tmp.npz", f)
    if n % 5 == 0:
        print(f"[modes] worker {W}: {n + 1}/{len(ph_all)} ({time.time() - t0:.0f}s)", flush=True)
print(f"[modes] worker {W} done ({time.time() - t0:.0f}s)", flush=True)
