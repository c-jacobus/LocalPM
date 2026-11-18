"""SAMPLING_RESULTS 9.51 step 1: true-IC channels under sampled FoG kernels, per box.  python abacus_fog_scan.py W NW PHASEFILE KERNELFILE  (GPU; env abacus_heft_chain_env.sh, OM_FS=0, OM_ABA_AMP) -> $PSCRATCH/hyppm_runs/abacus_fog_scan/ph<P>_k<key>.npz (modes k <= 0.5). KERNELFILE lines: key ln_sigma_1 beta f_s."""
import os, sys, time
from pathlib import Path
import numpy as onp
W, NW, PF, KF = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]; sys.argv = sys.argv[:1]; os.environ["OM_PARAM"] = "whitened"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax, jax.numpy as jnp
import omega_hmc_open as M, abacus_tracer_validation as AV, fog_sampled as FS
DRAW = int(os.environ.get("FS_DRAW", 0)); SFX = f"_d{DRAW}" if DRAW else ""   # a second displacement draw: g1 - g2 is the self term alone
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_fog_scan"); OUT.mkdir(exist_ok=True); PO = M.Posterior(); t0 = time.time(); AMP = float(os.environ["OM_ABA_AMP"]); BOX, RES = 500.0, 256
kf = 2 * onp.pi / BOX; k1 = onp.fft.fftfreq(RES, 1.0 / RES) * kf; k3 = onp.fft.rfftfreq(RES, 1.0 / RES) * kf; km = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2); selj = jnp.asarray((km > 0) & (km <= 0.5))
p = M.pack(M.OM_TRUE); sv = onp.asarray(p["sqrt_var"]); c_ = M.build_cosmo(M.OM_TRUE).cosmo; fac = float(c_.Dplus(1.0)) / float(c_.Dplus(0.01)) / AMP; modes = jax.jit(lambda G: jax.vmap(lambda g: jnp.fft.rfftn(g)[selj])(G) / RES ** 3); state, channels = FS.make(M)
KS = [l.split() for l in open(KF) if l.strip()]; phs = [l.strip() for l in open(PF) if l.strip()][W::NW]
for n, ph in enumerate(phs):
    todo = [k for k in KS if not (OUT / f"ph{ph}_k{k[0]}{SFX}.npz").exists()]
    if not todo:
        continue
    dL = AV.load_ic(ph) * fac; s = jnp.asarray(onp.fft.irfftn(onp.where(sv > 0, onp.fft.rfftn(dL) / onp.where(sv > 0, sv, 1.0), 0.0), s=M.SHAPE)); spos, ops, pL = state(s, p["sqrt_var"], p["vfac"], p["tab"])
    if n == 0:
        print(f"[scan] worker {W} p_L: std {float(pL.std()):.3f} max {float(pL.max()):.2f}; ABSOLUTE at ph{ph}: sigma_8 of delta_L via the box {float(dL.std()):.3f} (std)", flush=True)
    for k in todo:
        key = jax.random.PRNGKey(int(ph) * 1000 + 977 * DRAW); G = channels(spos, ops, pL, float(k[1]), float(k[2]), float(k[3]), key); f = OUT / f"ph{ph}_k{k[0]}{SFX}"
        onp.savez(str(f) + ".tmp.npz", O=onp.asarray(modes(G))); os.replace(str(f) + ".tmp.npz", str(f) + ".npz")
    print(f"[scan] worker {W}: {n + 1}/{len(phs)} ph{ph} {len(todo)} kernels ({time.time() - t0:.0f}s)", flush=True)
print(f"[scan] worker {W} done ({time.time() - t0:.0f}s)", flush=True)
