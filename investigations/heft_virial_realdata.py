"""SAMPLING_RESULTS 9.76: the REAL-space Abacus sat HOD galaxy field of each box, the same galaxies as abacus_tracer_val's T_sat (same seed
ph * 7 + 3, abacus_pgd_test.hod_galaxies_both), CIC on 256^3 -> heft_virial/realT_ph{PH}.npz; checks its redshift-space twin against T_sat."""
import sys, os, time
from pathlib import Path
import numpy as onp
os.environ.setdefault("JAX_PLATFORMS", "cpu")
ph = sys.argv[1]; sys.argv = [sys.argv[0]]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax.numpy as jnp
import abacus_tracer_validation as AV
from abacus_pgd_test import hod_galaxies_both
from hyppm.paint import deposit_plain
t0 = time.time(); M_, hx, hv, ps, pn, sp, sv, mp = AV.halo_catalog(ph)
gx, gs = hod_galaxies_both("sat", M_, hx, hv, ps, pn, sp, sv, seed=int(ph) * 7 + 3)
dep = lambda p: onp.asarray(deposit_plain(jnp.asarray(p, jnp.float64), jnp.ones((p.shape[0], 1)), 256, 500.0, worder=AV.WORDER))
Tr, Ts = dep(gx), dep(gs); T0 = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val/ph{ph}.npz")["T_sat"]
out = Path("/pscratch/sd/c/cjacobus/hyppm_runs/heft_virial") / f"realT_ph{ph}.npz"; onp.savez(str(out) + ".tmp.npz", T_real=Tr); os.replace(str(out) + ".tmp.npz", out)
print(f"[real] ph{ph}: {len(gx)} galaxies; redshift-space twin vs T_sat max |diff| {onp.abs(Ts - T0).max():.2e} (sum {T0.sum():.0f}); ABSOLUTE real-space delta sigma {(Tr / Tr.mean() - 1).std():.3f} ({time.time() - t0:.0f}s)", flush=True)
