"""SAMPLING_RESULTS.md 9.17: score the joint chains' latest PHYSICAL-coordinate snapshots (snap_*.npz; state.npz holds the sheared
coordinates) on the target, at their own Omega_m and at the truth's, against U(s_true, Omega_m) -- is the target itself pulling
Omega_m up once the phases can move (a prior-volume / degeneracy effect), or is it the sampler?
    OM_... python omega_chain_u_check.py TAG [N_CHAINS=4] [N_SNAPS=2]"""
import os
import sys
from pathlib import Path

import numpy as onp

tag = sys.argv[1]; nch = int(sys.argv[2]) if len(sys.argv) > 2 else 4; nsn = int(sys.argv[3]) if len(sys.argv) > 3 else 2
sys.argv = sys.argv[:1]
import jax.numpy as jnp
import omega_hmc_open as OH

D = Path("/pscratch/sd/c/cjacobus/hyppm_runs") / f"omega_hmc_{tag}"
PO = OH.Posterior()
for om in (OH.OM_TRUE, 0.40, 0.50, 0.66):
    print(f"U(s_true, Om={om}) = {PO.U(PO.s_true, om):.1f}", flush=True)
for c in range(nch):
    d = D / f"chain{c}"
    snaps = sorted(f for f in os.listdir(d) if f.startswith("snap_") and f.endswith(".npz"))
    for f in snaps[-nsn:]:
        z = onp.load(d / f)
        s = jnp.asarray(z["s"], jnp.float64); om = float(z["om"])
        print(f"chain {c} {f}: Om {om:.4f}  U(s, Om) {PO.U(s, om):.1f}  U(s, Om_true) {PO.U(s, OH.OM_TRUE):.1f}  "
              f"|s|^2/N {float(jnp.mean(s * s)):.4f}", flush=True)
