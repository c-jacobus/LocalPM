"""SAMPLING_RESULTS 9.81 follow-up: the Abacus `sat` HOD galaxy field for more c000 phases, exactly as abacus_tracer_validation.build paints
it (same halo catalogue reader, same HOD and seed rule int(ph)*7 + len(kind), redshift space along z, CIC on the 256^3 grid) but without the
model forwards. -> $R/cosmo3_dm/galdata_sat_ph{PH}.npz (data = T / mean, n_gal, meta). JAX on CPU is fine (one deposit).
    python abacus_hod_sat_only.py PH [PH ...]"""
import json, sys, time
from pathlib import Path
import numpy as onp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import abacus_tracer_validation as AV
import jax.numpy as jnp
from hyppm.paint import deposit_plain
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm")
for ph in sys.argv[1:]:
    t0 = time.time(); M, hx, hv, ps, pn, sp, sv, mp = AV.halo_catalog(ph)
    sg, info = AV.hod_galaxies("sat", M, hx, hv, ps, pn, sp, sv, seed=int(ph) * 7 + len("sat"))
    T = onp.asarray(deposit_plain(jnp.asarray(sg), jnp.ones((len(sg), 1)), AV.RES, AV.BOX, worder=AV.WORDER)); d = T / T.mean()
    print(f"[hod] ph{ph}: {info}; ABSOLUTE data sigma {d.std():.3f} skew {((d - 1) ** 3).mean() / d.std() ** 3:+.2f} max {d.max():.0f}  ({time.time() - t0:.0f}s)", flush=True)
    onp.savez(R / f"galdata_sat_ph{ph}.npz", data=d, n_gal=T.sum(), meta=json.dumps(info))
