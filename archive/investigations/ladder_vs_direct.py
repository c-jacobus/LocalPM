"""Gate L5 (DESIGN_ladder_and_painting.md sec 4): ladder MAP vs direct MAP at the final config.

Same data, same noise realization, same final band, same iteration budget, same cold-start seed
convention. Compares the two on the metrics that are actually comparable:

  * per-shell `cos(dphi)` of the recovered INITIAL field -- the primary phase metric, and
    independent of which bias coefficients each arm ended up using;
  * cost-weighted forward-model evaluations (sec 3.5/L5's own metric) and wall clock.

`-lnP` is NOT compared across the arms. The ladder's final rung runs under sec 3.4's REFIT
coefficients while the direct arm runs under the nominal ones, so the two objectives are not the
same function and their values are not commensurable. Saying so is cheaper than pretending.
"""
import json
from pathlib import Path

import numpy as onp

L = json.loads(Path("/pscratch/sd/c/cjacobus/hyppm_runs/ladder_rsd_movie/meta.json").read_text())
D = json.loads(Path("/pscratch/sd/c/cjacobus/hyppm_runs/ladder_rsd_movie_direct/meta.json"
                    ).read_text())

ke = L["k_edges"]
cl = onp.asarray(L["meta"][-1]["cos"])
cd = onp.asarray(D["meta"][-1]["cos"])
print("=== Gate L5: (N_s,N_g) ladder vs direct solve at the final config ===")
print(f"    same mock, same noise, same final band k_max={L['rungs'][-1]['k_max']:.4f}, "
      f"same budget (210 iterations), same cold-start seed")
print(f"\n    {'shell [h/Mpc]':>16} {'ladder':>10} {'direct':>10} {'ladder-direct':>15}")
for s in range(len(cl)):
    print(f"    {ke[s]:6.3f}-{ke[s+1]:6.3f}  {cl[s]:+10.4f} {cd[s]:+10.4f} "
          f"{cl[s]-cd[s]:+15.4f}")
nl = sum((r["n_f_eval"] + 3.0 * r["n_grad_eval"]) * r["rel_cost_per_eval"] for r in L["rungs"])
nd = sum((r["n_f_eval"] + 3.0 * r["n_grad_eval"]) * r["rel_cost_per_eval"] for r in D["rungs"])
print(f"\n    cost-weighted forward-model evaluations: ladder {nl:.1f}, direct {nd:.1f}"
      f"  -> {nl/nd:.4f}x   (Gate L5 bar: < 0.5x)")
print(f"    wall clock: ladder {L['wall_s']:.0f}s, direct {D['wall_s']:.0f}s "
      f"-> {L['wall_s']/D['wall_s']:.3f}x")
print(f"    (wall-clock advantage is SMALLER than the cost-weighted one because the coarse "
      f"rungs\n     are dominated by fixed per-iteration overhead -- python dispatch over the "
      f"n_q=7 deposit\n     loop and the fine-grid diagnostics -- not by the forward model they "
      f"are meant to cheapen.)")
print(f"\n    direct arm per-rung: " + "; ".join(
    f"N_g={r['n_g']} {r['n_f_eval']}f+{r['n_grad_eval']}g, f {r['f_entry']:.3e}->{r['f_exit']:.3e}"
    for r in D["rungs"]))
