"""How far does the N-body leave LPT, step by step? (2026-10-15: LPT as the baseline for where the PM must work.)

The production chunk code as one periodic 512^3 / 1 Gpc/h box on Quijote's real-phase ICs (bench_codes_matched_ic.py
`ours`: CIC, BullFrog; BENCH_AINI / BENCH_NP / BENCH_2LPT0 as there). After every step, each particle's deviation from its
OWN 2LPT trajectory at that step's growth, d = x - (q + D psi_1 + E psi_2) (periodic minimum image), summarised:
rms, percentiles, max, and the fraction of particles beyond 0.25 / 0.5 / 1 / 2 / 4 / 8 cells. Reads:
  * when the N-body starts to matter (the earliest step with a non-negligible deviation tail) -> a late 2LPT start;
  * the fraction of particles LPT still describes per step -> what an LPT-follower scheme could skip;
  * the size of the nonlinear displacement -> the scale of the propagation bound on the chunk buffer.
    python lpt_deviation_stats.py -> results/lpt_deviation_stats[_tag].json
"""
import json
import os
import sys

import numpy as onp

os.environ.setdefault("CH_PM_ORDER", "2")
sys.argv = [sys.argv[0], "none"]
import bench_codes_matched_ic as BC  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)
from hyppm.lightcone import chunk_hmc_mosaic as M  # noqa: E402
from hyppm import driver as DRV  # noqa: E402
from discodj import DiscoDJ  # noqa: E402

RES, BOX, DX = BC.RES, BC.BOX, BC.DX
A_INI, N_P = float(os.environ.get("BENCH_AINI", 1.0 / 128.0)), int(os.environ.get("BENCH_NP", 16))
LPT2 = os.environ.get("BENCH_2LPT0", "0") == "1"
M.N_P, M.A_INI = N_P, A_INI
META = BC.META
kw = dict(Omega_c=META["Omega_m"] - META["Omega_b"], Omega_b=META["Omega_b"], h=META["h"], n_s=META["n_s"], sigma8=META["sigma_8"])
cosmo = DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=kw, precision="double").with_timetables().cosmo
G = M.make_global(RES, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)
CH = M.make_chunk(RES, 0, cosmo, G["sched"], G["src"])
R = CH["raw"]
P1 = jnp.asarray(onp.load(BC.QC / "gp_grid_512.npy").astype(onp.float32).reshape(-1, 3))
P2 = jnp.asarray(onp.load(BC.SPLIT / "psi2_grid_512.npy").astype(onp.float32).reshape(-1, 3))
Q, OWN = jnp.asarray(CH["q_host"]), jnp.asarray(CH["own_host"])
dep = jax.jit(R["lpt_dep"])
lr = jax.jit(lambda d: M.lr.long_range_l0_potential_periodic(d.reshape((RES,) * 3), DX, F=4, alpha=1.8, order=5, n_v=2, n_dc=2))
dens = dep(P1, P2, Q, OWN) - 1.0
phis = [lr(dens[k]) for k in range(N_P)]
del dens
step = jax.jit(lambda x, pi, ph, c: R["step"](x, pi, M.lr.force_from_l0_potential(ph, DX, F=4, order=5), c))
consts = [tuple(float(v) for v in c) for c in R["consts"]]
# the growth at the END of each step (the drift lands there): D_{n+1} from the schedule
D_end = [float(v) for v in G["sched"]["all_D"][1:N_P + 1]]
a_tab = onp.geomspace(A_INI, 1.0, 4000)
D_tab = onp.asarray([float(cosmo.Dplus(a)) for a in a_tab])
E_of = lambda D: float(DRV.growth_E(cosmo, float(onp.interp(D, D_tab, a_tab))))


@jax.jit
def dev_stats(x, D, E):
    d = x - (Q + D * P1 + E * P2)
    d = d - BOX * jnp.round(d / BOX)                      # minimum image
    r = jnp.sqrt(jnp.sum(d.astype(jnp.float64) ** 2, axis=1))
    th = jnp.asarray([0.25, 0.5, 1, 2, 4, 8], jnp.float64) * DX
    return jnp.sqrt(jnp.mean(r ** 2)), jnp.max(r), jnp.mean(r[:, None] > th[None, :], axis=0), r


x, pi = M.driver.initial_state(cosmo, Q, P1, P2 if LPT2 else jnp.zeros_like(P1), A_INI)
x, pi = x.astype(M.DT), pi.astype(M.DT)
rows = []
for k, c in enumerate(consts):
    x, pi = step(x, pi, phis[k], c)
    D = D_end[k]
    rms, mx, frac, r = dev_stats(x, D, E_of(D))
    rn = onp.asarray(r)
    pct = onp.percentile(rn, [50, 90, 99, 99.9])
    a_ = float(onp.interp(D, D_tab, a_tab))
    rows.append(dict(step=k, D=D, z=1 / a_ - 1, rms=float(rms), max=float(mx), p50=pct[0], p90=pct[1], p99=pct[2], p999=pct[3],
                     frac_beyond_cells=dict(zip(["0.25", "0.5", "1", "2", "4", "8"], [float(v) for v in onp.asarray(frac)]))))
    print(f"step {k:2d} z {1 / a_ - 1:6.2f} D {D:.3f}: |x - x_2LPT| rms {float(rms):6.3f} Mpc/h p99 {pct[2]:6.2f} p99.9 {pct[3]:6.2f} "
          f"max {float(mx):6.1f} | beyond 0.5/1/2/4 cells: " + " ".join(f"{float(v):.3f}" for v in onp.asarray(frac)[1:5]), flush=True)
tag = "" if (A_INI == 1 / 128 and N_P == 16 and not LPT2) else f"_a{A_INI:.4g}_n{N_P}{'_2lpt' if LPT2 else '_za'}"
(BC.REPO / "results" / f"lpt_deviation_stats{tag}.json").write_text(json.dumps(dict(a_ini=A_INI, n_p=N_P, start_2lpt=LPT2, dx=DX,
                                                                                    rows=rows), indent=1, default=float))
