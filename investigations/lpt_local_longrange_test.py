"""Can the long range come from LPT LOCALLY, with no Poisson solve? (2026-10-15, user: "LPT should enable absolute
parallelism"). The production long range (GRAVITY_SPLIT_RESULTS "Long range from the analytic 2LPT field") deposits the
2LPT particles x = q + D psi_1 + E psi_2 at each step's source epoch, Gaussian-smooths the density at sigma = alpha h_lo =
1.8 x 7.8125 = 14.06 Mpc/h and solves Poisson on the global periodic L0 grid -- the one global elliptic solve left in the
forward model. 2LPT also gives every particle's ACCELERATION analytically, a = D psi_1 + c2 psi_2 (c2 = E - D^2 from the
2LPT growth equation; its sign is checked empirically here), so the long-range force G_sigma * F can be built from a local
mass-weighted deposit of a, smoothed with the same Gaussian (reach ~4 sigma = 56 Mpc/h < the chunk buffer): no Poisson
solve, no global grid, no reduction.

Single periodic 512^3 / 1 Gpc/h box on Quijote's real-phase ICs (the bench_codes_matched_ic.py `ours` arm, CIC, 16
BullFrog steps), both arms evolved to z = 0:
    A: production -- force_from_l0_potential(long_range_l0_potential_periodic(2LPT density))
    B: local LPT  -- G_sigma * [CIC(a) / CIC(1)] (both deposits pre-smoothed by a 1-cell Gaussian, so empty cells divide safely)
Writes the force-field comparison at three epochs and the z = 0 fields (via bench_codes_matched_ic.save_result, tags
ours_cic_n16_lrA / _lrB) -> python bench_codes_matched_ic.py compare scores them against Quijote.
    CH_PM_ORDER=2 python lpt_local_longrange_test.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

os.environ.setdefault("CH_PM_ORDER", "2")
sys.argv = [sys.argv[0], "none"]
import bench_codes_matched_ic as BC  # noqa: E402  (shared analysis + output)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)
from hyppm.lightcone import chunk_hmc_mosaic as M  # noqa: E402
from discodj import DiscoDJ  # noqa: E402

RES, BOX, DX = BC.RES, BC.BOX, BC.DX
A_INI, N_P = 1.0 / 128.0, 16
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
n = RES ** 3
ch = min(n, 2 ** 21)
SIG = 1.8 * 4 * DX
SRC = [tuple(map(float, s)) for s in G["src"]]

k1 = 2 * onp.pi * onp.fft.fftfreq(RES, DX)
kz = 2 * onp.pi * onp.fft.rfftfreq(RES, DX)
K2 = jnp.asarray((k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2).astype(onp.float32))
gauss = lambda s: jnp.exp(-0.5 * K2 * s ** 2)
GS, G0 = gauss(SIG), gauss(DX)


# every big array is an ARGUMENT (closure constants are baked into the executable: >2 GB protobuf)
@jax.jit
def _force_A(D, E, P1, P2, Q, OWN):
    """production: L0 Poisson of the Gaussian-smoothed 2LPT density, prolonged + 4th-order gradient."""
    rho = M.scatter_multi_scan(Q + D * P1 + E * P2, OWN.reshape(-1, 1), RES, BOX, ch)[0].reshape((RES,) * 3)
    phi = M.lr.long_range_l0_potential_periodic(rho - 1.0, DX, F=4, alpha=1.8, order=5, n_v=2, n_dc=2)
    return M.lr.force_from_l0_potential(phi, DX, F=4, order=5).astype(M.DT)


@jax.jit
def _force_B(D, E, c2, P1, P2, Q, GS, G0):
    """local LPT: G_sigma * (mass-weighted 2LPT acceleration). CIC deposits (order 2), 1-cell pre-smoothing."""
    x = Q + D * P1 + E * P2
    a = D * P1 + c2 * P2
    num = M.scatter_multi_scan(x, a, RES, BOX, ch, 2)                       # (3, n)
    den = M.scatter_multi_scan(x, jnp.ones((n, 1), M.DT), RES, BOX, ch, 2)  # (1, n)
    sm = lambda f, w: jnp.fft.irfftn(jnp.fft.rfftn(f.reshape((RES,) * 3)) * w, s=(RES,) * 3)
    d = sm(den[0], G0)
    Fe = jnp.stack([sm(num[i], G0) / d for i in range(3)])
    return jnp.stack([sm(Fe[i], GS) for i in range(3)]).astype(M.DT)


force_A = lambda D, E: _force_A(D, E, P1, P2, Q, OWN)
force_B = lambda D, E, c2: _force_B(D, E, c2, P1, P2, Q, GS, G0)


def shell_err(FA, FB):
    """per |k| shell: sum |F_B - F_A|^2 / sum |F_A|^2 over the 3 components (aggregate first, then ratio)."""
    edges = [0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3]
    Kn = onp.sqrt(onp.asarray(K2))
    wH = onp.full(Kn.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    num = onp.zeros(len(edges) - 1); den = onp.zeros(len(edges) - 1)
    for i in range(3):
        a = onp.fft.rfftn(onp.asarray(FA[i], onp.float64)); b = onp.fft.rfftn(onp.asarray(FB[i], onp.float64))
        for j, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            s = (Kn > lo) & (Kn <= hi)
            num[j] += (wH * abs(b - a) ** 2)[s].sum(); den[j] += (wH * abs(a) ** 2)[s].sum()
    return {f"{lo}-{hi}": float(nu / de) for lo, hi, nu, de in zip(edges[:-1], edges[1:], num, den)}


rec = dict(sigma=SIG, epochs=[], sign_check={})
# ---- the second-order coefficient: E - D^2 (2LPT growth equation) vs E + D^2 vs 0, at the LAST epoch (largest 2nd order)
D, E = SRC[-1]
FA = force_A(D, E)
for lab, c2 in (("E-D^2", E - D * D), ("E+D^2", E + D * D), ("0", 0.0)):
    rec["sign_check"][lab] = dict(c2=c2, err=shell_err(FA, force_B(D, E, c2)))
    print(f"[sign] c2 = {lab:6s} ({c2:+.4f}): rel err " + " ".join(f"[{k}] {v:.2e}" for k, v in rec["sign_check"][lab]["err"].items()), flush=True)
best = min(rec["sign_check"], key=lambda l_: rec["sign_check"][l_]["err"]["0.0-0.025"] + rec["sign_check"][l_]["err"]["0.05-0.1"])
cfun = {"E-D^2": lambda D_, E_: E_ - D_ * D_, "E+D^2": lambda D_, E_: E_ + D_ * D_, "0": lambda D_, E_: 0.0}[best]
rec["c2_choice"] = best
print(f"[sign] using c2 = {best}", flush=True)
for kk in (0, N_P // 2, N_P - 1):
    D, E = SRC[kk]
    e = shell_err(force_A(D, E), force_B(D, E, cfun(D, E)))
    rec["epochs"].append(dict(step=kk, D=D, E=E, err=e))
    print(f"[force] step {kk:2d} D {D:.3f}: rel err " + " ".join(f"[{k}] {v:.2e}" for k, v in e.items()), flush=True)

# ---- timing of the two long-range constructions (one epoch, warm)
for lab, f in (("A", lambda: force_A(*SRC[-1])), ("B", lambda: force_B(*SRC[-1], cfun(*SRC[-1])))):
    o = f(); jax.block_until_ready(o); del o
    t = time.time(); o = f(); jax.block_until_ready(o); rec[f"t_epoch_{lab}"] = time.time() - t; del o
print(f"[time] per epoch: A (deposit + L0 solve) {rec['t_epoch_A']:.3f} s, B (2 deposits + 8 FFTs) {rec['t_epoch_B']:.3f} s", flush=True)

# ---- dynamics with each long range, to z = 0
consts = [tuple(float(v) for v in c) for c in R["consts"]]
step = jax.jit(lambda x, pi, FL, c: R["step"](x, pi, FL, c))
for arm in ("A", "B"):
    x, pi = M.driver.initial_state(cosmo, Q, P1, jnp.zeros_like(P1), A_INI)
    x, pi = x.astype(M.DT), pi.astype(M.DT)
    t = time.time()
    for kk, c in enumerate(consts):
        D, E = SRC[kk]
        FL = force_A(D, E) if arm == "A" else force_B(D, E, cfun(D, E))
        x, pi = step(x, pi, FL, c)
        del FL
    jax.block_until_ready(x)
    pos = onp.asarray(x).astype(onp.float64)
    del x, pi
    BC.save_result(f"ours_cic_n16_lr{arm}", pos,
                   dict(code="HYP-PM (ours)", nstep=N_P, long_range=("L0 Poisson of the 2LPT density (production)" if arm == "A"
                                                                    else f"local: G_sigma * mass-weighted 2LPT acceleration, c2 = {best}"),
                        t_forward=time.time() - t, t_grad=None, mesh="1x (512^3)"))
(BC.REPO / "results" / "lpt_local_longrange_test.json").write_text(json.dumps(rec, indent=1))
print("written results/lpt_local_longrange_test.json", flush=True)
