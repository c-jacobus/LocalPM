"""The long range solved LOCALLY per chunk with LPT boundary conditions, through the dynamics to z = 0 (2026-10-15).

The box is tiled into 2 x 2 x 2 chunk cores of 500 Mpc/h (64^3 on the L0 grid); at every step's source epoch each core
solves the long-range Poisson problem on its own window (core + MARGIN L0 cells) with Dirichlet values from the Eulerian
LPT potential (D phi_1 + (E - D^2) phi_2, mass-weighted deposit, the same Gaussian smoothing + Lagrange restriction as
the source). The cores' potentials are assembled and fed to the production force_from_l0_potential. Two arms on the same
source and the same 7-point L0 Laplacian, so the ONLY difference is locality:
    G: one global periodic solve (FFT, the 7-point symbol)
    L: the tiled local solves (DST-I on each window)
plus the production arm (L0 multigrid) from lpt_local_longrange_test.py (tag ours_cic_n16_lrA) for reference. Tags
ours_cic_n16_lrG, ours_cic_n16_lrL{MARGIN}; score with `bench_codes_matched_ic.py compare`.
    MARGIN=16 python lpt_bc_dynamics_test.py
"""
import json
import os
import sys
import time

import numpy as onp

os.environ.setdefault("CH_PM_ORDER", "2")
sys.argv = [sys.argv[0], "none"]
import bench_codes_matched_ic as BC  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from scipy.fft import dstn, idstn  # noqa: E402

jax.config.update("jax_enable_x64", True)
from hyppm.lightcone import chunk_hmc_mosaic as M  # noqa: E402
from discodj import DiscoDJ  # noqa: E402

MARGIN = int(os.environ.get("MARGIN", 16))
RES, BOX, DX = BC.RES, BC.BOX, BC.DX
F, ORD = 4, 5
NC, H = RES // F, F * DX
A_INI, N_P = 1.0 / 128.0, 16
M.N_P, M.A_INI = N_P, A_INI
META = BC.META
kw = dict(Omega_c=META["Omega_m"] - META["Omega_b"], Omega_b=META["Omega_b"], h=META["h"], n_s=META["n_s"], sigma8=META["sigma_8"])
cosmo = DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=kw, precision="double").with_timetables().cosmo
G = M.make_global(RES, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)
CH = M.make_chunk(RES, 0, cosmo, G["sched"], G["src"])
R = CH["raw"]
SRC = [tuple(map(float, s)) for s in G["src"]]
psi1 = onp.load(BC.QC / "gp_grid_512.npy").astype(onp.float64)
psi2 = onp.load(BC.SPLIT / "psi2_grid_512.npy").astype(onp.float64)
k1 = 2 * onp.pi * onp.fft.fftfreq(RES, DX); kz = 2 * onp.pi * onp.fft.rfftfreq(RES, DX)
KK = [k1[:, None, None], k1[None, :, None], kz[None, None, :]]
K2 = KK[0] ** 2 + KK[1] ** 2 + KK[2] ** 2


def pot_of(psi):
    """phi with psi = -grad phi (TEST ONLY, spectral: in production the FFT-free IC synthesis provides the potentials
    on each chunk's window -- it already synthesises the coarse phi it differentiates into psi)."""
    div = sum(1j * KK[a] * onp.fft.rfftn(psi[..., a]) for a in range(3))
    return onp.fft.irfftn(onp.where(K2 > 0, div / onp.where(K2 > 0, K2, 1), 0.0), s=(RES,) * 3).astype(onp.float32)


PH1, PH2 = jnp.asarray(pot_of(psi1).reshape(-1)), jnp.asarray(pot_of(psi2).reshape(-1))
P1 = jnp.asarray(psi1.reshape(-1, 3).astype(onp.float32)); P2 = jnp.asarray(psi2.reshape(-1, 3).astype(onp.float32))
del psi1, psi2
Q, OWN = jnp.asarray(CH["q_host"]), jnp.asarray(CH["own_host"])
n, ch = RES ** 3, 2 ** 21
K2j = jnp.asarray(K2.astype(onp.float32))


@jax.jit
def sources(D, E, c2, P1, P2, PH1, PH2, Q, K2j):
    """the production long-range source r = restrict(G_sigma rho) and the LPT boundary potential, both on the L0 grid."""
    x = Q + D * P1 + E * P2
    w = jnp.stack([jnp.ones(n, M.DT), D * PH1 + c2 * PH2], -1)
    dep = M.scatter_multi_scan(x, w, RES, BOX, ch, 2).reshape(2, RES, RES, RES)
    g0 = lambda f: jnp.fft.irfftn(jnp.fft.rfftn(f) * jnp.exp(-0.5 * K2j * DX ** 2), s=(RES,) * 3)
    phi_e = g0(dep[1]) / g0(dep[0])
    r = M.lr.restrict_lagrange(M.lr.gaussian_fine(dep[0] - 1.0, 1.8 * H, DX), F, ORD)
    b = M.lr.restrict_lagrange(M.lr.gaussian_fine(phi_e, 1.8 * H, DX), F, ORD)
    return r, b


c1 = 2 * onp.pi * onp.fft.fftfreq(NC); cz = 2 * onp.pi * onp.fft.rfftfreq(NC)
LAP = (2 * onp.cos(c1)[:, None, None] - 2) + (2 * onp.cos(c1)[None, :, None] - 2) + (2 * onp.cos(cz)[None, None, :] - 2)


def solve_global(r):
    return onp.fft.irfftn(onp.where(LAP != 0, onp.fft.rfftn(r) * H ** 2 / onp.where(LAP != 0, LAP, 1), 0.0), s=(NC,) * 3)


def dirichlet(f, b):
    """7-point Dirichlet Poisson on a window: interior by DST-I, boundary nodes fixed to b."""
    rhs = f[1:-1, 1:-1, 1:-1].copy()
    for a in range(3):
        for end in (0, -1):
            src = [slice(1, -1)] * 3; src[a] = slice(0, 1) if end == 0 else slice(-1, None)
            dst = [slice(None)] * 3; dst[a] = slice(0, 1) if end == 0 else slice(-1, None)
            rhs[tuple(dst)] -= b[tuple(src)]
    m = f.shape[0] - 2
    lam1 = 2 * onp.cos(onp.pi * onp.arange(1, m + 1) / (m + 1)) - 2
    lam = lam1[:, None, None] + lam1[None, :, None] + lam1[None, None, :]
    u = b.copy()
    u[1:-1, 1:-1, 1:-1] = idstn(dstn(rhs, type=1) / lam, type=1)
    return u


def solve_local(r, b, core=NC // 2):
    out = onp.zeros_like(r)
    for cx in range(NC // core):
        for cy in range(NC // core):
            for cz_ in range(NC // core):
                lo = onp.array([cx, cy, cz_]) * core - MARGIN
                idx = [(lo[a] + onp.arange(core + 2 * MARGIN)) % NC for a in range(3)]
                u = dirichlet(r[onp.ix_(*idx)] * H ** 2, b[onp.ix_(*idx)])
                out[cx * core:(cx + 1) * core, cy * core:(cy + 1) * core, cz_ * core:(cz_ + 1) * core] = \
                    u[MARGIN:MARGIN + core, MARGIN:MARGIN + core, MARGIN:MARGIN + core]
    return out


force = jax.jit(lambda ph: M.lr.force_from_l0_potential(ph, DX, F=F, order=ORD).astype(M.DT))
consts = [tuple(float(v) for v in c) for c in R["consts"]]
step = jax.jit(lambda x, pi, FL, c: R["step"](x, pi, FL, c))
rec = dict(margin_cells=MARGIN, margin_mpc=MARGIN * H, core_mpc=NC // 2 * H, phi_rel_diff_last=None)
for arm in (("G", "L") if os.environ.get("ARMS", "GL") == "GL" else ("L",)):
    x, pi = M.driver.initial_state(cosmo, Q, P1, jnp.zeros_like(P1), A_INI)
    x, pi = x.astype(M.DT), pi.astype(M.DT)
    t = time.time()
    for kk, c in enumerate(consts):
        D, E = SRC[kk]
        r, b = (onp.asarray(v, onp.float64) for v in sources(D, E, E - D * D, P1, P2, PH1, PH2, Q, K2j))
        phg = solve_global(r)
        ph = phg if arm == "G" else solve_local(r, b)
        if arm == "L" and kk == len(consts) - 1:
            fg, fl = (onp.stack(onp.gradient(p_, H)) for p_ in (phg, ph))
            rec["phi_rel_diff_last"] = float(onp.sqrt(((fl - fg) ** 2).sum(0).mean() / (fg ** 2).sum(0).mean()))
        x, pi = step(x, pi, force(jnp.asarray(ph, M.DT)), c)
    jax.block_until_ready(x)
    pos = onp.asarray(x).astype(onp.float64)
    del x, pi
    tag = "ours_cic_n16_lrG" if arm == "G" else f"ours_cic_n16_lrL{MARGIN}"
    BC.save_result(tag, pos, dict(code="HYP-PM (ours)", nstep=N_P, mesh="1x (512^3)", t_forward=time.time() - t, t_grad=None,
                                  long_range=("global periodic 7-point solve of the production source" if arm == "G" else
                                              f"tiled local Dirichlet solves, 500 Mpc/h cores, margin {MARGIN * H:.0f} Mpc/h, LPT BCs")))
print(json.dumps(rec), flush=True)
(BC.REPO / "results" / f"lpt_bc_dynamics_test_m{MARGIN}.json").write_text(json.dumps(rec, indent=1))
