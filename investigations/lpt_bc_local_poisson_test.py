"""Local long range with LPT BOUNDARY CONDITIONS (2026-10-15). The global coarse Poisson solve of the smoothed 2LPT density
(production long range) vs a solve restricted to one chunk's window -- core + margin m -- with Dirichlet values on the window
boundary taken from the LPT potential phi_LPT = D phi_1 + c2 phi_2 (c2 = E - D^2), the potential whose gradient is the 2LPT
acceleration. Boundary errors of a harmonic problem decay into the interior, so the core should match the global solve
once m is a few smoothing lengths. Controls: zero boundary values (truncation), and the purely local LPT acceleration
(lpt_local_longrange_test.py arm B, which loses ~4% of power at k <= 0.1 at z = 0).

At the LAST step's source epoch (D ~ 0.97: the worst case), on the L0 grid (h = 7.8125 Mpc/h, 128^3 per Gpc/h), the
discrete 7-point Laplacian in every solve (FFT symbol for the global one, DST-I for the local ones), central-difference
force. Quijote real-phase 2LPT particles, 512^3 / 1 Gpc/h periodic. Metric: force error in the CORE, relative to the global
force's rms there (real space -- the core is a crop, so a k-resolved metric would measure leakage).
    python lpt_bc_local_poisson_test.py -> results/lpt_bc_local_poisson_test.json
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
from scipy.fft import dstn, idstn  # noqa: E402

jax.config.update("jax_enable_x64", True)
from hyppm.lightcone import chunk_hmc_mosaic as M  # noqa: E402
from discodj import DiscoDJ  # noqa: E402

RES, BOX, DX = BC.RES, BC.BOX, BC.DX
F = 4
NC, H = RES // F, F * DX
SIG = 1.8 * H
A_INI, N_P = 1.0 / 128.0, 16
M.N_P, M.A_INI = N_P, A_INI
META = BC.META
kw = dict(Omega_c=META["Omega_m"] - META["Omega_b"], Omega_b=META["Omega_b"], h=META["h"], n_s=META["n_s"], sigma8=META["sigma_8"])
cosmo = DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=kw, precision="double").with_timetables().cosmo
G = M.make_global(RES, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)
D, E = map(float, G["src"][-1])
c2 = E - D * D
psi1 = onp.load(BC.QC / "gp_grid_512.npy").astype(onp.float64)
psi2 = onp.load(BC.SPLIT / "psi2_grid_512.npy").astype(onp.float64)
k1 = 2 * onp.pi * onp.fft.fftfreq(RES, DX); kz = 2 * onp.pi * onp.fft.rfftfreq(RES, DX)
KK = [k1[:, None, None], k1[None, :, None], kz[None, None, :]]
K2 = KK[0] ** 2 + KK[1] ** 2 + KK[2] ** 2


def pot_of(psi):
    """phi with psi = -grad phi (periodic, spectral; the IC synthesis would provide it locally)."""
    div = sum(1j * KK[a] * onp.fft.rfftn(psi[..., a]) for a in range(3))
    return onp.fft.irfftn(onp.where(K2 > 0, div / onp.where(K2 > 0, K2, 1), 0.0), s=(RES,) * 3)


phiL = D * pot_of(psi1) + c2 * pot_of(psi2)           # Lagrangian LPT potential on q = i dx
phiL_grid, p1_grid, p2_grid = phiL.copy(), psi1.copy(), psi2.copy()
q = onp.stack(onp.meshgrid(*[onp.arange(RES) * DX] * 3, indexing="ij"), -1).reshape(-1, 3)
x = jnp.asarray((q + D * psi1.reshape(-1, 3) + E * psi2.reshape(-1, 3)) % BOX, jnp.float32)
del psi1, psi2
n = RES ** 3; ch = 2 ** 21
w = jnp.stack([jnp.ones(n, jnp.float32), jnp.asarray(phiL.reshape(-1), jnp.float32)], -1)
dep = onp.asarray(M.scatter_multi_scan(x, w, RES, BOX, ch, 2), onp.float64).reshape(2, RES, RES, RES)
del x, w, phiL
gs = lambda f, s: onp.fft.irfftn(onp.fft.rfftn(f) * onp.exp(-0.5 * K2 * s ** 2), s=(RES,) * 3)


def to_coarse(f):
    """exact Fourier truncation to the L0 grid (the fields are smooth at sigma = 14 Mpc/h)."""
    A = onp.fft.rfftn(f)
    h = NC // 2
    B = onp.concatenate([onp.concatenate([A[:h, :h, :h + 1], A[:h, -h:, :h + 1]], 1),
                         onp.concatenate([A[-h:, :h, :h + 1], A[-h:, -h:, :h + 1]], 1)], 0)
    return onp.fft.irfftn(B, s=(NC,) * 3) * (NC / RES) ** 3


rho_s = to_coarse(gs(dep[0] - 1.0, SIG))                                       # smoothed 2LPT density contrast
phi_bc = to_coarse(gs(gs(dep[1], DX) / gs(dep[0], DX), SIG))                   # Eulerian LPT potential, smoothed
del dep
# global reference: periodic, discrete 7-point Laplacian symbol
c1 = 2 * onp.pi * onp.fft.fftfreq(NC); cz = 2 * onp.pi * onp.fft.rfftfreq(NC)
lap = (2 * onp.cos(c1)[:, None, None] - 2) + (2 * onp.cos(c1)[None, :, None] - 2) + (2 * onp.cos(cz)[None, None, :] - 2)
phi_g = onp.fft.irfftn(onp.where(lap != 0, onp.fft.rfftn(rho_s) * H ** 2 / onp.where(lap != 0, lap, 1), 0.0), s=(NC,) * 3)
grad = lambda p: onp.stack([-(onp.roll(p, -1, a) - onp.roll(p, 1, a)) / (2 * H) for a in range(3)])
Fg = grad(phi_g)
# the potential's zero point: the LPT potential and the global solve agree up to a constant; fix it by the box mean
phi_bc = phi_bc - phi_bc.mean() + phi_g.mean()
# BC variants that need only COARSE Lagrangian fields (what the IC's global coarse level provides per chunk):
#   lag:    phi_L(q) at x = q (no Eulerian mapping)
#   taylor: phi_E(x) ~ phi_L(x) - Psi(x) . grad phi_L(x), Psi = D psi_1 + E psi_2, all smoothed + coarse
phiL_c = to_coarse(gs(phiL_grid, SIG))
Psi_c = onp.stack([to_coarse(gs(D * p1_grid[..., a_] + E * p2_grid[..., a_], SIG)) for a_ in range(3)])
del phiL_grid, p1_grid, p2_grid
gradc = lambda p: onp.stack([(onp.roll(p, -1, a_) - onp.roll(p, 1, a_)) / (2 * H) for a_ in range(3)])
BCS = dict(deposit=phi_bc, lag=phiL_c - phiL_c.mean() + phi_g.mean())
tay = phiL_c - (Psi_c * gradc(phiL_c)).sum(0)
BCS["taylor"] = tay - tay.mean() + phi_g.mean()


def local_solve(lo, nw, bc):
    """Dirichlet Poisson on the window [lo, lo + nw)^3 of the periodic grid: interior nodes solved with the 7-point
    Laplacian by DST-I, boundary nodes fixed to `bc` (None: zero). Returns phi on the window."""
    idx = [(lo + onp.arange(nw)) % NC] * 3
    f = rho_s[onp.ix_(*idx)] * H ** 2
    b = onp.zeros((nw, nw, nw)) if bc is None else bc[onp.ix_(*idx)]
    u = b.copy()
    rhs = f[1:-1, 1:-1, 1:-1].copy()
    # move the fixed boundary values to the right-hand side
    for a in range(3):
        sl_lo = [slice(1, -1)] * 3; sl_lo[a] = slice(0, 1)
        sl_hi = [slice(1, -1)] * 3; sl_hi[a] = slice(-1, None)
        rlo = [slice(None)] * 3; rlo[a] = slice(0, 1)
        rhi = [slice(None)] * 3; rhi[a] = slice(-1, None)
        rhs[tuple(rlo)] -= b[tuple(sl_lo)]
        rhs[tuple(rhi)] -= b[tuple(sl_hi)]
    m = nw - 2
    j = onp.arange(1, m + 1)
    lam1 = 2 * onp.cos(onp.pi * j / (m + 1)) - 2
    lam = lam1[:, None, None] + lam1[None, :, None] + lam1[None, None, :]
    u[1:-1, 1:-1, 1:-1] = idstn(dstn(rhs, type=1) / lam, type=1)
    return u


core = 64                                          # 500 Mpc/h core (a C = 256 chunk's core)
lo_core = 32
rec = dict(D=D, E=E, c2=c2, sigma=SIG, h=H, core_cells=core, rows=[])
Fc = Fg[:, lo_core:lo_core + core, lo_core:lo_core + core, lo_core:lo_core + core]
rms = float(onp.sqrt((Fc ** 2).sum(0).mean()))
# control: the purely local LPT acceleration (= -grad of the smoothed Eulerian LPT potential)
Fb = grad(phi_bc)[:, lo_core:lo_core + core, lo_core:lo_core + core, lo_core:lo_core + core]
e_b = float(onp.sqrt(((Fb - Fc) ** 2).sum(0).mean()) / rms)
rec["lpt_acceleration_only"] = e_b
print(f"core {core * H:.0f} Mpc/h, global force rms {rms:.4g}; LPT acceleration alone: rel rms err {e_b:.3e}", flush=True)
for mg in (2, 4, 8, 16, 24, 32):
    nw = core + 2 * mg
    if nw > NC:
        continue
    row = dict(margin_cells=mg, margin_mpc=mg * H)
    for lab, bc in (("lpt_bc", phi_bc), ("zero_bc", None), ("lag_bc", BCS["lag"]), ("taylor_bc", BCS["taylor"])):
        u = local_solve(lo_core - mg, nw, bc)
        Fl = onp.stack([-(onp.roll(u, -1, a) - onp.roll(u, 1, a)) / (2 * H) for a in range(3)])[:, mg:mg + core, mg:mg + core, mg:mg + core]
        row[lab] = float(onp.sqrt(((Fl - Fc) ** 2).sum(0).mean()) / rms)
    rec["rows"].append(row)
    print(f"margin {mg:2d} cells ({mg * H:5.0f} Mpc/h): deposit BC {row['lpt_bc']:.3e} | Lagrangian BC {row['lag_bc']:.3e} | "
          f"Taylor BC {row['taylor_bc']:.3e} | zero BC {row['zero_bc']:.3e}", flush=True)
(BC.REPO / "results" / "lpt_bc_local_poisson_test.json").write_text(json.dumps(rec, indent=1))
