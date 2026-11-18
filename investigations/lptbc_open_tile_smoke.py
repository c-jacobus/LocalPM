"""Unit checks of the open tile's pieces (2026-10-22; CPU backend, float64):
  1. force_open_potential's explicit adjoint against the dot-product identity <g, F(rho)> = <rho, F^T(g)> and against
     jax.vjp of the forward (zero-padded Gaussian passes are symmetric, the padded derivative antisymmetric);
  2. make_chunk's psi_split / psi_merge: merge is the transpose of split (and split(merge(.)) is the identity);
  3. ghost_pos: the ghost shell of an undisplaced lattice sits exactly on the mesh's outer G cells.
    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 CH_GHOST=8 python lptbc_open_tile_smoke.py
"""
import os
import sys
from pathlib import Path

import numpy as onp

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax                                                  # noqa: E402
import jax.numpy as jnp                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.gravity.split import short_range_gsum as sg      # noqa: E402

DX = 1000.0 / 512
ok = True

# ---- 1. the open force's adjoint
sd, _ = sg.fit_kernel_potential(1.8, DX)
n = 24
key = jax.random.PRNGKey(0)
rho = jax.random.normal(key, (n,) * 3, jnp.float64)
g = jax.random.normal(jax.random.PRNGKey(1), (3, n, n, n), jnp.float64)
F = sg.force_open_potential(rho, sd)
rt = sg._pot_adjoint_open(g, sd)
lhs, rhs = float(jnp.sum(g * F)), float(jnp.sum(rho * rt))
e1 = abs(lhs - rhs) / abs(lhs)
rt_ad = jax.vjp(lambda r: sg._pot_forward_open(r, sd), rho)[1](g)[0]
e2 = float(jnp.abs(rt - rt_ad).max() / jnp.abs(rt_ad).max())
print(f"[open force] dot-product <g,F rho> {lhs:.10e} vs <rho,F^T g> {rhs:.10e}: rel {e1:.2e}; explicit vs autodiff adjoint max rel {e2:.2e}")
ok &= e1 < 1e-12 and e2 < 1e-12

# ---- 2/3. psi_split / psi_merge / ghost_pos through make_chunk
os.environ.setdefault("CH_GHOST", "8")
from hyppm.lightcone import chunk_hmc_mosaic as M           # noqa: E402
cosmo = M.hc.build_cosmo()
C, B, G = 32, 8, int(os.environ["CH_GHOST"])
M.N_P = 2
sched = M.schedule(cosmo, 2)
src = [(0.3, -0.02), (0.6, -0.1)]
CH = M.make_chunk(C, B, cosmo, sched, src, G=G)
R = CH["raw"]
L, Lp = CH["L"], CH["Lp"]
assert Lp == L + 2 * G and CH["n_g"] == Lp ** 3 - L ** 3, (L, Lp, CH["n_g"])
p = jax.random.normal(jax.random.PRNGKey(2), (Lp ** 3, 3), jnp.float64)
pi, pg = R["psi_split"](p)
assert pi.shape == (L ** 3, 3) and pg.shape == (CH["n_g"], 3), (pi.shape, pg.shape)
back = R["psi_merge"](pi, pg)
e3 = float(jnp.abs(back - p).max())
gi = jax.random.normal(jax.random.PRNGKey(3), (L ** 3, 3), jnp.float64)
gg = jax.random.normal(jax.random.PRNGKey(4), (CH["n_g"], 3), jnp.float64)
lhs = float(jnp.sum(p * R["psi_merge"](gi, gg)))
rhs = float(jnp.sum(pi * gi) + jnp.sum(pg * gg))
e4 = abs(lhs - rhs) / abs(lhs)
print(f"[psi split/merge] merge(split(p)) - p max {e3:.1e}; transpose identity rel {e4:.2e}")
ok &= e3 == 0.0 and e4 < 1e-14
# the undisplaced ghost shell: positions on the mesh's outer G cells, none inside [G, L + G) in every axis
z = jnp.zeros((CH["n_g"], 3), jnp.float64)
qg = onp.asarray(R["ghost_pos"](z, z, 0)) / DX
inner = onp.all((qg >= G) & (qg < G + L), axis=1)
print(f"[ghost lattice] {len(qg)} ghosts; min {qg.min():.1f} max {qg.max():.1f} cells (mesh 0..{Lp - 1}); inside the evolved window: {int(inner.sum())}")
ok &= int(inner.sum()) == 0 and qg.min() == 0.0 and qg.max() == Lp - 1
# a displaced shell: ghost_pos = q_g + D psi1 + E psi2 with the step's (D, E)
d1 = jax.random.normal(jax.random.PRNGKey(5), (CH["n_g"], 3), jnp.float64)
d2 = jax.random.normal(jax.random.PRNGKey(6), (CH["n_g"], 3), jnp.float64)
x1 = onp.asarray(R["ghost_pos"](d1, d2, 1))
e5 = float(onp.abs(x1 - (qg * DX + src[1][0] * onp.asarray(d1) + src[1][1] * onp.asarray(d2))).max())
print(f"[ghost_pos] q_g + D psi1 + E psi2 at step 1: max dev {e5:.1e} Mpc/h (float32 positions, the production DT)")
ok &= e5 < 1e-4
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
