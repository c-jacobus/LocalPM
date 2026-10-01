"""Direct test of the user's own new hypothesis: the ringing is genuine, under-relaxed WAVE
PROPAGATION from the hyperbolic field solver itself (cs=1, finite propagation speed), not a
chunking/ghost/tiling artifact -- since N_P=16 (this lightcone project's own choice) is NOT the
validated "relaxed regime" (N_p=6) CLAUDE.md documents; a SHORT elapsed run (small `d_eta` per
BullFrog step relative to the box size) may leave the field in the genuinely PROPAGATING regime,
which then shows up as expanding wavefronts that haven't yet crossed/relaxed through the box.

Uses `driver.run_no_split` DIRECTLY -- the validated, core, NON-LIGHTCONE, NON-CHUNKED, PERIODIC
API (no buffer, no ghost, no tiling, no onion-shell selection at all) -- on a single fresh periodic
box (boxsize=1000 Mpc/h, res=256, matching a lightcone chunk's own core size/resolution), evolved
to the SAME four a_end values the four lightcone chunks actually used (0.404, 0.546, 0.732, 1.0),
with the SAME cs=1, N_P=16, and the SAME tau convention (critical_damping tied to the SUPER-box's
own k_F=2*pi/4000, exactly matching what the lightcone chunks use) for a strict apples-to-apples
comparison. If the SAME kind of grid-aligned ringing appears here -- worst/most compact at the
shortest a_end, spreading outward and vanishing by a_end=1 -- this directly confirms genuine
under-relaxed hyperbolic-solver wave propagation as the mechanism, with NOTHING to do with
chunking, ghosts, or tiling.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import copy

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import driver, forcesplit, hyperbolic
from lightcone_geometry import COSMO_KWARGS

BOXSIZE = 1000.0
RES_PM = 256
CS = 1.0
BOXSIZE_SUPER = 4000.0  # matches the lightcone's own tau convention exactly
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)
N_P = 16
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
SEED = 1  # different from the lightcone's own seed=0 -- deliberately an INDEPENDENT realization;
         # this test is about the MECHANISM (does short-duration N_P=16 show wave ringing at all),
         # not about reproducing the exact same density field.

A_ENDS = {"chunk3-like (a_end=0.404)": 0.404447, "chunk2-like (a_end=0.546)": 0.546367,
         "chunk1-like (a_end=0.732)": 0.732162, "chunk0-like (a_end=1.0)": 1.0}


def build_ic():
    t0 = time.time()
    dj = DiscoDJ(dim=3, res=RES_PM, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=True)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
    q = onp.asarray(dj.q).reshape(-1, 3)
    gp, gm = forcesplit.extract_kernels(dj._lpt.psi)
    gp = onp.asarray(gp).reshape(-1, 3); gm = onp.asarray(gm).reshape(-1, 3)
    print(f"    ... built fresh res={RES_PM} IC in {time.time()-t0:.1f}s")
    return dj.cosmo, jnp.asarray(q), jnp.asarray(gp), jnp.asarray(gm)


def run_to(cosmo, q, gp, gm, a_end):
    t0 = time.time()
    out = driver.run_no_split(cosmo, q, gp, gm, BOXSIZE, RES_PM, A_INI, a_end, N_P,
                              cs=CS, tau=TAU, dtype_num=64, worder=4, collect_all=False,
                              check_momentum=False, apply_correction=False)
    print(f"    ... a_end={a_end:.4f}: dynamics {time.time()-t0:.1f}s, final a={float(out['a']):.4f}")
    return onp.asarray(out["pos"])


def render_slice(pos, z_lo=0.0, z_hi=40.0):
    n_part = pos.shape[0]
    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta = scatter(mesh0, jnp.asarray(pos), n_part, RES_PM, BOXSIZE, dtype_num=64, worder=4)
    delta = onp.asarray(delta)
    dx = BOXSIZE / RES_PM
    iz0 = int(round(z_lo / dx)); iz1 = max(iz0 + 1, int(onp.ceil(z_hi / dx)))
    return delta[:, :, iz0:iz1].mean(axis=2)


if __name__ == "__main__":
    cosmo, q, gp, gm = build_ic()

    slabs = {}
    for label, a_end in A_ENDS.items():
        print(f"=== {label} ===")
        pos = run_to(cosmo, q, gp, gm, a_end)
        slabs[label] = render_slice(pos, 0.0, 40.0)

    onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/no_lightcone_propagation.npz",
             **{k.split(" ")[0]: v for k, v in slabs.items()})

    cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    for ax, (label, slab) in zip(axes.flat, slabs.items()):
        ax.imshow(slab.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
        ax.set_title(label)
    fig.tight_layout()
    fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/no_lightcone_propagation.png", dpi=140)
    print("saved")
    print("DONE")
