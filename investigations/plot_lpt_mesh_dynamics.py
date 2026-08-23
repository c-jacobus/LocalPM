"""Comparison figure for the §8 dynamical synthesis result (investigations/lpt_mesh_dynamics.py):
P(k) and r(k) of the smoothed-LPT-mesh architecture (arm3, 5 composed BullFrog steps) against
production Eulerian `driver.run_no_split` (arm1), at the SAME a_end. Reruns the (cheap, ~100s)
5-step comparison directly rather than re-loading anything, since the delta fields themselves were
not cached to disk by the original diagnostic run (only summary rows were).
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj import DiscoDJ
from discodj.core.grids import get_fourier_grid
from hyppm.driver import run_no_split
from local_2lpt import fft_2lpt

from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial
import lpt_mesh_dynamics as lmd

RES = lmd.RES
BOXSIZE = lmd.BOXSIZE


def pk_1d(delta, boxsize, n_bins=24, kmax=None):
    res = delta.shape[0]
    fd = jnp.fft.rfftn(delta)
    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))
    P = onp.asarray((fd * onp.conj(fd)).real)
    kmax = kmax if kmax is not None else float(kmag.max())
    kflat, Pflat = kmag.ravel(), P.ravel()
    mask = (kflat > 0) & (kflat <= kmax)
    bins = onp.linspace(0, kmax, n_bins + 1)
    idx = onp.digitize(kflat[mask], bins) - 1
    ks, Ps = [], []
    for b in range(n_bins):
        sel = idx == b
        if not onp.any(sel):
            continue
        ks.append(0.5 * (bins[b] + bins[b + 1]))
        Ps.append(Pflat[mask][sel].mean())
    return onp.array(ks), onp.array(Ps)


def main():
    t0 = time.time()
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(RES, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=0)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    q_grid = lmd.build_q_grid(RES, BOXSIZE)
    print(f"IC built, {time.time()-t0:.1f}s", flush=True)

    out3 = lmd.run_arm3_mesh_bullfrog(dj_cosmo.cosmo, q_grid, psi_1, psi_2_ex, lmd.N_STEPS_RUN,
                                      lmd.K_S_FRACS_ACCEPTED, track_diag=False)
    a_end = out3["a_final"]
    gpi_flat = psi_1.reshape(-1, 3); ginv_flat = psi_2_ex.reshape(-1, 3); q_flat = q_grid.reshape(-1, 3)
    out1 = run_no_split(dj_cosmo.cosmo, q_flat, gpi_flat, ginv_flat, BOXSIZE, RES,
                       1.0 / (1.0 + Z_INIT_DEFAULT), a_end, lmd.N_STEPS_RUN, cs=lmd.CS,
                       k_split_hint=lmd.K_SPLIT_HINT, check_momentum=False)
    print(f"both arms run, {time.time()-t0:.1f}s total", flush=True)

    delta1 = onp.asarray(lmd.deposit_delta(out1["pos"].reshape(-1, 3), RES, BOXSIZE))
    delta3 = onp.asarray(lmd.deposit_delta(out3["pos"], RES, BOXSIZE))

    k_nyq = onp.pi / lmd.DX
    k1, P1 = pk_1d(delta1, BOXSIZE, n_bins=24, kmax=0.5 * k_nyq)
    k3, P3 = pk_1d(delta3, BOXSIZE, n_bins=24, kmax=0.5 * k_nyq)

    fd1 = jnp.fft.rfftn(delta1); fd3 = jnp.fft.rfftn(delta3)
    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))
    Paa = onp.asarray((fd3 * onp.conj(fd3)).real); Pbb = onp.asarray((fd1 * onp.conj(fd1)).real)
    Pab = onp.asarray((fd3 * onp.conj(fd1)).real)
    kflat = kmag.ravel(); Paa_f, Pbb_f, Pab_f = Paa.ravel(), Pbb.ravel(), Pab.ravel()
    kmax_r = 0.5 * k_nyq
    mask = (kflat > 0) & (kflat <= kmax_r)
    bins = onp.linspace(0, kmax_r, 25)
    idx = onp.digitize(kflat[mask], bins) - 1
    kr, rk = [], []
    for b in range(24):
        sel = idx == b
        if not onp.any(sel):
            continue
        Paa_s, Pbb_s, Pab_s = Paa_f[mask][sel].sum(), Pbb_f[mask][sel].sum(), Pab_f[mask][sel].sum()
        kr.append(0.5 * (bins[b] + bins[b + 1])); rk.append(Pab_s / onp.sqrt(Paa_s * Pbb_s))
    kr, rk = onp.array(kr), onp.array(rk)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    ax.loglog(k1, P1, "-", color="k", label="production Eulerian (run_no_split)")
    ax.loglog(k3, P3, "--", color="crimson", label="smoothed-LPT mesh (arm3, composed)")
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P(k)")
    ax.set_title(f"P(k), a_end={a_end:.3f}, 5 BullFrog steps")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(kr, rk, "-", color="darkblue")
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.axhline(1.0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
    ax.set_title("cross-correlation r(k)")
    ax.set_ylim(0, 1.05)

    ax = axes[2]
    Pratio_interp = onp.interp(k1, k3, P3) / P1
    ax.plot(k1, Pratio_interp, "-", color="darkgreen")
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.axhline(1.0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_mesh(k) / P_production(k)")
    ax.set_title("amplitude ratio (composition's own smoothing cost, §8)")
    ax.set_ylim(0, 1.2)

    fig.suptitle("Smoothed-LPT mesh vs production Eulerian: full dynamical synthesis (§8)",
                fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = "/global/u1/c/cjacobus/LocalPM/results/lpt_mesh/lpt_mesh_dynamics_pk_rk.png"
    fig.savefig(out_path, dpi=140)
    print(f"saved {out_path}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
