"""Per explicit user request: track individual particle IDs in a halo across baseline / a
KNOWN-BAD stencil config (eps=0.05, the original Quijote softening) / a GOOD config (eps=0.3*
dx_mesh, the sweet spot found by the eps_soft sweep) to directly look for the "slingshot" ejection
signature the domain-expert critique predicts: a genuine two-body close encounter under too-small
softening receiving a kick many times its orbital velocity and being flung out of its halo.

Unlike `stencil_sr8_sweep_run.py` (which discards raw positions after computing the deconvolved
density), this script saves `pos`/`pi` directly for each config -- needed to track the SAME
Lagrangian-indexed particles (`pos[i]` is always particle `i`, corresponding to Lagrangian grid
point `q_flat[i]`, identically ordered across every run since nothing here ever permutes
particles) across configs.
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from discodj import DiscoDJ
from hyppm import hyperbolic

from abacus_realphase_wholebox_vs_abacus_res768 import run_no_split_lowmem_fp32safe
from quijote_realphase_wholebox_compare import (
    QUIJOTE_COSMO_KWARGS, BOXSIZE_SUPER, RES_PM as RES_PARTICLE, A_INI, A_END, N_P, CS,
    CACHE_DIR as WHOLEBOX_CACHE_DIR,
)
from stencil_pm_driver import run_no_split_lowmem_fp32safe_stencil
from short_range_lagrangian import load_delta_f_table

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_particle_tracking")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RES_PM_FIXED = 1024
DX_MESH = BOXSIZE_SUPER / RES_PM_FIXED
W_FIXED = 2


def load_ic():
    q_grid = onp.load(WHOLEBOX_CACHE_DIR / "q_grid_512.npy")
    gp_grid = onp.load(WHOLEBOX_CACHE_DIR / "gp_grid_512.npy")
    q_j = jnp.asarray(onp.array(q_grid.reshape(-1, 3)), dtype=jnp.float32)
    gp_j = jnp.asarray(onp.array(gp_grid.reshape(-1, 3)), dtype=jnp.float32)
    return q_j, gp_j


def build_cosmo_tau():
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double")
            .with_timetables().cosmo)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOXSIZE_SUPER))
    return cosmo, tau


def run_and_save(tag, eps_soft=None, force=False):
    """tag='baseline' -> plain run_no_split_lowmem_fp32safe (no stencil). Otherwise runs the
    stencil at W_FIXED with the given eps_soft. Saves pos and pi (velocity/momentum)."""
    pos_path = CACHE_DIR / f"pos_{tag}.npy"
    pi_path = CACHE_DIR / f"pi_{tag}.npy"
    if pos_path.exists() and pi_path.exists() and not force:
        print(f"[cache hit] {tag}", flush=True)
        return onp.load(pos_path), onp.load(pi_path)

    t0 = time.time()
    q_j, gp_j = load_ic()
    gm_j = jnp.float32(0.0)
    n_part = RES_PARTICLE ** 3
    cosmo, tau = build_cosmo_tau()
    batch_size = max(1, n_part // 8)

    if tag == "baseline":
        out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, RES_PM_FIXED,
                                           A_INI, A_END, N_P, cs=CS, tau=tau, dtype_num=32,
                                           check_momentum=False, batch_size=batch_size)
    else:
        r_arr_ext, delta_f_ext, r_taper, calib = load_delta_f_table(DX_MESH, eps_soft=eps_soft)
        out = run_no_split_lowmem_fp32safe_stencil(
            cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, RES_PM_FIXED, RES_PARTICLE, A_INI, A_END, N_P,
            w=W_FIXED, r_arr_ext=r_arr_ext, delta_f_ext=delta_f_ext, cs=CS, tau=tau,
            dtype_num=32, check_momentum=False, batch_size=batch_size, verbose=False)
    pos = onp.asarray(out["pos"])
    pi = onp.asarray(out["pi"])
    onp.save(pos_path, pos)
    onp.save(pi_path, pi)
    print(f"[{tag}] dynamics done, {time.time()-t0:.1f}s, saved pos/pi", flush=True)
    return pos, pi


def find_halo_particle_ids(pos_baseline, n_pick=2000, seed=0):
    """Finds a dense clump directly from the baseline's OWN final positions (no separate density
    field needed) via a simple approach: pick a random particle, then take its n_pick nearest
    neighbors in EUCLIDEAN (periodic) final position -- a crude but adequate proxy for "a halo"
    for this diagnostic's purposes (we just need SOME collapsed structure with many members)."""
    from scipy.spatial import cKDTree
    rng = onp.random.default_rng(seed)
    # `run_no_split_lowmem_fp32safe`'s own convention never wraps positions into [0,boxsize) --
    # cKDTree's periodic mode requires that, so wrap a COPY for tree-building/querying only
    # (the caller's own `dist_from_center` does its own minimum-image math on the UNWRAPPED
    # arrays, so this wrapped copy is local to halo-finding alone).
    # float32's own precision is too coarse for a `clip`-based safety margin at this magnitude
    # (confirmed directly: 1000.0*(1-1e-9) rounds back to exactly 1000.0 in float32) -- cast to
    # float64 BEFORE mod/clip, not after.
    pos_wrapped = onp.mod(pos_baseline.astype(onp.float64), BOXSIZE_SUPER)
    pos_wrapped = onp.clip(pos_wrapped, 0.0, BOXSIZE_SUPER * (1 - 1e-9))
    tree = cKDTree(pos_wrapped, boxsize=BOXSIZE_SUPER)
    # Sample many candidate centers, pick the one with the most neighbors within 2 Mpc/h --
    # a simple density proxy, cheap at this particle count via a subsampled query.
    n_candidates = 4000
    candidate_idx = rng.integers(0, pos_wrapped.shape[0], size=n_candidates)
    counts = onp.array([len(tree.query_ball_point(pos_wrapped[i], r=2.0)) for i in candidate_idx])
    best = candidate_idx[onp.argmax(counts)]
    print(f"halo center candidate: particle {best}, {counts.max()} neighbors within 2 Mpc/h",
         flush=True)
    dists, idx = tree.query(pos_wrapped[best], k=n_pick)
    return idx, pos_wrapped[best]


def main():
    print("=== baseline (no stencil) ===", flush=True)
    pos_base, pi_base = run_and_save("baseline")

    print("\n=== BAD config: w=2, eps=0.05 (original Quijote softening) ===", flush=True)
    pos_bad, pi_bad = run_and_save("bad_eps0.05", eps_soft=0.05)

    print("\n=== GOOD config: w=2, eps=0.3*dx_mesh ===", flush=True)
    pos_good, pi_good = run_and_save("good_eps0.3dx", eps_soft=0.3 * DX_MESH)

    print("\n=== identifying a halo from the baseline's own final positions ===", flush=True)
    halo_ids, center = find_halo_particle_ids(pos_base)
    print(f"halo center (baseline): {center}", flush=True)

    def dist_from_center(pos, ids, center):
        d = pos[ids] - center
        d = d - BOXSIZE_SUPER * onp.round(d / BOXSIZE_SUPER)
        return onp.linalg.norm(d, axis=-1)

    r_base = dist_from_center(pos_base, halo_ids, center)
    r_bad = dist_from_center(pos_bad, halo_ids, center)
    r_good = dist_from_center(pos_good, halo_ids, center)

    v_base = onp.linalg.norm(pi_base[halo_ids], axis=-1)
    v_bad = onp.linalg.norm(pi_bad[halo_ids], axis=-1)
    v_good = onp.linalg.norm(pi_good[halo_ids], axis=-1)

    print(f"\nHalo of {len(halo_ids)} particles, distance from center (Mpc/h):", flush=True)
    for label, r in [("baseline", r_base), ("bad (eps=0.05)", r_bad), ("good (eps=0.3dx)", r_good)]:
        print(f"  {label:18s}: mean={r.mean():.3f}  median={onp.median(r):.3f}  "
             f"max={r.max():.3f}  n(r>10)={int((r>10).sum())}  n(r>50)={int((r>50).sum())}",
             flush=True)

    print(f"\nHalo particle momenta |pi| (code units):", flush=True)
    for label, v in [("baseline", v_base), ("bad (eps=0.05)", v_bad), ("good (eps=0.3dx)", v_good)]:
        print(f"  {label:18s}: mean={v.mean():.3f}  median={onp.median(v):.3f}  "
             f"max={v.max():.3f}  n(v>100)={int((v>100).sum())}  n(v>1000)={int((v>1000).sum())}",
             flush=True)

    # The direct "slingshot" signature: particles that were WITHIN the halo at baseline but end
    # up far away (ejected) in the bad config, and whether the good config keeps them contained.
    ejected_bad = (r_base < 5.0) & (r_bad > 20.0)
    ejected_good = (r_base < 5.0) & (r_good > 20.0)
    print(f"\nOf the {int((r_base<5.0).sum())} particles within 5 Mpc/h of center at baseline:",
         flush=True)
    print(f"  ejected (>20 Mpc/h away) in BAD config:  {int(ejected_bad.sum())}", flush=True)
    print(f"  ejected (>20 Mpc/h away) in GOOD config: {int(ejected_good.sum())}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    ax = axes[0]
    bins = onp.logspace(-2, onp.log10(BOXSIZE_SUPER), 60)
    for label, r, color in [("baseline", r_base, "black"), ("bad (eps=0.05)", r_bad, "tab:red"),
                            ("good (eps=0.3dx)", r_good, "tab:green")]:
        ax.hist(r, bins=bins, histtype="step", lw=1.8, label=label, color=color)
    ax.set_xscale("log")
    ax.set_xlabel("distance from halo center [Mpc/h]"); ax.set_ylabel("N particles")
    ax.set_title(f"Halo particle ({len(halo_ids)} tagged, baseline-identified) final distance\n"
                f"from its own baseline center -- ejection signature")
    ax.legend()

    ax = axes[1]
    vbins = onp.logspace(-1, 4, 60)
    for label, v, color in [("baseline", v_base, "black"), ("bad (eps=0.05)", v_bad, "tab:red"),
                            ("good (eps=0.3dx)", v_good, "tab:green")]:
        ax.hist(v, bins=vbins, histtype="step", lw=1.8, label=label, color=color)
    ax.set_xscale("log")
    ax.set_xlabel("|momentum pi| (code units)"); ax.set_ylabel("N particles")
    ax.set_title("Same halo particles' momentum distribution")
    ax.legend()

    outpath = RESULTS_DIR / "stencil_particle_tracking.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
