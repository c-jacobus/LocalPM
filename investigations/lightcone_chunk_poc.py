"""Single-chunk lightcone proof of concept: the observer's own corner chunk (I=0, J=0), containing
the global origin (0,0,0) itself, so r_min=0 -> a_end=1.0 (must run all the way to z=0, the most
expensive chunk in the whole 5x5x1 layout -- every other chunk has r_min>0 and stops earlier).

Validates the onion-shell mechanism (lightcone_selection.py) against REAL driver.run_no_split
dynamics (not just the synthetic tests in lightcone_selection.py's own __main__) before scaling to
the full 25-chunk assembly.
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import driver, forcesplit, hyperbolic

from lightcone_geometry import build_lightcone_geometry, COSMO_KWARGS
from lightcone_selection import select_lightcone_shell

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "lightcone"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RES = 128
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
N_P = 16
SEED = 0
CS = 1.0


def main():
    t0 = time.time()
    geo = build_lightcone_geometry()
    comoving_dist, r_to_z = geo["comoving_dist"], geo["r_to_z"]

    r_min_chunk = 0.0  # observer sits exactly at this chunk's own corner
    r_max_chunk = float(onp.sqrt(3 * BOXSIZE ** 2))
    z_near = float(r_to_z(r_min_chunk))
    z_far = float(r_to_z(r_max_chunk))
    a_end = 1.0 / (1.0 + z_near)
    print(f"chunk (0,0): r in [{r_min_chunk:.1f}, {r_max_chunk:.1f}] Mpc/h -> "
         f"z in [{z_near:.4f}, {z_far:.4f}] -> a_end={a_end:.6f}")

    print(f"=== Building DiscoDJ IC: RES={RES}, BOXSIZE={BOXSIZE}, z_init={Z_INIT} ===")
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q, dtype=jnp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini_mesh, dtype=jnp.float64).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_mesh, dtype=jnp.float64).reshape(-1, 3)
    n_part_tot = q.shape[0]
    print(f"    ... {time.time()-t0:.1f}s, n_part_tot={n_part_tot}")

    k_f = 2 * onp.pi / BOXSIZE
    tau = hyperbolic.critical_damping(CS, k_f)

    t1 = time.time()
    print(f"=== Running run_no_split, N_P={N_P}, a_ini={A_INI:.6f} -> a_end={a_end:.6f} ===")
    out = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES,
                              A_INI, a_end, N_P, cs=CS, tau=tau, apply_correction=True,
                              collect_all=True)
    print(f"    ... {time.time()-t1:.1f}s, final a={out['a']}")

    x0, _ = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
    snapshots = [{"a": A_INI, "pos": onp.asarray(x0)}]
    for h in out["history"]:
        snapshots.append({"a": h["a"], "pos": onp.asarray(h["pos"])})

    t2 = time.time()
    print("=== Applying onion-shell lightcone selection ===")
    sel = select_lightcone_shell(snapshots, comoving_dist, observer_pos=onp.zeros(3))
    frac_crossed = float(sel["crossed"].mean())
    print(f"    ... {time.time()-t2:.1f}s, fraction crossed = {frac_crossed:.6f}")
    assert frac_crossed > 0.999, f"expected essentially all particles to cross, got {frac_crossed}"

    pos_lc = sel["pos_global"]
    r_lc = onp.linalg.norm(pos_lc, axis=-1)
    z_lc = sel["z_cross"]

    n_bins = 12
    r_edges = onp.linspace(0, r_max_chunk, n_bins + 1)
    print("\n  r_bin_lo   r_bin_hi   n_part   mean(z_cross)   expected z(r_mid)")
    for i in range(n_bins):
        mask = (r_lc >= r_edges[i]) & (r_lc < r_edges[i + 1])
        r_mid = 0.5 * (r_edges[i] + r_edges[i + 1])
        z_exp = float(r_to_z(r_mid))
        z_mean = float(z_lc[mask].mean()) if mask.any() else float("nan")
        print(f"  {r_edges[i]:8.1f}  {r_edges[i+1]:8.1f}  {int(mask.sum()):7d}   {z_mean:10.4f}   {z_exp:10.4f}")

    onp.savez_compressed(
        OUT_DIR / "chunk00_poc.npz",
        pos_lc=pos_lc.astype(onp.float32), z_lc=z_lc.astype(onp.float32),
        a_cross=sel["a_cross"].astype(onp.float32), crossed=sel["crossed"],
    )
    summary = {
        "res": RES, "boxsize": BOXSIZE, "z_init": Z_INIT, "n_p": N_P, "a_end": a_end,
        "z_near": z_near, "z_far": z_far, "n_part_tot": int(n_part_tot),
        "frac_crossed": frac_crossed, "wall_time_s": time.time() - t0,
    }
    with open(OUT_DIR / "chunk00_poc_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
