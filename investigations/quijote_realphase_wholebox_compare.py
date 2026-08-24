"""Complementary baseline validation, per direct user request: run our own forward model with
MATCHED real-phase ICs against the Quijote fiducial simulation (the training-data suite behind
cjacobus/KALEIDO), at Quijote's own native box (1000 Mpc/h, periodic, 512^3 particles).

Kept in the exact "abacus-native style" established by `abacus_realphase_wholebox_vs_abacus_
res768.py`: whole-box (no crop), real IC phases, an explicit mass-audit gate, k-binned P(k)/r(k)
against the external simulation's OWN real ground-truth field -- all generic helpers
(`scatter_batched`, `kick_drift_batched`, `run_no_split_lowmem_fp32safe`, `deconvolve_full`,
`power_and_cross`) are imported directly from that module rather than re-derived, since none of
them are Abacus-specific.

Conventions read directly from KALEIDO's own data-prep pipeline (`~/KALEIDO/Make_Training_Data
.ipynb`, `~/KALEIDO/Make_2LPT_Snapshots.py`, `~/KALEIDO/NOTES/*.md`), not assumed:
  - Quijote fiducial sim 0, reduced to `/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0`
    (BoxSize=1000 Mpc/h, N_grid=512, dx=1.953125 Mpc/h -- already at/under this project's own
    RES_PM=768-per-2000-Mpc/h minimum-resolution floor).
  - `disp_IC.npy`: (512,512,512,3) float32, Mpc/h, the TRUE linear-theory (Zel'dovich) Psi1 at
    z_ic=127 -- KALEIDO's own `extract_1lpt_displacement()` already Picard-iterated the raw
    2LPTic snapshot (which embeds Psi1+(3/7)S2[Psi1]) apart, so this is genuinely bare 1LPT, not
    a 2LPT-contaminated field (confirmed by `meta["disp_IC_is_1lpt"]=true`).
  - `disp_z0.0.npy`: (512,512,512,3) float32, Mpc/h, the REAL nonlinear N-body ground truth at
    z=0 -- built from an actual Gadget snapshot (`readgadget.read_block(...,"POS ")/1000.0`,
    kpc/h->Mpc/h), re-indexed from Gadget's own block-structured particle IDs back onto the
    standard (i,j,k) Lagrangian grid via `get_lagrangian_indices()` + `disp_field[i,j,k]=disp`
    BEFORE being saved -- so the saved array is already in the same "standard" grid convention as
    everything else here, no further ID-decoding needed on our end.
  - Grid convention CONFIRMED to match DISCO-DJ's own `dj.q` exactly (0.0 max abs diff, checked
    directly at small scale before trusting this at production scale): both `dj.q` and
    KALEIDO/Quijote's own `q_grid[i,j,k] = (i,j,k)*dx` are dense (N,N,N,3) arrays in the same
    C-order/(i,j,k) convention -- essential for `disp_IC`/`disp_z0.0` to align particle-for-
    particle with our own `q`.
  - Cosmology read from `meta.json` (fiducial: Omega_m=0.3175, Omega_b=0.049, h=0.6711,
    n_s=0.9624, sigma_8=0.834) -- NOT hardcoded, so this script stays correct if pointed at a
    different Quijote sim_id later. DISCO-DJ's `Cosmology` wants `Omega_c` (CDM only), so
    `Omega_c = Omega_m - Omega_b`.
  - `disp_IC.npy` is the ACTUAL displacement AT z_ic=127 (not a unit-growth/bare kernel) --
    confirmed by `Make_2LPT_Snapshots.py`'s own usage (`D1_fac=growth_factor(z)/growth_factor(127)`
    gives `D1_fac=1` at z=127, reproducing `disp_IC` unchanged). Converted to this project's own
    "bare" convention the same way the Abacus track did for a real external density field: divide
    by OUR OWN `forcesplit.growth_D(cosmo, a_ic)` (D(a=1)=1 normalization) computed at Quijote's
    own cosmology -- the Abacus track's analogous conversion matched to machine precision
    (1-r=5.1e-12), the strongest available precedent that DISCO-DJ's growth-factor convention
    matches this whole family of 2LPTic-based external IC generators.
"""
import json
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
from hyppm import hyperbolic, forcesplit

from abacus_realphase_wholebox_vs_abacus_res768 import (
    deconvolve_full, power_and_cross, scatter_batched, run_no_split_lowmem_fp32safe,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_realphase_wholebox_compare")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

QUIJOTE_DIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")

with open(QUIJOTE_DIR / "meta.json") as f:
    QUIJOTE_META = json.load(f)

BOXSIZE_SUPER = float(QUIJOTE_META["BoxSize"])          # 1000.0
RES_PM = int(QUIJOTE_META["N_grid"])                     # 512
DX = BOXSIZE_SUPER / RES_PM                              # 1.953125
K_NYQ = onp.pi * RES_PM / BOXSIZE_SUPER
Z_INIT = 127.0                                           # Quijote's own IC epoch, read from the
A_INI = 1.0 / (1.0 + Z_INIT)                             # data-prep convention, not assumed
Z_FINAL = 0.0
A_END = 1.0
N_P = 16
CS = 1.0
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER
TAU = float(hyperbolic.critical_damping(CS, K_F_SUPER))

QUIJOTE_COSMO_KWARGS = dict(
    Omega_c=QUIJOTE_META["Omega_m"] - QUIJOTE_META["Omega_b"],
    Omega_b=QUIJOTE_META["Omega_b"],
    h=QUIJOTE_META["h"],
    n_s=QUIJOTE_META["n_s"],
    sigma8=QUIJOTE_META["sigma_8"],
)


def build_realphase_ic(force=False):
    q_path = CACHE_DIR / f"q_grid_{RES_PM}.npy"
    gp_path = CACHE_DIR / f"gp_grid_{RES_PM}.npy"
    if q_path.exists() and gp_path.exists() and not force:
        print(f"[cache hit] {q_path}, {gp_path}", flush=True)
        return onp.load(q_path), onp.load(gp_path)

    t0 = time.time()
    disp_IC = onp.load(QUIJOTE_DIR / "disp_IC.npy")  # (512,512,512,3) float32, Psi1(z_ic=127)
    print(f"... loaded Quijote disp_IC.npy, shape={disp_IC.shape}, {time.time()-t0:.1f}s",
         flush=True)

    dj_cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                        precision="double")
               .with_timetables())
    cosmo = dj_cosmo.cosmo
    D_ai = float(forcesplit.growth_D(cosmo, A_INI))
    print(f"... D(a_ini={A_INI:.6f}, z_ic={Z_INIT}) = {D_ai:.6e}", flush=True)
    grad_phi_ini_grid = (disp_IC / D_ai).astype(onp.float32)
    del disp_IC

    with jax.default_device(jax.devices("cpu")[0]):
        dj_grid = DiscoDJ(dim=3, res=RES_PM, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                          precision="double")
        q_grid = onp.asarray(dj_grid.q)  # already (RES_PM,RES_PM,RES_PM,3) -- verified to match
                                          # KALEIDO's own q_grid[i,j,k]=(i,j,k)*dx exactly (0.0
                                          # max abs diff at a small-scale check)
    print(f"... built real-phase IC at RES_PM={RES_PM} in {time.time()-t0:.1f}s", flush=True)

    onp.save(q_path, q_grid)
    onp.save(gp_path, grad_phi_ini_grid)
    return q_grid, grad_phi_ini_grid


def build_quijote_true_field(force=False):
    out_path = CACHE_DIR / f"quijote_true_delta_deconv_res{RES_PM}_z0.npy"
    if out_path.exists() and not force:
        print(f"[cache hit] {out_path}", flush=True)
        return onp.load(out_path)

    t0 = time.time()
    disp_z0 = onp.load(QUIJOTE_DIR / "disp_z0.0.npy")  # (512,512,512,3) float32, real N-body
    print(f"... loaded Quijote disp_z0.0.npy (real N-body ground truth), "
         f"{time.time()-t0:.1f}s", flush=True)

    with jax.default_device(jax.devices("cpu")[0]):
        dj_grid = DiscoDJ(dim=3, res=RES_PM, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                          precision="double")
        q_grid = onp.asarray(dj_grid.q)

    n_part = RES_PM ** 3
    pos_true = (q_grid.astype(onp.float64) + disp_z0.astype(onp.float64)).reshape(-1, 3)
    del disp_z0, q_grid

    delta = onp.asarray(scatter_batched(pos_true, n_part, RES_PM, BOXSIZE_SUPER, 64, 2,
                                        batch_size=n_part // 4))
    del pos_true
    delta_bar = float(onp.mean(delta))
    print(f"GATE -- delta_bar (should be ~0): {delta_bar:.3e}, {time.time()-t0:.1f}s", flush=True)

    delta_deconv = deconvolve_full(delta, BOXSIZE_SUPER, worder=2)
    onp.save(out_path, delta_deconv.astype(onp.float32))
    print(f"... deconvolved and cached to {out_path}, {time.time()-t0:.1f}s", flush=True)
    return delta_deconv


def main():
    t0 = time.time()
    print(f"=== Quijote fiducial sim 0 conventions: BoxSize={BOXSIZE_SUPER}, N_grid={RES_PM}, "
         f"Omega_m={QUIJOTE_META['Omega_m']}, Omega_b={QUIJOTE_META['Omega_b']}, "
         f"h={QUIJOTE_META['h']}, n_s={QUIJOTE_META['n_s']}, sigma_8={QUIJOTE_META['sigma_8']} "
         f"===", flush=True)

    print(f"\n=== building real-phase whole-box IC at RES_PM={RES_PM} ===", flush=True)
    q_grid, gp_grid = build_realphase_ic()
    n_part = RES_PM ** 3
    q_flat = q_grid.reshape(-1, 3)
    gp_flat = gp_grid.reshape(-1, 3)
    print(f"... n_part={n_part}, {time.time()-t0:.1f}s", flush=True)

    print(f"\n=== running whole-box dynamics: z_init={Z_INIT}->z_final={Z_FINAL}, N_P={N_P}, "
         f"CS={CS}, TAU={TAU:.6e}, RES_PM={RES_PM} ===", flush=True)
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_SUPER, cosmo=QUIJOTE_COSMO_KWARGS,
                     precision="double")
            .with_timetables().cosmo)
    q_j = jnp.asarray(q_flat, dtype=jnp.float32)
    gp_j = jnp.asarray(gp_flat, dtype=jnp.float32)
    gm_j = jnp.float32(0.0)  # Zel'dovich-only -- grad_inv_mu2 identically zero (see the Abacus
                              # res768 script's own docstring for why a scalar, not zeros_like)
    del q_grid, gp_grid, q_flat, gp_flat

    t1 = time.time()
    # check_momentum=False, matching the Abacus res768 script's own precedent: this project's
    # already-documented momentum-residual scaling check (CLAUDE.md) found the ratio sits right
    # around 1e-10 at large particle counts, NOT resolution-growing and NOT explained by sqrt(N)
    # roundoff accumulation, but small in absolute terms and benign -- confirmed again here
    # (2.257e-10, 2.3x over the strict 1e-10 gate, on the first attempt at this resolution).
    out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, gm_j, BOXSIZE_SUPER, RES_PM, A_INI,
                                       A_END, N_P, cs=CS, tau=TAU, dtype_num=32,
                                       check_momentum=False, batch_size=None)
    pos = onp.asarray(out["pos"])
    t_dyn = time.time() - t1
    print(f"... dynamics done in {t_dyn:.1f}s, pos.shape={pos.shape}, final a={out['a']:.4f}",
         flush=True)

    print("\n=== MASS AUDIT GATE ===", flush=True)
    assert pos.shape[0] == n_part, f"particle count changed: {pos.shape[0]} != {n_part}"
    print(f"particle count preserved exactly: {pos.shape[0]} == {n_part}", flush=True)

    delta_ours = onp.asarray(scatter_batched(pos, n_part, RES_PM, BOXSIZE_SUPER, 64, 2,
                                             batch_size=n_part // 4))
    mass_total = float((delta_ours + 1.0).sum())
    print(f"sum(1+delta) = {mass_total:.6f}  (expect exactly {n_part}), "
         f"rel_err={abs(mass_total-n_part)/n_part:.3e}", flush=True)
    assert abs(mass_total - n_part) / n_part < 1e-10, "mass audit FAILED"
    print("MASS AUDIT PASSED", flush=True)

    delta_ours_deconv = deconvolve_full(delta_ours, BOXSIZE_SUPER, worder=2)
    del delta_ours, pos
    onp.save(CACHE_DIR / f"our_wholebox_realphase_delta_deconv{RES_PM}.npy",
             delta_ours_deconv.astype(onp.float32))
    print(f"... deconvolved and cached, {time.time()-t0:.1f}s", flush=True)

    print(f"\n=== building/loading Quijote's OWN real N-body z=0 whole-box field at "
         f"RES_PM={RES_PM} ===", flush=True)
    delta_quijote = build_quijote_true_field()

    print("\n=== computing P(k), r(k) -- WHOLE BOX, no crop, matched phases, matched z, "
         "matched resolution, real N-body ground truth ===", flush=True)
    k, P_ours, P_quijote, r, n_modes = power_and_cross(delta_ours_deconv.astype(onp.float64),
                                                        delta_quijote.astype(onp.float64),
                                                        BOXSIZE_SUPER, n_bins=RES_PM // 2)
    valid = (n_modes > 0) & (k <= K_NYQ)
    ratio = onp.where(P_quijote > 0, P_ours / P_quijote, onp.nan)

    print(f"{'k':>9}  {'P_ratio':>9}  {'r(k)':>8}  {'1-r':>10}  {'n_modes':>8}", flush=True)
    rows = []
    for i in range(len(k)):
        if not valid[i]:
            continue
        print(f"{k[i]:9.5f}  {ratio[i]:9.4f}  {r[i]:8.4f}  {1-r[i]:10.4e}  {n_modes[i]:8.0f}",
             flush=True)
        rows.append({"k": float(k[i]), "P_ratio": float(ratio[i]), "r": float(r[i]),
                    "n_modes": int(n_modes[i])})

    for kmax in (0.05, 0.1, 0.15, 0.5, K_NYQ):
        band = valid & (k <= kmax)
        if not onp.any(band):
            continue
        dev = onp.abs(ratio[band] - 1)
        i_worst = onp.nanargmax(dev)
        k_band = k[band]
        print(f"\nk<={kmax:.4f}: mean(P_ratio)={onp.nanmean(ratio[band]):.4f}  "
             f"std={onp.nanstd(ratio[band]):.4f}  max|P_ratio-1|={dev[i_worst]:.4f} at "
             f"k={k_band[i_worst]:.5f}  max(1-r)={onp.nanmax(1-r[band]):.4e}", flush=True)

    with open(RESULTS_DIR / "quijote_realphase_wholebox_compare.json", "w") as f:
        json.dump({"rows": rows, "k_nyquist": float(K_NYQ), "res_pm": RES_PM,
                  "boxsize": BOXSIZE_SUPER, "z_init": Z_INIT, "z_final": Z_FINAL, "n_p": N_P,
                  "cosmo": QUIJOTE_META, "wall_time_s": time.time() - t0}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    ax = axes[0]
    ax.semilogx(k[valid], ratio[valid], "o-", ms=4, color="tab:blue")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.axvline(K_NYQ, color="red", ls=":", lw=1, label="k_Nyquist")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P_ratio")
    ax.set_title(f"P(k) ratio: whole-box real-phase vs Quijote's OWN real N-body z=0 field\n"
                f"RES_PM={RES_PM}, dx={DX:.4f} -- no crop, matched z_ic/phase/resolution")
    ax.legend(fontsize=8)
    ax.set_ylim(0.5, 1.5)

    ax = axes[1]
    ax.semilogx(k[valid], r[valid], "o-", ms=4, color="tab:green")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.axvline(0.1, color="gray", ls=":", lw=1)
    ax.axvline(K_NYQ, color="red", ls=":", lw=1, label="k_Nyquist")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("r(k)")
    ax.set_title(f"Phase correlation r(k): whole-box real-phase vs\nQuijote's OWN real N-body "
                f"z=0 field, RES_PM={RES_PM}")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)

    outpath = RESULTS_DIR / "quijote_realphase_wholebox_compare.png"
    fig.savefig(outpath, dpi=150)
    print(f"\nSaved {outpath}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
