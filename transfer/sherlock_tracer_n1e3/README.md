# Transfer bundle: tracer field-level sampling at n = 1e-3 (for a run outside Perlmutter)

Made 2026-12-05 from `/pscratch/sd/c/cjacobus/hyppm_runs` on Perlmutter. The tree under `scratch_runs/` mirrors that directory (named `scratch_runs` here because the repository ignores `hyppm_runs/`; copy its contents INTO your `hyppm_runs/`); `jh128_logs/` holds the
launchers that live in `hyppm_runs/jh128_logs/` (not otherwise in git). Context: `documentation/SAMPLING_RESULTS.md` sections 9.183 - 9.186.

## Contents

| path | what |
|---|---|
| `scratch_runs/omega_fisher_per128_b500_dm_mf2_pyrL2.npy` | DM-only phase-mass preconditioner (`OM_FISHER`); needed to import `cosmo3_muse.py` in any mode |
| `scratch_runs/cosmo3_sbi_jh128/s0_small_128.npy` | expansion-point field (`MU_J_S0` of `cosmo3_jh_dm_mf2w5_L2_env.sh`); not in the request, but the environment file points at it |
| `scratch_runs/cosmo3_muse_trc_cal_n1e3/jhmc/` | phase masses at n 1e-3, b 0.3, GAUSSIAN likelihood (cal.json, cal2.json) |
| `scratch_runs/cosmo3_muse_trp_calL{2,3}/jhmc/` | phase masses at n 1e-3 with the POISSON likelihood, levels 2 / 3 -- the CURRENT default's masses (truth-free anneal uses both) |
| `scratch_runs/cosmo3_muse_trc_cal/jhmc/` | masses at n 0.05 (b 0.5, Gaussian): used by the n 0.05 Fisher |
| `scratch_runs/cosmo3_muse_trc_fish_{n1e3,b03,n5e3,n3e4}_s1000/jhmc/` | Gauss-Newton tracer Fisher at n 1e-3 / 5e-2 / 5e-3 / 3e-4: `fisher_gn.json` + the masses used. The PCG solves (`fishpart_*.npz`, `resp_*.npy`, 268 MB per density) are NOT included -- only needed to redo the assembly |
| `scratch_runs/cosmo3_muse_trc_PPn3_s100{0..3}/jhmc/` | truth-started Poisson-pair chains at n 1e-3 (210-230 trajectories each): `chain_c0.json` and masses. The resume states `state_c0.npz` (16.8 MB each) are NOT in git (the repository ignores arrays; ask if you need them to resume) |
| `jh128_logs/tr_cal.sh`, `tr_cal2.sh`, `tr_cal_lev.sh` | mass calibration (Gaussian; second stage only; Poisson per level) |
| `jh128_logs/reach.sh` | launcher used for the Fisher response solves (`MU_J_RESP=<j>`) and assembly (`MU_J_FISH=1`) |
| `jh128_logs/inv_chain.sh` | truth-started chain |
| `jh128_logs/tr_free.sh` | truth-free chain (pyramid anneal; arms: bias free / held / marginalised, calibrated theta mass, bias-amplitude move) |
| `jh128_logs/nbar_node.sh` | the driver that produced the calibrations, the four Fishers and the PPn3 chains on one node (shows the exact invocations) |

## Things that are not what the request assumed

* **Job 62649458 never ran** (cancelled while pending); the same work was done on an interactive node by `nbar_node.sh`. The products exist and are here.
* **The default changed on 2026-12-04**: `investigations/cosmo3_jh_tracer_env.sh` now defaults to n 1e-3, b 0.3 sampled in the box [0, 0.7], raw Poisson counts +
  the Poisson block-count likelihood (`TR_POISLIK=1`). For that case use the masses `trp_calL{2,3}`, not `trc_cal_n1e3`. The Gauss-Newton Fisher is
  Gaussian-only: run it with `TR_POISLIK=0`.
* The truth-started chains (`trc_PPn3`) were made BEFORE the env default changed, with `TR_B=0.3 TR_FREE=1 TR_NBAR=0.001 TR_POISLIK=1` and the bias box
  [-0.1, 0.7] (TR_B +- 0.4). Resuming them under the new default box [0, 0.7] is harmless (no sample is near either edge) but is a different prior.
* Posteriors are quoted from truth-free chains only; the truth-started ones are invariance / movement tests.

## Porting notes

* Every script hard-codes `/pscratch/sd/c/cjacobus/hyppm_runs` (also inside `investigations/cosmo3_muse.py`, `cosmo3_sbi_score.py`, `omega_hmc_open.py` and
  the `cosmo3_*_env.sh` files) and `/global/u1/c/cjacobus/LocalPM`; the conda env path too. Replace all three.
* The environment chain is `cosmo3_jh128_env.sh` -> `cosmo3_sbi_env.sh`, then `cosmo3_jh_tracer_env.sh` -> `cosmo3_jh_dm_mf2w5_L2_env.sh`.
* These scripts import DISCO-DJ (the `LagrangianCA` environment on Perlmutter: jax 0.9.0, CUDA 12); the `hyperion` environment does not have it.
* The forward caches a split table under `hyppm_runs/omega_split_table_*` on first use (regenerated if absent).
* GPU memory: one chain uses ~7-9 GiB at 128^3 with the 2x force mesh; a trajectory of 8 leapfrog steps + 8 cosmology moves takes ~25 s alone on an A100.
