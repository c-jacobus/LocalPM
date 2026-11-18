#!/bin/bash
#SBATCH --job-name=hyppm-c3-fixband
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-fixband-%j.out
# SAMPLING_RESULTS 9.70, job 2 (the 9.69 list, item 2): the 7.56 h fixed-phase chains (Abacus ph3001 sat, true phases, coefficients marginalised, EH data)
# BAND-LIMITED inside the bias marginal by a hard isotropic Fourier cut (OM_LIK_KMASK: an exact projection, no tempering) at k_cap 0.15 / 0.2 / 0.25,
# both FoG kernels (mixture f_s 0.30 sigma 7; virial alpha 0.6 f_s 0.9), plus the level-3 pyramid reference (= 7.56 h: sigma_8 0.858 / 0.862) and
# self-mock controls (mixture, seed 0) at k_cap 0.15 / 0.25 / level 3. Each chain ends with the residual / noise shell powers (C3F_RESID) at the
# fiducial and at the posterior mean. Read: sigma_8 (and h) against k_cap per kernel, controls at the truth; the residual P0 / N per shell.
set -uo pipefail
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"
END=$(( $(date +%s) + 4*3600 - 900 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
  cd /global/u1/c/cjacobus/LocalPM/investigations; source abacus_heft_chain_env.sh
  R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results; END='$END'; A=$R/abacus_heft_fixed_a1.0177/data_ph3001_sat.npz
  export OM_FS=0.30 OM_SIG=7 OM_SEED=0 C3F_N=4000 C3F_PROP=0.0052,0.082,0.012 C3F_RESID=1 OM_END_TIME=$END
  MIX="OM_FOG_KERNEL=exact"; VIR="OM_FOG_KERNEL=virial OM_VIR_ALPHA=0.6 OM_VIR_FS=0.9"
  run() { local G=$1 T=$2; shift 2; CUDA_VISIBLE_DEVICES=$G env "$@" OM_TAG=$T python cosmo3.py fixed > $L/cosmo3-fixed-band-$T.out 2>&1 & }
  run 0 band_ph3001_mix_k015  OM_DATA_FILE=$A $MIX OM_LIK_KMASK=0.15
  run 0 band_ph3001_mix_k020  OM_DATA_FILE=$A $MIX OM_LIK_KMASK=0.20
  run 0 band_mock0_mix_k015                    $MIX OM_LIK_KMASK=0.15
  run 1 band_ph3001_mix_k025  OM_DATA_FILE=$A $MIX OM_LIK_KMASK=0.25
  run 1 band_ph3001_mix_lev3  OM_DATA_FILE=$A $MIX
  run 1 band_mock0_mix_k025                    $MIX OM_LIK_KMASK=0.25
  run 2 band_ph3001_vir_k015  OM_DATA_FILE=$A $VIR OM_LIK_KMASK=0.15
  run 2 band_ph3001_vir_k025  OM_DATA_FILE=$A $VIR OM_LIK_KMASK=0.25
  run 3 band_ph3001_vir_lev3  OM_DATA_FILE=$A $VIR
  run 3 band_mock0_mix_lev3                    $MIX
  wait
  python - <<PY
import json, glob
for f in sorted(glob.glob("$L/cosmo3_fixed_band_*.json")):
    d = json.load(open(f)); p = d["posterior_second_half"]; r = d.get("resid_pk", {}).get("posterior_mean", {})
    print(f.split("/")[-1][13:-5], d["kernel"], "n", d["n"], "acc %.2f" % d["acc"], "Om %.4f+-%.4f s8 %.4f+-%.4f h %.4f+-%.4f" % (*p["Omega_m"], *p["sigma_8"], *p["h"]), "P0/N", [round(v, 2) for v in r.get("P0_over_N", [])])
PY'
echo "done $(date)"
