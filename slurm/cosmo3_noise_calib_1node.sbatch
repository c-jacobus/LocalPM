#!/bin/bash
#SBATCH --job-name=hyppm-ncal
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 02:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-ncal-%j.out
# SAMPLING_RESULTS 9.137: the stochastic-power table rho(k, mu) and the HEFT coefficient prior calibrated on the 31 Abacus c000 boxes at 128^3
# (cosmo3_muse.py ncal + cosmo3_noise_calib.py), iterations IT0 .. IT1: per iteration all Abacus boxes + 24 self-mocks whose noise is drawn from the current
# table, 100-its phase MAPs with the coefficients fixed, 8 processes over the 4 GPUs, then the table update. Starts from noise_tab/tab_it<IT0>.npz.
#   sbatch --export=ALL,IT0=1,IT1=3 slurm/cosmo3_noise_calib_1node.sbatch      -> $PSCRATCH/hyppm_runs/noise_tab/tab_it<IT1+1>.npz (= tab_latest.npz)
set -uo pipefail
export IT0=${IT0:-0} IT1=${IT1:-2}
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date): iterations $IT0..$IT1"
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh128_env.sh
  R=/pscratch/sd/c/cjacobus/hyppm_runs; L=$R/jh128_logs; export MU_RUN=ncal128 MU_J_NOISE=tabg MU_J_NOISE_SIM=1 MU_J_NIT=100 MU_J_B=1 MU_J_INT=split
  export MU_P0=0.14302696453119998,3.0366466285505247,0.6736,${HEFT:-1.132,0.621,-0.305,-4.976}      # mocks at the HEFT coefficients refitted on Abacus at this grid (iteration 0)
  BOX=($(ls $R/cosmo3_sbi_aba128 | grep "^sim_" | sed "s/sim_0*//; s/.npz//")); echo "${#BOX[@]} Abacus boxes"
  for it in $(seq $IT0 $IT1); do export MU_J_NOISE_TAB=$R/noise_tab/tab_it$it.npz; [ -f $MU_J_NOISE_TAB ] || { echo "missing $MU_J_NOISE_TAB"; exit 1; }
    for g in 0 1 2 3; do
      la=""; for i in $(seq $g 4 $(( ${#BOX[@]} - 1 ))); do la="$la,aba${BOX[$i]}"; done; lm=""; for i in $(seq $g 4 23); do lm="$lm,mock$(( 2101 + 100 * it + i ))"; done
      CUDA_VISIBLE_DEVICES=$g MU_J_TAG=it${it}_aba$g MU_J_NCAL_LIST=${la#,} python cosmo3_muse.py ncal > $L/ncal_it${it}_aba$g.log 2>&1 &
      CUDA_VISIBLE_DEVICES=$g MU_J_TAG=it${it}_mock$g MU_J_NCAL_LIST=${lm#,} python cosmo3_muse.py ncal > $L/ncal_it${it}_mock$g.log 2>&1 &
    done; wait
    python cosmo3_noise_calib.py $it || exit 1
  done'
echo "done $(date)"
