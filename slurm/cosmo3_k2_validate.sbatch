#!/bin/bash
#SBATCH --job-name=k2-validate
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-k2-validate-%j.out
# SAMPLING_RESULTS 9.174: the validation gate of the recalibrated-noise chains (investigations/cosmo3_k2_validate.py), through the chains' own environment
# file; the posterior chains are submitted --dependency=afterok on this job. Also a 6-trajectory sampler smoke with the re-measured masses.
L=/pscratch/sd/c/cjacobus/hyppm_runs/jh128_logs; D=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_dm128; cd /global/u1/c/cjacobus/LocalPM/investigations
run() { ( source cosmo3_jh128_env.sh >/dev/null 2>&1; export MU_J_DSEED=1000 MU_J_NIT=900 K2_KERNEL=$3 K2_S8POW=$4; source cosmo3_jh_dm_mf2w5_L2_k2_env.sh
          export MU_RUN=jscore_$1 MU_JS_LIST=$2 CUDA_VISIBLE_DEVICES=$5 XLA_PYTHON_CLIENT_PREALLOCATE=false; mv ../results/cosmo3_jscore_jscore_$1.json /dev/null 2>&1
          python cosmo3_muse.py jscore > $L/k2val_$1.log 2>&1; mv ../results/cosmo3_jscore_jscore_$1.json ../results/cosmo3_jscore_$1.json ) & }
ABA=$(ls $D | grep -o "fwd_mf2_0[0-9]*" | grep -o "[0-9]\{4\}$" | sed 's/^/aba/' | paste -sd,)
run k2val_mock $(seq -s, -f "mock%g" 1000 1007) "" "" 0; run k2val_aba_kh $ABA lap_lap2 "" 1; run k2val_aba_ks $ABA lap_lap2 2 2
( END=$(( $(date +%s) + 600 )); NB=$(python -c "import json; print(json.load(open('$D/noise_k2_mf2.json'))['L2']['nbar'])"); CK=$(python -c "import json; print(json.load(open('$D/noise_k2_mf2.json'))['L2']['c'])")
  INV_NBAR=$NB INV_K2=$CK INV_CAL=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_jdm2w_calK2/jhmc INV_RUN=jdm2w_k2smoke $L/inv_chain.sh 1009 3 $END > $L/k2val_smoke.log 2>&1 ) &
wait; grep -c "jhmc\] c0 t" $L/k2val_smoke.log
/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python cosmo3_k2_validate.py
