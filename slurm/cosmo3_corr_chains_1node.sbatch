#!/bin/bash
#SBATCH --job-name=corr-ch
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 02:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-corr-chains-%j.out
# SAMPLING_RESULTS 9.168: continue the truth-started chains with the coarse-grid Laplacian correction (resumable: MU_J_RESUME=1). SET=aba: Abacus boxes
# 3000-3002, double kernel marginalised + the 3-number correction held (6 chains); SET=mock: self-mocks 1000-1003, double kernel marginalised under N(0, f^2 cov),
# f = 1, 10 (8 chains). Chain: sbatch --dependency=afterany:<prev> --export=ALL,SET=... (never two of the same SET at once).
L=/pscratch/sd/c/cjacobus/hyppm_runs/jh128_logs; D=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_dm128; END=$(( $(date +%s) + 2*3600 - 600 )); g=0
echo "job $SLURM_JOB_ID set ${SET:?SET=aba|mock} node $SLURM_JOB_NODELIST $(date)"
if [ "$SET" = aba ]; then
  for b in 3000 3001 3002; do for a in "lap_lap2 marg" "amp_lap2 fixed"; do set -- $a; $L/aba_inv_corr.sh $b 2 $1 $2 $(( g % 4 )) $END >> $L/ainv_L2_C$1-$2_b$b.log 2>&1 & g=$(( g + 1 )); done; done
else
  for f in 1 10; do for s in 1000 1001 1002 1003; do OM_MODEL_CORR=$D/corr_coarse_mf2.json:L2:lap_lap2 OM_MODEL_CORR_MODE=marg OM_MODEL_CORR_MEAN0=1 OM_MODEL_CORR_INFL=$f INV_RUN=jdm2w_invCx$f $L/inv_chain.sh $s $(( g % 4 )) $END >> $L/invCx${f}_s$s.log 2>&1 & g=$(( g + 1 )); done; done
fi
wait; echo "done $(date)"
