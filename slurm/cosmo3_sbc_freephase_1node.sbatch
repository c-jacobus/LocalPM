#!/bin/bash
#SBATCH --job-name=hyppm-c3-free
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 08:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-free-%j.out
# SAMPLING_RESULTS 9.91: FREE-PHASE (phases sampled) field-level chains on held-out / training Abacus boxes, the real-data-like pipeline of 9.88's SBC
# pilot (cosmo3.py run: joint HMC on (phases, theta), WF-CR start at Omega_m 0.27, anneal 4:15,3:25, hold 20, potential-width HEFT, cb CAMB, 1x mesh).
# One box per GPU, resumable (same tag = same state.npz). BOXES="b1 b2 b3 b4" sbatch slurm/cosmo3_sbc_freephase_1node.sbatch
set -uo pipefail
BOXES=${BOXES:?set BOXES}
echo "job $SLURM_JOB_ID boxes $BOXES node $SLURM_JOB_NODELIST $(date)"
END=$(( $(date +%s) + 8*3600 - 900 ))
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
  cd /global/u1/c/cjacobus/LocalPM/investigations; g=0
  for b in '"$BOXES"'; do ./cosmo3_sbc_box.sh $g $b '$END' & g=$((g+1)); sleep 20; done; wait'
echo "done $(date)"
