#!/bin/bash
#SBATCH --job-name=muse-dm
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 02:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-muse-dm-%j.out
# SAMPLING_RESULTS 9.166: MUSE on the DM-only 2x-mesh level-2 self-mocks (cosmo3_muse.py rune via $PSCRATCH/hyppm_runs/jh128_logs/muse_dm.sh: one round at the
# ONE worker per GPU (two per GPU halve the total throughput, 9.168 addendum). truth, 32 simulations, mocks 1000-1007 as data, finite-difference H over 12 seeds). RESUMABLE: finished jobs (r0_*.npz) are kept, claim locks without a
# result are removed here. Chain: sbatch --dependency=afterany:<prev> slurm/cosmo3_muse_dm_1node.sbatch (never two at once). Done when round0.json exists;
# then: python investigations/cosmo3_fisher_vs_chain.py
L=/pscratch/sd/c/cjacobus/hyppm_runs/jh128_logs; D=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_muse_dm2w_L2; mkdir -p $D
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date); results so far $(ls $D | grep -c 'npz$')"
[ -f $D/round0.json ] && { echo "round0.json exists: nothing to do"; exit 0; }
for f in $D/r*_*.lock; do [ -f "$f" ] && [ ! -f "${f%.lock}.npz" ] && rm -f "$f"; done
END=$(( $(date +%s) + 2*3600 - 600 ))
for w in 0 1 2 3; do $L/muse_dm.sh $w $w $END >> $L/muse_dm_batch_w$w.log 2>&1 & sleep 3; done; wait
echo "done $(date); results $(ls $D | grep -c 'npz$'); round0.json: $([ -f $D/round0.json ] && echo yes || echo no)"
