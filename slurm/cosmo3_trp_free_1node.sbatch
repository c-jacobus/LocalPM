#!/bin/bash
#SBATCH --job-name=trpf
#SBATCH -A cusp_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-trpf-%j.out
# SAMPLING_RESULTS 9.186 (user, 2026-12-04: "target 10^-3 and the Poisson pair ... submit new jobs to run truth-free chains"): TRUTH-FREE joint HMC of the default
# tracer case (cosmo3_jh_tracer_env.sh: n 1e-3, b 0.3 sampled, raw Poisson counts + Poisson block-count likelihood), self-mock DSEED, 4 chains (one per GPU) from
# different prior-box theta draws and tempered phase starts, pyramid anneal 31.2 -> 15.6 Mpc/h cells, masses trp_calL{3,2}. Resumable (chain afterany).
#   sbatch --export=ALL,DSEED=1000 slurm/cosmo3_trp_free_1node.sbatch
export DSEED=${DSEED:-1000}; XRUN=${XRUN:-trpf_s$DSEED}
L=/pscratch/sd/c/cjacobus/hyppm_runs/jh128_logs; END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 14400 )); END=$(( END_TS - 480 ))
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date): run $XRUN mock $DSEED"; rm -f /pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_muse_$XRUN/jhmc/chain_c*.lock
for i in 0 1 2 3; do $L/tr_free.sh $XRUN $i $END >> $L/${XRUN}_c$i.log 2>&1 & done; wait; echo "done $(date)"
for i in 0 1 2 3; do grep '^\[jhmc\] c'$i' t' $L/${XRUN}_c$i.log | tail -1 | cut -c1-160; done
