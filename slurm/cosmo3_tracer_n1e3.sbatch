#!/bin/bash
#SBATCH --job-name=trn3
#SBATCH -A cusp_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 04:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-trn3-%j.out
# SAMPLING_RESULTS 9.186 (user, 2026-12-04: "run the fisher forecast and poisson chains at n^bar=1e-3"): the linear-Lagrangian-bias tracer at a SURVEY density
# n = 1e-3 (Mpc/h)^-3 (shot noise 1000; was 0.05), b = 0.3 sampled, level 2. (1) phase masses at this noise (trc_cal_n1e3; skipped if present);
# (2) Gauss-Newton field Fisher at the truth of self-mock 1000 (Gaussian white noise 1 / n; 4 response solves, 150 PCG its, FD step 3e-5) -> trc_fish_n1e3_s1000;
# (3) truth-started chains, raw Poisson counts + POISSON likelihood on block cells (9.185), self-mocks 1000-1003, 8-step trajectories -> trc_PPn3_s<seed>. Resumable.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=$R/jh128_logs; E=/global/u1/c/cjacobus/LocalPM/investigations
END_TS=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null) || END_TS=$(( $(date +%s) + 1700 )); END=$(( END_TS - 240 ))
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"; rm -f $R/cosmo3_muse_trc_PPn3_*/jhmc/chain_c*.lock
export TR_B=0.3 TR_NBAR=0.001 TR_FREE=1; C=$R/cosmo3_muse_trc_cal_n1e3/jhmc
[ -f $C/cal2.json ] || { $L/tr_cal.sh trc_cal_n1e3 0 > $L/trc_cal_n1e3.log 2>&1; }
[ -f $C/cal2.json ] || { echo "calibration failed"; tail -5 $L/trc_cal_n1e3.log; exit 1; }
echo "calibration present $(date)"
export INV_ENV=$E/cosmo3_jh_tracer_env.sh INV_CAL=$C INV_L=8
for i in 0 1 2 3; do sd=$((1000+i)); TR_POISLIK=1 INV_RUN=trc_PPn3 $L/inv_chain.sh $sd $i $END >> $L/trc_PPn3_s$sd.log 2>&1 & done
F=$R/cosmo3_muse_trc_fish_n1e3_s1000/jhmc; mkdir -p $F; cp -n $C/cal.json $C/cal2.json $F/
if [ ! -f $F/fisher_gn.json ]; then
  pids=""; for j in 0 1 2 3; do [ -f $F/resp_$j.npy ] && continue; REACH_ENV=$E/cosmo3_jh_tracer_env.sh MU_J_RESP_FDE=3e-5 MU_J_RESP=$j MU_J_RESP_NIT=150 $L/reach.sh trc_fish_n1e3_s1000 c0 $j truth > $L/trc_fish_n1e3_s1000_$j.log 2>&1 & pids="$pids $!"; done
  for p in $pids; do wait $p; done
  REACH_ENV=$E/cosmo3_jh_tracer_env.sh MU_J_RESP_FDE=3e-5 MU_J_FISH=1 $L/reach.sh trc_fish_n1e3_s1000 c0 0 truth > $L/trc_fish_n1e3_s1000_F.log 2>&1; echo "Fisher done $(date)"; grep -h "fish\]" $L/trc_fish_n1e3_s1000_F.log | tail -8
fi
wait; echo "done $(date)"
