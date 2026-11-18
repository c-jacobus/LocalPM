#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q regular -N 1 --gpus-per-node 4 -t 03:00:00 -J hyppm-hmc-drvmem
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/hmc-driver-mem-4x4x2-%j.out
# 2026-10-27: the memory-aware GPU driver at the production layout (4 x 4 x 2 of C = 256 + 24 = 2 x 2 x 1 Gpc/h, one node, lite, mock,
# open tile + lptbc + convf, HEFT channels with profiled coefficients): (cpu) the CPU driver with the sharded pinned D2H + host-fold
# fixes; (gpu) LA_DRIVER_DEV=gpu, channels one at a time, outputs accumulated on the host; (gpu_plcdev) + LH_PLC_DEV=1 (the channel
# stack accumulated on GPU 0). 2 trajectories of L = 8 each; setup + level Fishers copied from the 2026-10-25 run (job 60225074);
# LA_MEMPROBE=1 prints GPU 0's use around the first gradient.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations
export JAX_ENABLE_X64=1 CH_KERNEL=gauss LH_NP=12 LH_IC=fftfree LH_TRACER=heft LH_RECOMPUTE=1 LH_NDEV=4 LH_DEVCACHE=lite LH_LR=lptbc
export LH_NCH=4 LH_NZ=2 LA_MODE=hmc LA_HMC_N=2 LA_HMC_L=8 LA_HMC_ADAPT=0 LA_HMC_EPS0=0.01 LA_SMOKE=1 LA_AUTORESUME=0 LA_MASS_REFRESH= LA_STRIDE=1
export LH_PROF=1 LA_MEMPROBE=1
O=/global/u1/c/cjacobus/LocalPM/results
R=/pscratch/sd/c/cjacobus/hyppm_runs
SRC=$R/lightcone_map_sharded_hmc_drvdev_442_cpu_60225074
for v in ${HM_VARIANTS:-cpu gpu gpu_plcdev}; do
  tag=hmc_drvmem_442_${v}_${SLURM_JOB_ID}; D=$R/lightcone_map_sharded_$tag
  mkdir -p $D/hmc; cp $SRC/setup_r0.npz $SRC/pm_order.json $D/; cp $SRC/hmc/level_fisher.json $D/hmc/
  extra=""; [ $v = gpu ] && extra="LA_DRIVER_DEV=gpu"; [ $v = gpu_plcdev ] && extra="LA_DRIVER_DEV=gpu LH_PLC_DEV=1"
  log=$O/hmc-driver-mem-4x4x2-${SLURM_JOB_ID}-$v.log
  echo "=== $(date +%T) $v ($extra)"
  env $extra /usr/bin/time -v python lightcone_map_sharded.py 256 24 $tag > $log 2>&1
  grep -E "\[hmc\] start|memprobe|traj |\[hmc-time\]|Traceback|Error|Maximum resident" $log | grep -v "^E10" | tail -9 | cut -c1-800
done
