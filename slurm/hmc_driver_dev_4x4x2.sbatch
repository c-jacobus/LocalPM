#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q regular -N 1 --gpus-per-node 4 -t 02:00:00 -J hyppm-hmc-drvdev
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/hmc-driver-dev-4x4x2-%j.out
# 2026-10-24: the HMC loop at the production layout (2 x 2 x 1 Gpc/h = 4 x 4 x 2 chunks of C = 256 + 24, one node, 4 GPUs, mock,
# open tile + lptbc + convf, HEFT, lite device mode as the BGS_ANY launcher): the driver's arithmetic on the CPU (default) vs GPU 0
# (LA_DRIVER_DEV=gpu + LH_PLC_DEV=1), 2 trajectories of L = 8 each, [hmc-time] budget, GPU memory per device sampled every second.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations
export JAX_ENABLE_X64=1 CH_KERNEL=gauss LH_NP=12 LH_IC=fftfree LH_TRACER=heft LH_RECOMPUTE=1 LH_NDEV=4 LH_DEVCACHE=lite LH_LR=lptbc
export LH_NCH=4 LH_NZ=2 LA_MODE=hmc LA_HMC_N=2 LA_HMC_L=8 LA_HMC_ADAPT=0 LA_HMC_EPS0=0.01 LA_SMOKE=1 LA_AUTORESUME=0 LA_MASS_REFRESH= LA_STRIDE=1 LH_PROF=1
O=/global/u1/c/cjacobus/LocalPM/results
for v in cpu gpu; do
  log=$O/hmc-driver-dev-4x4x2-${SLURM_JOB_ID}-$v.log
  extra=""; [ $v = gpu ] && extra="LA_DRIVER_DEV=gpu LH_PLC_DEV=1"
  echo "=== $(date +%T) driver $v ($extra)"
  (mx="0 0 0 0"; while true; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' '); echo "$u" >> $log.mem; sleep 2; done) & mp=$!
  env $extra /usr/bin/time -v python lightcone_map_sharded.py 256 24 hmc_drvdev_442_${v}_${SLURM_JOB_ID} > $log 2>&1
  kill $mp
  grep -E "\[hmc\] start|traj |\[hmc-time\]|Traceback|Error|Maximum resident" $log | grep -v "^E10" | tail -8 | cut -c1-700
  python3 -c "
import numpy as np; a = np.loadtxt('$log.mem'); print('    GPU MiB peak per device', a.max(0).astype(int).tolist())"
done
