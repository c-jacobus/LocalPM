#!/bin/bash
#SBATCH -A cusp
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -t 03:00:00
#SBATCH --ntasks-per-node=128
#SBATCH -J ws-nbody
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/weak-scaling-nbody-%x-%j.out
# Gadget-4 / RAMSES weak scaling at 256^3 particles per CPU node (2026-11-26, code-comp/codes_scaling_volume): N = 8 nodes on the uniform 512^3,
# 1 Gpc/h box (the SAME inputs as the measured 1-node runs, slurm/codes_uniform512_*_cpu.sbatch); the 1-node point at this load is the measured
# 256^3 / 500 Mpc/h tier run (tier_cost_cpu.sbatch, res 512). CODE = gadget4 | ramses from --export; node-seconds = wall x nodes.
set -u
EXT=/pscratch/sd/c/cjacobus/ext_codes
export PATH=$EXT/mpich/install/bin:$PATH
NN=$SLURM_NNODES
W=/pscratch/sd/c/cjacobus/hyppm_runs/weak_scaling
if [ "$CODE" = gadget4 ]; then
  cd $W/gadget4_N$NN
  /usr/bin/time -v mpiexec -n $((128 * NN)) $EXT/gadget4/bin/Gadget4_PM512 param.txt > gadget4.log 2> time.log
  echo "rc $?"; grep 'Sync-Point' gadget4.log | tail -1
else
  cd $W/ramses_N$NN
  /usr/bin/time -v mpiexec -n $((128 * NN)) $EXT/ramses/bin/ramses_unigrid3d run.nml > ramses.log 2> time.log
  echo "rc $?"; grep 'Fine step' ramses.log | tail -1
fi
grep -E 'Elapsed|Exit status|Maximum resident' time.log
