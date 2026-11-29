#!/bin/bash
#SBATCH -A cusp
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=128
#SBATCH -t 10:00:00
#SBATCH -J ram-uni512
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/codes-uniform512-ramses-%j.out
# RAMSES (AMR, levels 9-12) on the uniform 512^3, 1 Gpc/h box, same 2LPT state as the Gadget-4 job; one whole Perlmutter CPU node, 128 MPI
# ranks -> the measured bar of code-comp/codes_Tk_rk_matched_times_combined (plot_codes_tk_rk.py reads ramses_hi_batch/time.log). 2026-11-24.
export PATH=/pscratch/sd/c/cjacobus/ext_codes/mpich/install/bin:$PATH
cd /pscratch/sd/c/cjacobus/hyppm_runs/zoom_suite/ramses_hi_batch
/usr/bin/time -v mpiexec -n 128 /pscratch/sd/c/cjacobus/ext_codes/ramses/bin/ramses_unigrid3d run.nml > ramses.log 2> time.log
echo "rc $?"; tail -25 time.log; grep 'Fine step' ramses.log | tail -1
