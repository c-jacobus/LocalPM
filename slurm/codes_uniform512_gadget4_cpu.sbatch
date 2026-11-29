#!/bin/bash
#SBATCH -A cusp
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=128
#SBATCH -t 12:00:00
#SBATCH -J g4-uni512
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/codes-uniform512-gadget4-%j.out
# Gadget-4 (TreePM) on the uniform 512^3, 1 Gpc/h box (Quijote fiducial #0's phases, 2LPT state at a = 0.1: zoom_suite.py ZS_GIC=hi gadget_ic),
# one whole Perlmutter CPU node (2 x 64-core Milan), 128 MPI ranks -> the measured bar of code-comp/codes_Tk_rk_matched_times_combined
# (plot_codes_tk_rk.py reads gadget_hi_batch/time.log). 2026-11-24.
export PATH=/pscratch/sd/c/cjacobus/ext_codes/mpich/install/bin:$PATH
cd /pscratch/sd/c/cjacobus/hyppm_runs/zoom_suite/gadget_hi_batch
/usr/bin/time -v mpiexec -n 128 /pscratch/sd/c/cjacobus/ext_codes/gadget4/bin/Gadget4_PM512 param.txt > gadget4.log 2> time.log
echo "rc $?"; tail -25 time.log; grep 'Sync-Point' gadget4.log | tail -1
