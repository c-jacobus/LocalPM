#!/bin/bash
#SBATCH -A cusp
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=128
#SBATCH -t 24:00:00
#SBATCH -J vis-galzoom
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/vis-galaxy-zoom-%j.out
# 2026-11-21: RAMSES galaxy-formation zoom of the cube figure's zoom-3 group (visualizations/make_ic_galaxy_zoom.py ICs).
# RUN = run directory holding zoom.nml; restarts from its newest output automatically (resubmit to continue).
set -u
RUN=${RUN:-/pscratch/sd/c/cjacobus/hyppm_runs/galaxy_zoom/run_L10}
cd $RUN
# restart from the newest complete output (a dump has its info file), unless NRESTART is given
last=$(ls -d output_[0-9][0-9][0-9][0-9][0-9] 2>/dev/null | while read d; do [ -f $d/info_${d#output_}.txt ] && echo ${d#output_}; done | tail -1)
NR=${NRESTART:-$((10#${last:-0}))}
echo "restart from output $NR"
sed -i "s/^nrestart=.*/nrestart=$NR/; s/^walltime_hrs=.*/walltime_hrs=23.7/" zoom.nml
export OMP_NUM_THREADS=1
srun -n $SLURM_NTASKS --cpu-bind=cores /pscratch/sd/c/cjacobus/ext_codes/ramses/src/bin_zoom/ramses_zoom3d zoom.nml > run_$SLURM_JOB_ID.log 2>&1
