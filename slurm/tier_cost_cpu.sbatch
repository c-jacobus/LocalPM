#!/bin/bash
#SBATCH -A cusp
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=128
#SBATCH -J tiercost
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/tiercost-%x-%j.out
# Per-tier cost of a zoom-capable N-body code for the 10 Gpc/h light-cone panel (investigations/tier_cost_ics.py): CODE = gadget4 | ramses,
# RES = 256 / 512 / 1024 / 2048 per Gpc/h (256^3 particles in 1000 / 500 / 250 / 125 Mpc/h), one whole CPU node, 128 MPI ranks, to a = 1.
# Wall time in .../tiercost/<code>_res<RES>/time.log (node-seconds = wall). 2026-11-25.
EXT=/pscratch/sd/c/cjacobus/ext_codes
export PATH=$EXT/mpich/install/bin:$PATH
D=/pscratch/sd/c/cjacobus/hyppm_runs/zoom_suite/tiercost
if [ "$CODE" = gadget4 ]; then
  cd $D/gadget_res$RES && sed -i 's/^MaxMemSize .*/MaxMemSize                1800/' param.txt
  /usr/bin/time -v mpiexec -n 128 $EXT/gadget4/bin/Gadget4_PM256 param.txt > gadget4.log 2> time.log
  echo "rc $?"; grep 'Sync-Point' gadget4.log | tail -1
else
  cd $D/ramses_res$RES
  /usr/bin/time -v mpiexec -n 128 $EXT/ramses/bin/ramses_unigrid3d run.nml > ramses.log 2> time.log
  echo "rc $?"; grep 'Fine step' ramses.log | tail -1
fi
grep -E 'Elapsed|Exit status|Maximum resident' time.log
