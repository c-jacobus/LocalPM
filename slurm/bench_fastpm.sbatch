#!/bin/bash
#SBATCH --job-name=bench-fastpm
#SBATCH -A nyx
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH --array=0-2
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/bench-fastpm-%A_%a.out
# 2026-10-14: FastPM (C, 15b6c4f; linked with the CPU programming environment -- a binary linked on a GPU node carries
# libmpi_gtl_cuda and stalls silently at MPI init on a CPU node) on the matched Quijote linear field
# (bench_codes_matched_ic.py fastpm_ic), one full CPU node, 128 MPI ranks. /pscratch is over quota, so the snapshot goes
# to node-local /tmp and is converted on the node; the density field + timing go to BENCH_OUT (CFS).
set -u
CFGS=("b2_n10 2 11" "b1_n16 1 17" "b2_n40 2 41")
# BENCH_SET=abacus (2026-10-15): the AbacusSummit c000 matched-IC set -- 2 Gpc/h, 512^3, z = 0.2, its cosmology
BSET=${BENCH_SET:-quijote}
if [ "$BSET" = abacus ]; then BOXSZ=2000.0; OM=0.31519186799329727; HH=0.6736; ZOUT=0.2; SNAP=fpm_0.8333
  LK=/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes_abacus/fastpm/lineark; RESDIR=/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes_abacus/fastpm
else BOXSZ=1000.0; OM=0.3175; HH=0.6711; ZOUT=0.0; SNAP=fpm_1.0000
  LK=/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes/fastpm/lineark; RESDIR=/global/cfs/cdirs/nyx/cjacobus_bench_codes/fastpm; fi
set -- ${CFGS[$SLURM_ARRAY_TASK_ID]}; tag=$1; fac=$2; na=$3
FP=/global/cfs/cdirs/nyx/cjacobus_bench_codes/fastpm
W=/tmp/fastpm_$SLURM_JOB_ID/$tag; mkdir -p $W; cd $W
export OMP_NUM_THREADS=1
cat > run.lua <<LUA
nc = 512
boxsize = $BOXSZ
time_step = linspace(0.1, $(python3 -c "print(1/(1+$ZOUT))"), $na)
output_redshifts = {$ZOUT}
Omega_m = $OM
h = $HH
read_lineark = "$LK"
linear_density_redshift = 0
force_mode = "fastpm"
pm_nc_factor = $fac
np_alloc_factor = 2.0
write_snapshot = "fpm"
LUA
echo "=== $tag $(date +%T) on $(hostname)"
t0=$(date +%s.%N)
srun -n 128 -c 2 --cpu-bind=cores $FP run.lua > fastpm.log 2>&1
rc=$?
t1=$(date +%s.%N)
wall=$(echo "$t1 - $t0" | bc)
echo "exit $rc wall $wall"
grep -v "^\s*$" fastpm.log | tail -4
mkdir -p /global/cfs/cdirs/nyx/cjacobus_bench_codes/fastpm_logs/$tag; cp fastpm.log run.lua /global/cfs/cdirs/nyx/cjacobus_bench_codes/fastpm_logs/$tag/
printf '{"mesh": "%sx (%d^3)", "nstep": %d, "a_start": 0.1, "lpt": "2LPT", "integrator": "FastPM KDK (force_mode fastpm)", "hardware": "1 Perlmutter CPU node (2x64-core Milan), 128 MPI ranks", "t_forward": %s, "t_forward_note": "srun wall: IC read + 2LPT + evolution + snapshot write to node-local tmpfs", "exit": %d}\n' $fac $((512*fac)) $((na-1)) $wall $rc > timing.json
[ $rc -eq 0 ] || exit $rc
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
BENCH_SET=$BSET FASTPM_SNAP=$SNAP FASTPM_DIR=/tmp/fastpm_$SLURM_JOB_ID python bench_codes_matched_ic.py fastpm $tag 2>&1 | grep -v -i warn | tail -2
rm -rf /tmp/fastpm_$SLURM_JOB_ID
echo "=== done $(date +%T)"
