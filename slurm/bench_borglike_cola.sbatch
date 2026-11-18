#!/bin/bash
#SBATCH --job-name=bench-borglike-cola
#SBATCH -A nyx
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:25:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/bench-borglike-cola-%j.out
# 2026-11-14 (user: "Run a more full comparison of BORG COLA vs ours, at matched resolution, scale, etc"): BORG itself could not be built
# here (aquila-borg 2.1.2 is source-only; building it needs approval), so FastPM's COLA (the same temporal COLA, Tassev+ 2013, as BORG's tCOLA)
# at BORG's PUBLISHED settings: COLA20 / COLA10 from z = 69 linear in a (Stopyra+ 2023, Manticore II), PM10 (Jasche & Lavaux 2019), 1x mesh,
# and COLA20 at 2x. Copied from the 2026-11-02 launcher below (same matched field, same analysis).
# 2026-11-02 (code audit): FastPM's COLA mode (force_mode = "$fmode": the 2LPT-comoving-frame integrator of Tassev+ 2013) on the SAME
# matched Quijote linear field as slurm/bench_fastpm.sbatch, one CPU node, 128 MPI ranks. Three configurations: the COLA paper's
# "ten easy steps" at the 2x mesh, 10 steps at the 1x mesh, and 1x / 16 steps (the row every GPU code in the table has).
# Snapshot to node-local /tmp, converted on the node; density + timing to BENCH_OUT (CFS, read by bench_codes_matched_ic.py compare).
# One job, the three configurations in sequence (an array of three 30-min tasks exceeded the user's CPU balance).
set -u
CFGS=("cola_b1_n20_z69 1 21 cola 0.0142857" "cola_b1_n10_z69 1 11 cola 0.0142857" "pm_b1_n10_z69 1 11 fastpm 0.0142857" "cola_b2_n20_z69 2 21 cola 0.0142857")
for CFG in "${CFGS[@]}"; do
BOXSZ=1000.0; OM=0.3175; HH=0.6711; ZOUT=0.0; SNAP=fpm_1.0000
LK=/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes/fastpm/lineark
set -- $CFG; tag=$1; fac=$2; na=$3; fmode=$4; a0=$5
FP=/global/cfs/cdirs/nyx/cjacobus_bench_codes/fastpm
W=/tmp/fastpm_$SLURM_JOB_ID/$tag; mkdir -p $W; cd $W
export OMP_NUM_THREADS=1
cat > run.lua <<LUA
nc = 512
boxsize = $BOXSZ
time_step = linspace($a0, 1.0, $na)
output_redshifts = {$ZOUT}
Omega_m = $OM
h = $HH
read_lineark = "$LK"
linear_density_redshift = 0
force_mode = "$fmode"
growth_mode = "LCDM"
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
printf '{"mesh": "%sx (%d^3)", "nstep": %d, "a_start": %s, "lpt": "2LPT", "integrator": "FastPM force_mode %s (growth_mode LCDM), linear in a", "hardware": "1 Perlmutter CPU node (2x64-core Milan), 128 MPI ranks", "t_forward": %s, "t_forward_note": "srun wall: IC read + 2LPT + evolution + snapshot write to node-local tmpfs", "exit": %d}\n' $fac $((512*fac)) $((na-1)) $a0 $fmode $wall $rc > timing.json
if [ $rc -ne 0 ]; then echo "FAILED $tag"; continue; fi
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
FASTPM_SNAP=$SNAP FASTPM_DIR=/tmp/fastpm_$SLURM_JOB_ID python bench_codes_matched_ic.py fastpm $tag 2>&1 | grep -v -i warn | tail -2
rm -rf /tmp/fastpm_$SLURM_JOB_ID/$tag
echo "=== done $tag $(date +%T)"
done
rm -rf /tmp/fastpm_$SLURM_JOB_ID
