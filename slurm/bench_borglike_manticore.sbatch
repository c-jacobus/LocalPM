#!/bin/bash
#SBATCH --job-name=borglike-manticore
#SBATCH -A nyx
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:20:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/bench-borglike-manticore-%j.out
# 2026-11-14 (user: "Use fastPM stand-in, get mosaic timings and confirm that we can outperform them on the BORG/MANTICORE style analyses"):
# FastPM COLA (BORG's tCOLA stand-in, see slurm/bench_borglike_cola.sbatch) at the MANTICORE tile resolution, 256^3 at dx ~ 4 Mpc/h, on the
# matched Quijote field truncated to 256^3 (investigations/borglike_manticore.py ic); one Perlmutter CPU node, 128 ranks. Wall per run = one
# tile's forward at that resolution (a 1000 vs 1024 Mpc/h side changes nothing in the cost). Scored at the field's own 256^3 mesh vs Quijote.
set -u
CFGS=("m_cola_b1_n20_z69 1 21 cola 0.0142857" "m_cola_b2_n20_z69 2 21 cola 0.0142857" "m_cola_b1_n10_z69 1 11 cola 0.0142857" "m_pm_b1_n10_z69 1 11 fastpm 0.0142857" "m_cola_b1_n20_z69_r64 1 21 cola 0.0142857")
FP=/global/cfs/cdirs/nyx/cjacobus_bench_codes/fastpm
LK=/pscratch/sd/c/cjacobus/hyppm_runs/borglike_manticore/lineark256
for CFG in "${CFGS[@]}"; do
set -- $CFG; tag=$1; fac=$2; na=$3; fmode=$4; a0=$5
NR=128; [[ $tag == *_r64 ]] && NR=64
W=/tmp/fpm_$SLURM_JOB_ID/$tag; mkdir -p $W; cd $W
export OMP_NUM_THREADS=1
cat > run.lua <<LUA
nc = 256
boxsize = 1000.0
time_step = linspace($a0, 1.0, $na)
output_redshifts = {0.0}
Omega_m = 0.3175
h = 0.6711
read_lineark = "$LK"
linear_density_redshift = 0
force_mode = "$fmode"
growth_mode = "LCDM"
pm_nc_factor = $fac
np_alloc_factor = 2.0
write_snapshot = "fpm"
LUA
echo "=== $tag ranks $NR $(date +%T)"
t0=$(date +%s.%N)
srun -n $NR -c $((256/NR)) --cpu-bind=cores $FP run.lua > fastpm.log 2>&1
rc=$?
wall=$(echo "$(date +%s.%N) - $t0" | bc)
echo "exit $rc wall $wall"
mkdir -p /global/cfs/cdirs/nyx/cjacobus_bench_codes/fastpm_logs/$tag; cp fastpm.log run.lua /global/cfs/cdirs/nyx/cjacobus_bench_codes/fastpm_logs/$tag/
printf '{"tag": "%s", "ranks": %d, "mesh_factor": %d, "nstep": %d, "force_mode": "%s", "t_forward": %s, "exit": %d}\n' $tag $NR $fac $((na-1)) $fmode $wall $rc > /pscratch/sd/c/cjacobus/hyppm_runs/borglike_manticore/timing_$tag.json
if [ $rc -ne 0 ]; then tail -5 fastpm.log; continue; fi
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH JAX_PLATFORMS=cpu
python borglike_manticore.py score $tag $W/fpm_1.0000 2>&1 | grep -v -i warn | tail -3
rm -rf $W
done
rm -rf /tmp/fpm_$SLURM_JOB_ID
echo ALL DONE
