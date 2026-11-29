#!/bin/bash
#SBATCH -A cusp
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -t 00:40:00
#SBATCH --ntasks-per-node=128
#SBATCH -J ws-fastpm
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/weak-scaling-fastpm-%j.out
# FastPM / COLA weak scaling, 512^3 particles per CPU node (2026-11-26, code-comp/codes_scaling_volume): nc = 512 N^(1/3), box 1000 N^(1/3) Mpc/h,
# N nodes = SLURM_NNODES (1 | 8 | 64), 128 MPI ranks per node, FastPM's OWN Gaussian ICs + 2LPT from the CAMB table (no file read). MODE from
# --export: fastpm (16 steps, a 0.1 -> 1, force_mode fastpm, 1x mesh: the 1 Gpc^3 record "FastPM (16)") | cola (20 steps from z = 69, force_mode
# cola, 1x mesh: "COLA (20, BORG-like)"). IC generation excluded by difference: the same run with ONE step (2LPT + one KDK) is subtracted.
set -u
FP=/global/cfs/cdirs/nyx/cjacobus_bench_codes/fastpm
PK=/pscratch/sd/c/cjacobus/hyppm_runs/weak_scaling/pk_quijote_camb.txt
NN=$SLURM_NNODES
S=$(python3 -c "print(round($NN ** (1/3)))")
NC=$((512 * S)); BOX=$((1000 * S))
if [ "$MODE" = cola ]; then A0=$(python3 -c "print(1/70)"); NA=21; FM=cola; else A0=0.1; NA=17; FM=fastpm; fi
export OMP_NUM_THREADS=1
W=/pscratch/sd/c/cjacobus/hyppm_runs/weak_scaling/${MODE}_N$NN; mkdir -p $W; cd $W
for arm in full ic; do
  na=$NA; [ $arm = ic ] && na=2
  a1=1.0; [ $arm = ic ] && a1=$(python3 -c "print($A0 * 1.0001)")
  cat > run_$arm.lua <<LUA
nc = $NC
boxsize = $BOX
time_step = linspace($A0, $a1, $na)
output_redshifts = {}
Omega_m = 0.3175
h = 0.6711
read_powerspectrum = "$PK"
linear_density_redshift = 0
random_seed = 20261126
force_mode = "$FM"
pm_nc_factor = 1
np_alloc_factor = 2.0
LUA
  t0=$(date +%s.%N)
  srun -n $((128 * NN)) -c 2 --cpu-bind=cores $FP run_$arm.lua > fastpm_$arm.log 2>&1
  rc=$?
  t1=$(date +%s.%N)
  wall=$(echo "$t1 - $t0" | bc)
  echo "=== $MODE nodes $NN nc $NC box $BOX arm $arm: exit $rc wall $wall"
  tail -n 3 fastpm_$arm.log
  echo "{\"arm\": \"$arm\", \"wall\": $wall, \"exit\": $rc}" > timing_$arm.json
done
python3 - <<PY
import json
f, i = (json.load(open("$W/timing_%s.json" % a)) for a in ("full", "ic"))
out = dict(code="$MODE", nodes=$NN, nc=$NC, box=$BOX, wall_full=f["wall"], wall_ic_one_step=i["wall"], evolution_wall=f["wall"] - i["wall"],
           node_s=($NN) * (f["wall"] - i["wall"]), exit=[f["exit"], i["exit"]])
json.dump(out, open("/global/u1/c/cjacobus/LocalPM/results/weak_scaling_${MODE}_N$NN.json", "w"), indent=1)
print(out)
PY
