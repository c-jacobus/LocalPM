#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -t 00:40:00
#SBATCH --gpus-per-node=4
#SBATCH -J ws-jaxpm
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/weak-scaling-jaxpm-%j.out
# JaxPM weak scaling on its own distributed mode, 512^3 particles per GPU (investigations/weak_scaling_jaxpm.py; 2026-11-26, code-comp/codes_scaling_volume).
# NGPU = 1 | 8 | 64 from --export (nodes = ceil(NGPU / 4)). BFC allocator (as every code comparison).
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site2
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date +%T) JaxPM weak scaling, $NGPU GPUs on $SLURM_NNODES nodes"
srun -n $NGPU --ntasks-per-node=$(( NGPU < 4 ? NGPU : 4 )) --gpus-per-task=1 python weak_scaling_jaxpm.py 2>&1 | grep -E "jaxpm-ws|Error|RESOURCE|Traceback" | head -40
echo "=== $(date +%T) exit"
python -c "import json,sys; d=json.load(open('/global/u1/c/cjacobus/LocalPM/results/weak_scaling_jaxpm_P$NGPU.json')); sys.exit(0 if len(d['passes'])>=2 else 1)"
