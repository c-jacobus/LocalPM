#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q debug -N 1 --gpus-per-node 4 -t 00:30:00 -J abacus-hr-prep
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/abacus-hr-prep-%j.out
# 2026-11-04: AbacusSummit c000_ph000 at dx 1.95 (1024^3 over 2 Gpc/h) for the matched-IC harness: the IC (CPU) and the z = 0.2 truth
# (GPU) in parallel on one node (investigations/abacus_hr_prep.py)
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
JAX_PLATFORMS=cpu python abacus_hr_prep.py ic > /pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/abacus2g/prep_ic_1024.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=0 python abacus_hr_prep.py truth > /pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/abacus2g/prep_truth_1024.log 2>&1
echo "truth exit $?"; wait $P1; echo "ic exit $?"
grep -v WARN /pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/abacus2g/prep_ic_1024.log | tail -3
grep -v WARN /pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/abacus2g/prep_truth_1024.log | tail -3
