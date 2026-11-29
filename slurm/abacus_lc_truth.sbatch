#!/bin/bash
#SBATCH -A cusp
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 04:00:00
#SBATCH -J abacus-lc-truth
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/abacus-lc-truth-%j.out
# AbacusSummit c000 ph000 LightCone0 HEALPix shells -> Nside 256 count maps (investigations/abacus_lc_truth.py). 2026-11-27.
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations
ALT_NPROC=24 python abacus_lc_truth.py
