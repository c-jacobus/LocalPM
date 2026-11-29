#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 05:00:00
#SBATCH -J ab2048sub
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/abacus-2048-sub-%j.out
# 2026-11-20 (P3M sec 13.9): the Abacus 2048^3 sub-volume chain (PW dumps from 1024^3, 4 sub-volume configurations, catalogues).
# Runs in LagrangianCA (the harness's legacy-physics path imports DISCO-DJ, not in hyperion).
set -u
L=/pscratch/sd/c/cjacobus/hyppm_runs/diffpm_ideas/logs
touch $L/KB_done
bash /pscratch/sd/c/cjacobus/hyppm_runs/diffpm_ideas/queue_AB.sh
cat $L/queue_AB.out
