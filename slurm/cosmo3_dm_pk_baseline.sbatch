#!/bin/bash
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 02:30:00
#SBATCH -J pkb-dm
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/pkb-dm-%j.out
# P(k)-only baseline on the DM-only self-mocks (SAMPLING_RESULTS 9.160). XENV = the chains' environment file; PKB_TAG names the output.
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
cd /global/u1/c/cjacobus/LocalPM/investigations
source cosmo3_jh128_env.sh >/dev/null 2>&1
source ${XENV:?XENV}
export SB_N=0 SB_RUN=gate_alpha XLA_PYTHON_CLIENT_PREALLOCATE=false PKB_TAG=${PKB_TAG:-mf2}
for w in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$w python cosmo3_dm_pk_baseline.py design $w 4 2>&1 | grep "pkb\|Error\|Traceback" & done; wait
for w in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$w python cosmo3_dm_pk_baseline.py cov $w 4 2>&1 | grep "pkb\|Error\|Traceback" & done; wait
CUDA_VISIBLE_DEVICES=0 python cosmo3_dm_pk_baseline.py data 2>&1 | grep "pkb\|Error\|Traceback"
python cosmo3_dm_pk_baseline.py fit 2>&1 | grep "pkb\|Error\|Traceback"
