#!/bin/bash
# SAMPLING_RESULTS.md 9.13: aperiodic confirmation at a larger observed volume -- the 7.27 open geometry (256^3 / 500 Mpc/h
# super-box, 128^3 footprint), CIC vs TSC at the p256L30iw chain-0 state. Args: GPU NB PAINT
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results
cd /global/u1/c/cjacobus/LocalPM/investigations
GPU=$1; NB=$2; PA=$3; LAB="_nb${NB}p${PA}"
C="OM_RES=256 OM_BOX=500 OM_NC=128 OM_BUF=16 OM_PARAM=whitened OM_TRACER=heft OM_LIK_GPYR=2 OM_SHEAR_PRIOR=none OM_LO=0.1 OM_HI=0.7 \
OM_WORDER_NB=$NB OM_WORDER_PAINT=$PA OM_STIFF_LABEL=$LAB OM_PAINT_CHUNK=25600 OM_GHOST_CHUNK=65536"
export CUDA_VISIBLE_DEVICES=$GPU
env $C OM_TAG=tscopen256$LAB OM_FISHER=$R/omega_fisher_256.npy OM_FISHER_OUT=$R/omega_fisher_open256${LAB}_g2.npy \
    python omega_hmc_open.py validate > $L/omega-tsc-open256$LAB-validate.out 2>&1
env $C OM_TAG=p256L30iw OM_FISHER=$R/omega_fisher_open256${LAB}_g2.npy python omega_stiff_direction.py p256L30iw 0 gn 25 > $L/omega-tsc-open256$LAB-gn.out 2>&1
env $C OM_TAG=p256L30iw OM_FISHER=$R/omega_fisher_open256${LAB}_g2.npy python omega_stiff_direction.py p256L30iw 0 fd 25 > $L/omega-tsc-open256$LAB-fd.out 2>&1
