#!/bin/bash
# SAMPLING_RESULTS.md 9.13: CIC vs TSC, one arm per GPU. ARM = "NB PAINT" mass-assignment orders. Per arm: validate (absolute
# checks, adjoint-vs-FD gradient at h 1e-4 / 1e-5, the level-2 Fisher of THIS model), the top eigenvalue of the
# preconditioned Hessian (gn and fd), and a dH-vs-step scan, all at the same saved state. Args: GEOM (per128 | open128 | per192) GPU NB PAINT
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results
cd /global/u1/c/cjacobus/LocalPM/investigations
GEOM=$1; GPU=$2; NB=$3; PA=$4; LAB="_nb${NB}p${PA}"
COM="OM_PARAM=whitened OM_TRACER=heft OM_LIK_GPYR=2 OM_SHEAR_PRIOR=none OM_LO=0.1 OM_HI=0.7 OM_WORDER_NB=$NB OM_WORDER_PAINT=$PA OM_STIFF_LABEL=$LAB"
case $GEOM in
  per128) G="OM_RES=128 OM_BOX=250.0 OM_NC=128 OM_BUF=16 OM_FISHER=$R/omega_fisher_per128_g2.npy"; ST=psmk128; EPS=0.002,0.005,0.01,0.02,0.05,0.08;;
  open128) G="OM_FISHER=$R/omega_fisher_128_pool2.npy"; ST=wh_w; EPS=0.005,0.01,0.02,0.05,0.1,0.2;;
  per192) G="OM_RES=192 OM_BOX=375.0 OM_NC=192 OM_BUF=16 OM_FISHER=$R/omega_fisher_per192_g2.npy"; ST=per192; EPS=0.002,0.004,0.008,0.016,0.032,0.064;;
esac
O=$L/omega-tsc-$GEOM$LAB
export CUDA_VISIBLE_DEVICES=$GPU
env $COM $G OM_TAG=tsc$GEOM$LAB OM_FISHER_OUT=$R/omega_fisher_${GEOM}${LAB}_g2.npy python omega_hmc_open.py validate > $O-validate.out 2>&1
env $COM $G OM_TAG=$ST python omega_stiff_direction.py $ST 0 gn 25 > $O-gn.out 2>&1
env $COM $G OM_TAG=$ST python omega_stiff_direction.py $ST 0 fd 25 > $O-fd.out 2>&1
env $COM $G OM_TAG=$ST python omega_dh_scan.py $ST 0 20 $EPS > $O-dh.out 2>&1
