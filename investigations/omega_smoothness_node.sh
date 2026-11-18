#!/bin/bash
# SAMPLING_RESULTS.md 9.14: smoothness + equilibrium leapfrog tests, CIC vs TSC, periodic 128^3 and 192^3, one per GPU.
set -uo pipefail
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
R=/pscratch/sd/c/cjacobus/hyppm_runs; L=/global/u1/c/cjacobus/LocalPM/results
cd /global/u1/c/cjacobus/LocalPM/investigations
COM="OM_PARAM=whitened OM_TRACER=heft OM_LIK_GPYR=2 OM_SHEAR_PRIOR=none OM_LO=0.1 OM_HI=0.7"
P128="OM_RES=128 OM_BOX=250.0 OM_NC=128 OM_BUF=16"
P192="OM_RES=192 OM_BOX=375.0 OM_NC=192 OM_BUF=16 OM_PAINT_CHUNK=50176 OM_GHOST_CHUNK=36864"
env CUDA_VISIBLE_DEVICES=0 $COM $P128 OM_TAG=smo128c OM_FISHER=$R/omega_fisher_per128_g2.npy \
    python omega_smoothness_test.py per128_cic 4 8 0.3 0.005,0.01,0.02,0.04,0.08 > $L/omega-smooth-per128_cic.out 2>&1 &
env CUDA_VISIBLE_DEVICES=1 $COM $P128 OM_TAG=smo128t OM_WORDER_NB=3 OM_WORDER_PAINT=3 OM_FISHER=$R/omega_fisher_per128_nb3p3_g2.npy \
    python omega_smoothness_test.py per128_tsc 4 8 0.3 0.005,0.01,0.02,0.04,0.08 > $L/omega-smooth-per128_tsc.out 2>&1 &
env CUDA_VISIBLE_DEVICES=2 $COM $P192 OM_TAG=smo192c OM_FISHER=$R/omega_fisher_per192_g2.npy \
    python omega_smoothness_test.py per192_cic 4 4 0.3 0.0075,0.015,0.03,0.06 > $L/omega-smooth-per192_cic.out 2>&1 &
env CUDA_VISIBLE_DEVICES=3 $COM $P192 OM_TAG=smo192t OM_WORDER_NB=3 OM_WORDER_PAINT=3 OM_FISHER=$R/omega_fisher_per192_nb3p3_g2.npy \
    python omega_smoothness_test.py per192_tsc 4 4 0.3 0.0075,0.015,0.03,0.06 > $L/omega-smooth-per192_tsc.out 2>&1 &
wait
