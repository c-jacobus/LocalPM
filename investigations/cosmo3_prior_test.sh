#!/bin/bash
# SAMPLING_RESULTS 9.61: the prior-only test, 128^3 (no theta-phase coupling without a likelihood), both bound sets, sharing one GPU
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source abacus_heft_chain_env.sh; R=/pscratch/sd/c/cjacobus/hyppm_runs; L=../results
export OM_RES=128 OM_BOX=250.0 OM_NC=128 OM_PARAM=partial OM_FISHER=$R/omega_fisher_per128_nb3p3_g2.npy OM_NLEAP=50 OM_END_TIME=$1 OM_EPS_MAX=0.1 OM_EPS0=0.03 C3_MASS_FLOOR=3 OM_PRIOR_ONLY=1 C3_UNIT_K=1 C3_ADAPT=100 C3_START_TRUE=1 C3_MASS_AT=25,50 C3_SAVE_EVERY=200 C3_SNAP_EVERY=100000000 OM_SEED=5 OM_NOISE_SEED=12350 OM_LIK_GPYR=2 CUDA_VISIBLE_DEVICES=3
OM_TAG=pt_eh OM_CHAIN=0 nohup python cosmo3.py run > $L/cosmo3-pt_eh.out 2>&1 &
C3_CAMB=$R/cosmo3_pk_sat/camb_table.npz OM_TAG=pt_camb OM_CHAIN=0 nohup python cosmo3.py run > $L/cosmo3-pt_camb.out 2>&1 &
wait; date
