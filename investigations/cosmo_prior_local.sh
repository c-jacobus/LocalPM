#!/bin/bash
# SAMPLING_RESULTS 9.52: after the closure sims, local sims on all GPUs until 04:50 PST
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; F=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6
until [ $(ls $F/sbc/mk*_w?.npz | wc -l) -ge 96 ] && [ $(ls $F/sbc02/mk*_w?.npz | wc -l) -ge 48 ]; do sleep 15; done; sleep 15
D=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat; source abacus_heft_chain_env.sh; export OM_FS=0 OM_ABA_AMP=1.0165 OM_TAG=c3p OM_SEED=0 C3P_OUT=$F C3P_CAMB=$D/camb_table.npz C3P_CAL=fog6 C3P_FOG6=1 OM_C3P_N=28000 C3P_LOCAL_END=$(date -d "2026-11-01 04:50:00 PST" +%s)
for G in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$G nohup python cosmo3_pk.py local $G 4 > ../results/cosmo-prior-local-w$G.out 2>&1 & done; wait; date
