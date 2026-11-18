#!/bin/bash
# SAMPLING_RESULTS 9.54 (user, 2026-11-01): free-phase field-level HMC on (omega_m, ln A_s, h), started at the true phases. Chains 0, 1 Abacus ph3001 sat (mixture 9.50: f_s 0.30, sigma 7); chains 2, 3 the self-mock (seed 5), the control whose forward is exact.
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source abacus_heft_chain_env.sh; R=/pscratch/sd/c/cjacobus/hyppm_runs; L=../results; END=$1
export OM_PARAM=partial OM_FISHER=$R/omega_fisher_per256_heft_abacus_g3.npy OM_NLEAP=10 OM_END_TIME=$END OM_EPS_MAX=0.1 C3_MASS_FLOOR=3 C3_START_TRUE=1 C3_MASS_AT=25,50,100,150
for C in 0 1; do CUDA_VISIBLE_DEVICES=$C OM_DATA_FILE=$R/abacus_heft_fixed_a1.0177/data_ph3001_sat.npz OM_FS=0.30 OM_SIG=7 OM_SEED=0 OM_TAG=true3001 OM_CHAIN=$C nohup python cosmo3.py run >> $L/cosmo3-true3001-chain$C.out 2>&1 & done
for C in 0 1; do CUDA_VISIBLE_DEVICES=$((C+2)) OM_SEED=5 OM_NOISE_SEED=12350 OM_TAG=truemock5 OM_CHAIN=$C nohup python cosmo3.py run >> $L/cosmo3-truemock5-chain$C.out 2>&1 & done
wait; date
