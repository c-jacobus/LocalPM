#!/bin/bash
# SAMPLING_RESULTS 9.62: free-phase HMC on (omega_m, ln A_s, h, ln alpha) with PGD + virial width, started at the true phases: GPUs 0, 1 Abacus ph3001; GPUs 2, 3 the self-mock (PGD at alpha 0.1, its own frozen draws). Arg: END.
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source cosmo3_pgd_env.sh; L=../results
export OM_NLEAP=10 OM_END_TIME=$1 OM_EPS_MAX=0.1 OM_EPS0=0.03 C3_MASS_FLOOR=3 C3_START_TRUE=1 C3_MASS_AT=25,50,100,150 OM_SEED=0
for C in 0 1; do CUDA_VISIBLE_DEVICES=$C OM_DATA_FILE=$R/abacus_heft_fixed_a1.0177/data_ph3001_sat_campart.npz OM_TAG=pgd3001 OM_CHAIN=$C nohup python cosmo3.py run >> $L/cosmo3-pgd3001-chain$C.out 2>&1 & done
for C in 0 1; do CUDA_VISIBLE_DEVICES=$((C+2)) OM_DATA_FILE=$R/abacus_heft_fixed_a1.0177/data_mockpgd_s5_camb.npz OM_TAG=pgdmock5 OM_CHAIN=$C nohup python cosmo3.py run >> $L/cosmo3-pgdmock5-chain$C.out 2>&1 & done
wait; date
