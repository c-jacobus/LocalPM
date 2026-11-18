#!/bin/bash
# SAMPLING_RESULTS 9.52: inference on the closure mocks, same frozen prior they were drawn from. Args: tag, steps, k_max, sims dir (sbc | sbc02). C3P_EMU in the environment picks the emulator.
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source abacus_heft_chain_env.sh; R=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior; F=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6; K=${3:-0.3}; SD=${4:-sbc}
export OM_FS=0 OM_TAG=c3p OM_SEED=0 C3P_OUT=$F C3P_FOG6=1 OM_C3P_N=28000 C3P_FREE=1 C3P_NS=${2:-16000} JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false C3P_SUFFIX=_$1 C3P_SBC_DIR=$SD OM_SBI_KCUT=$K
python3 cosmo_prior_sbc.py build > /dev/null
for b in $R/${SD}boxes/sb*.npz; do t=$(basename $b .npz); [ -f $F/chains_$1_${t}_free_k$K.npy ] && continue; C3P_PRIOR=${C3P_PRIOR_FILE:-$R/prior_sbc_frozen_k$K.json} C3P_BASEBOX=$b C3P_NEFF=${SBC_NEFF:-64} nohup python cosmo3_pk.py infer $t > ../results/cosmo-prior-sbc-$1-$SD-$t-k$K.out 2>&1 & done; wait; date
