#!/bin/bash
# SAMPLING_RESULTS 9.54: model-error forms on the real boxes, 9-parameter prior, k_max 0.3, emu_local2_d3, prior-drawn starts. Stack 60000 steps, single boxes 30000.
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; source abacus_heft_chain_env.sh; R=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior; F=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6; B=$R/boxes/AbacusSummit_base; M=../results/cosmo_prior_moderr
export OM_FS=0 OM_TAG=c3p OM_SEED=0 C3P_OUT=$F C3P_FOG6=1 OM_C3P_N=28000 C3P_FREE=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false C3P_EMU=$F/emu_local2_d3.npz C3P_K2=1 C3P_START_PRIOR=1 C3P_PRIOR=$R/prior2_frozen_k0.3.json OM_SBI_KCUT=0.3
run() { C3P_NS=$5 C3P_SUFFIX=_$1 C3P_MODERR=$2 C3P_BASEBOX=$4 C3P_NEFF=$6 nohup python cosmo3_pk.py infer $3 > ../results/cosmo-prior-$1-$3-k0.3.out 2>&1 & }
for v in "mN:" "mO:${M}_k0.3.json" "mL:${M}_lam_k0.3.json" "mS:${M}_sh_k0.3.json" "m4:${M}_x4_k0.3.json"; do t=${v%%:*}; f=${v#*:}
  run $t "$f" c000all ${B}_c000_ph000.npz,${B}_c000_ph001.npz,${B}_c000_ph002.npz,${B}_c000_ph003.npz 60000 256
  run $t "$f" hb1g $R/boxes/AbacusSummit_highbase_c000_ph100.npz 30000 8
  run $t "$f" c000p0 ${B}_c000_ph000.npz 30000 64; run $t "$f" c004 ${B}_c004_ph000.npz 30000 64; run $t "$f" c113 ${B}_c113_ph000.npz 30000 64; run $t "$f" c112 ${B}_c112_ph000.npz 30000 64
done; wait; date
