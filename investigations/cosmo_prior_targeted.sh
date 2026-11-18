#!/bin/bash
# SAMPLING_RESULTS 9.56 (user, 2026-11-01): after the true-phase HMC stops: targeted sims, refit, stack reruns, closure in the box. Times set against the node's end.
cd /global/u1/c/cjacobus/LocalPM/investigations; export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH; L=../results; R=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo_prior; F=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat_fog6; D=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat; B0=$R/boxes/AbacusSummit_base; BOX=/global/u1/c/cjacobus/LocalPM/results/cosmo_prior_target_box.json; NODE_END=$1
until [ $(grep -l "stopping before" $L/cosmo3-true3001-chain?.out $L/cosmo3-truemock5-chain?.out 2>/dev/null | wc -l) -ge 4 ] ; do sleep 20; done; echo "HMC stopped $(date)"; sleep 20
N=$(ps -eo pid,cmd | grep "cosmo3.py run" | grep -v grep | wc -l); echo "HMC processes still alive: $N"; [ "$N" -gt 0 ] && { echo "NOT starting GPU sims with HMC alive"; exit 1; }
SIM_END=$(( $(date +%s) + 1080 )); source abacus_heft_chain_env.sh
( export OM_FS=0 OM_ABA_AMP=1.0165 OM_TAG=c3p OM_SEED=0 C3P_OUT=$F C3P_CAMB=$D/camb_table.npz C3P_CAL=fog6 C3P_FOG6=1 OM_C3P_N=28000 C3P_LOCAL_SET=local3 C3P_LOCAL_BOX=$BOX C3P_LOCAL_END=$SIM_END; for G in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$G nohup python cosmo3_pk.py local $G 4 > $L/cosmo-prior-local3-w$G.out 2>&1 & done; wait ); echo "sims done $(date): $(ls $F/local3 | wc -l) batches"
# the closure mocks in the box, on all GPUs, while the refit and the stack run on CPU
( export OM_FS=0 OM_ABA_AMP=1.0165 OM_TAG=c3p OM_SEED=0 C3P_OUT=$F C3P_CAMB=$D/camb_table.npz C3P_CAL=fog6 C3P_FOG6=1 OM_C3P_N=28000 C3P_PRIOR=$R/prior2_frozen_k0.3.json C3P_SBC_N=12 C3P_SBC_NSIM=256 C3P_SBC_DIR=sbc5 C3P_SBC_SEED=3000000 C3P_SBC_BOX=$BOX; for G in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$G nohup python cosmo3_pk.py sbc $G 4 > $L/cosmo-prior-sbc5-w$G.out 2>&1 & done; wait ) &
OMP_NUM_THREADS=1 python3 cosmo_prior_cv_modes.py 60 local3 2>&1 | cut -c1-200; OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 python3 cosmo_prior_emu_target.py 2>&1 | cut -c1-240 | tee $L/cosmo-prior-emu-target.out; date
( export OM_FS=0 OM_TAG=c3p OM_SEED=0 C3P_OUT=$F C3P_FOG6=1 OM_C3P_N=28000 C3P_FREE=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false C3P_K2=1 C3P_PRIOR=$R/prior2_frozen_k0.3.json OM_SBI_KCUT=0.3 C3P_NS=30000 C3P_NEFF=256 C3P_BASEBOX=${B0}_c000_ph000.npz,${B0}_c000_ph001.npz,${B0}_c000_ph002.npz,${B0}_c000_ph003.npz C3P_WARM_SHRINK=1.0
  for d in 1 2; do export C3P_EMU=$F/emu_target_d$d.npz
    C3P_SUFFIX=_t${d}N C3P_WARM=$F/chains_cN_c000all_free_k0.3.npy nohup python cosmo3_pk.py infer c000all > $L/cosmo-prior-t${d}N-c000all-k0.3.out 2>&1 &
    C3P_SUFFIX=_t${d}O C3P_MODERR=$L/cosmo_prior_moderr_k0.3.json C3P_WARM=$F/chains_cO_c000all_free_k0.3.npy nohup python cosmo3_pk.py infer c000all > $L/cosmo-prior-t${d}O-c000all-k0.3.out 2>&1 &
  done; wait ) &
# whatever closure mocks are complete 15 min before the node ends get closure chains
until [ $(ls $F/sbc5/mk*_w?.npz 2>/dev/null | wc -l) -ge 48 ] || [ $(date +%s) -ge $((NODE_END - 900)) ]; do sleep 15; done; sleep 5; echo "closure chains from $(date), $(ls $F/sbc5 | wc -l) mock files"; export C3P_SBC_NW=4 SBC_NEFF=256 C3P_START_PRIOR=1 C3P_K2=1 C3P_PRIOR_FILE=$R/prior2_frozen_k0.3.json
for d in 1 2; do C3P_EMU=$F/emu_target_d$d.npz ./cosmo_prior_sbc.sh cl5d$d 20000 0.3 sbc5 > $L/cosmo-prior-cl5d$d.out 2>&1 & done; C3P_EMU=$F/emu_cv_d3.npz ./cosmo_prior_sbc.sh cl5c 20000 0.3 sbc5 > $L/cosmo-prior-cl5c.out 2>&1 &
wait; echo "all done $(date)"
