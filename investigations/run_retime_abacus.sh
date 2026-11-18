#!/bin/bash
# 2026-10-15: retime every code on this node with the new late-start configuration, on BOTH matched-IC sets
# (Quijote 1 Gpc/h z = 0; Abacus c000 2 Gpc/h z = 0.2), plus our gradients old vs new. Log: $SCRATCH/hyppm_runs/retime/run.log
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export BENCH_OUT=/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes
O=/pscratch/sd/c/cjacobus/hyppm_runs/retime; mkdir -p $O
J=/pscratch/sd/c/cjacobus/bench_codes/site2
go() { local tag=$1; shift; echo "=== $tag $(date +%T)"; "$@" > $O/$tag.log 2>&1; echo "    exit $?"
       grep -o '"tag": "[^"]*"\|"t_forward": [0-9.]*\|"t_grad": [0-9.a-z]*\|"dynamics_forward_s": [0-9.]*\|"reversible_adjoint_s": [0-9.]*\|"t_forward_warm": [0-9.]*\|"t_gradient_warm": [0-9.]*' $O/$tag.log | tr '\n' ' '; echo; }
for SET in quijote abacus; do
  export BENCH_SET=$SET
  go ${SET}_ours_old env CH_PM_ORDER=2 BENCH_AINI=0.0078125 BENCH_NP=16 BENCH_2LPT0=0 python bench_codes_matched_ic.py ours
  go ${SET}_ours_new6 env CH_PM_ORDER=2 BENCH_AINI=0.1 BENCH_NP=6 BENCH_2LPT0=1 python bench_codes_matched_ic.py ours
  go ${SET}_ours_new4 env CH_PM_ORDER=2 BENCH_AINI=0.1 BENCH_NP=4 BENCH_2LPT0=1 python bench_codes_matched_ic.py ours
  go ${SET}_pmwd16 env JAX_ENABLE_X64=1 python bench_codes_matched_ic.py pmwd 1 16 0
  go ${SET}_pmwd63 env JAX_ENABLE_X64=1 python bench_codes_matched_ic.py pmwd 1 63 1
  go ${SET}_jaxpm16 env PYTHONPATH=$J python bench_codes_matched_ic.py jaxpm 16
  go ${SET}_jaxpm64 env PYTHONPATH=$J python bench_codes_matched_ic.py jaxpm 64
done
unset BENCH_SET
# our gradients: the C = 512 (+32) lightcone chunk dynamics + reversible adjoint, and the full production chunk
go grad_chunk_old env LH_NP=16 BENCH_AINI=0.0078125 BENCH_NP=16 python quijote_cic_vs_tsc.py time 2
go grad_chunk_new6 env LH_NP=6 BENCH_AINI=0.1 BENCH_NP=6 python quijote_cic_vs_tsc.py time 2
export LH_NCH=1 LH_NZ=1 LH_NDEV=1 LH_DEVCACHE=lite LH_TRACER=heft LH_IC=fftfree
go full_chunk_old env LH_NP=16 python bench_lc_chunk512_full.py
go full_chunk_new6 env LH_NP=6 CH_A_INI=0.1 python bench_lc_chunk512_full.py
go full_chunk_new6_lptbc_b24 env LH_NP=6 CH_A_INI=0.1 LH_LR=lptbc python bench_lc_chunk512_full.py
for SET in quijote abacus; do echo "=== scoring $SET $(date +%T)"; BENCH_SET=$SET JAX_PLATFORMS=cpu python bench_codes_matched_ic.py compare 2>&1 | grep -v -i warn | cut -c1-240; done
echo "=== done $(date +%T)"
