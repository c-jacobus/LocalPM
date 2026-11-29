#!/bin/bash
# the bench_codes_2x.sbatch runs, sequentially on this node's one GPU (user: "run what you can here")
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
cd /global/u1/c/cjacobus/LocalPM/investigations
H="QH_DIR=/pscratch/sd/c/cjacobus/Quijote/fiducial_harness QH_PHYS=diffpm QH_LPORD=2 QH_LRSRC=convf QH_NDEV=1 QH_MF=2 QH_NP=16"
echo "=== $(date +%T) ours512"; env $H QH_RES=512 QH_C=256 QH_G=16 python quijote_hr_matched_forward.py run fid512 16 2>&1 | grep -E "evolved|dynamics total|Error|Traceback"
echo "=== $(date +%T) ours256"; env $H QH_RES=256 QH_C=128 QH_G=8 python quijote_hr_matched_forward.py run fid256 8 2>&1 | grep -E "evolved|dynamics total|Error|Traceback"
echo "=== $(date +%T) dj256"; BENCH_RES=256 python bench_discodj_matched.py 2 16 2>&1 | grep -E "djbench|Error|Traceback"
echo "=== $(date +%T) pmwd256"; BENCH_RES=256 python bench_codes_matched_ic.py pmwd 2 16 0 2>&1 | grep -E "t_forward|Error|Traceback|RESOURCE" | cut -c1-400
echo "=== $(date +%T) jaxpm256"; PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site2 BENCH_RES=256 python bench_codes_matched_ic.py jaxpm 64 2 2>&1 | grep -E "t_forward|Error|Traceback|RESOURCE" | cut -c1-400
echo "=== $(date +%T) dj512"; DJ_SAVE_DELTA=1 python bench_discodj_matched.py 2 16 2>&1 | grep -E "djbench|Error|Traceback"
echo "=== $(date +%T) jaxpm512"; PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site2 python bench_codes_matched_ic.py jaxpm 64 2 2>&1 | grep -E "t_forward|Error|Traceback|RESOURCE" | cut -c1-400
echo "=== $(date +%T) CODES2X DONE"
