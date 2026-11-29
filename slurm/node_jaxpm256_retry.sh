#!/bin/bash
# after node_codes_2x.sh: JaxPM 2x at 256^3 again, with the flat-list painting patch
until grep -q "CODES2X DONE" /pscratch/sd/c/cjacobus/hyppm_runs/node_codes_2x.log; do sleep 15; done
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
cd /global/u1/c/cjacobus/LocalPM/investigations
PYTHONPATH=/pscratch/sd/c/cjacobus/bench_codes/site2 BENCH_RES=256 python bench_codes_matched_ic.py jaxpm 64 2 2>&1 | grep -E "t_forward|gradient failed|Error|Traceback|RESOURCE" | cut -c1-400
echo "=== $(date +%T) JAXPM256 DONE"
