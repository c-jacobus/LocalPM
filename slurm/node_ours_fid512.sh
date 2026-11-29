#!/bin/bash
# waits for node_queue_codes_np12.sh to finish its DISCO-DJ step, then runs our upgraded 1x / 8 forward on the fiducial box (QH_DIR fix)
L=/pscratch/sd/c/cjacobus/hyppm_runs/node_queue_codes_np12.log
until grep -q "RES 512 MF 1 NP 12 z 3.0" $L; do sleep 15; done
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
cd /global/u1/c/cjacobus/LocalPM/investigations
QH_DIR=/pscratch/sd/c/cjacobus/Quijote/fiducial_harness QH_PHYS=diffpm QH_LPORD=2 QH_LRSRC=convf QH_NDEV=1 QH_RES=512 QH_MF=1 QH_NP=8 QH_C=256 QH_G=16 \
  python quijote_hr_matched_forward.py run fid512 16 2>&1 | grep -E "evolved field|dynamics total|Error|Traceback|RESOURCE"
echo "=== $(date +%T) OURS FID512 DONE"
