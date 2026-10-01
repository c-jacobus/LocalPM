#!/bin/bash
# Detached watcher: wait for all 30 J5 realizations, then aggregate. Run under `setsid` so it
# survives session teardown -- the lesson from losing ~3 GPU-hours when `nohup`-only workers were
# killed with the parent session's process group.
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export PYTHONPATH=/global/u1/c/cjacobus/LocalPM/investigations
export LOGD=$SCRATCH/hyppm_runs/heft_p3_1_logs FLATDIR_OUT=$SCRATCH/hyppm_runs/heft_p3_1_logs
export JAX_PLATFORMS=cpu
cd /global/u1/c/cjacobus/LocalPM/investigations
while true; do
  n=$(ls $LOGD/joint_summary_t*_s*.json 2>/dev/null | grep -v t0_s0 | wc -l)
  live=$(ps -o pid= -u $USER 2>/dev/null | wc -l)
  running=$(pgrep -c -f "j5_worker" 2>/dev/null || echo 0)
  if [ "$n" -ge 30 ]; then echo "[finish] all 30 at $(date +%H:%M:%S)"; break; fi
  if [ "$running" -eq 0 ]; then echo "[finish] workers gone with only $n/30 at $(date +%H:%M:%S)"; break; fi
  sleep 60
done
echo "[finish] aggregating $(ls $LOGD/joint_summary_t*_s*.json | grep -v t0_s0 | wc -l) realizations"
python3 heft_p3_1_j5_coverage.py > $LOGD/j5_verdict.log 2>&1
echo "[finish] verdict written to j5_verdict.log"
tail -n 30 $LOGD/j5_verdict.log
