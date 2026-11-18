#!/bin/bash
#SBATCH --job-name=bench-pmwd2x
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/bench-pmwd2x-%j.out
# 2026-11-04: pmwd on the 2x (1024^3) mesh, 512^3 particles, 1 Gpc/h, Quijote fid #0 -- forward AND gradient under the platform
# allocator (its gradient OOMs under the BFC pool: a 40.5 GiB allocation on top of a 36 GiB forward), peak from nvidia-smi
# sampled every 0.2 s on its GPU (memory.used, i.e. incl. the CUDA context ~0.5 GiB)
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export BENCH_OUT=/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes_2x
L=$BENCH_OUT/logs; mkdir -p $L
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 200 > $L/smi_pmwd.csv &
SMI=$!
CUDA_VISIBLE_DEVICES=0 python bench_codes_matched_ic.py pmwd 2 16 0 > $L/pmwd_m2_n16_plat.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python bench_codes_matched_ic.py pmwd 2 24 0 > $L/pmwd_m2_n24_plat.log 2>&1 &
wait %2 %3
kill $SMI
for f in pmwd_m2_n16_plat pmwd_m2_n24_plat; do echo "== $f"; grep -v -i warning $L/$f.log | grep '"tag"\|Error\|failed' | cut -c1-500 | tail -2; done
python - <<'PY'
import csv, collections
m = collections.defaultdict(int)
for row in csv.reader(open("/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes_2x/logs/smi_pmwd.csv")):
    if len(row) == 2:
        m[int(row[0])] = max(m[int(row[0])], int(row[1]))
print("nvidia-smi peak memory.used (MiB) per GPU:", dict(m))
PY
