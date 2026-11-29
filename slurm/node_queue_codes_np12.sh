#!/bin/bash
# 2026-11-18, one-GPU interactive node: (1) our upgraded forward (QH_PHYS=diffpm, 1x / 8) on the Quijote fiducial #0 512^3 box for the
# code-comparison figure (investigations/plot_codes_tk_rk.py); (2) DISCO-DJ 1x / 8 saving its field; (3) the 12-step runs at 1x / 2x for
# 256 / 512 per Gpc/h on the HR sim 0 (five z) and their production tile timings (plot_qhr_multiz_5panel.py PLOT_NP=12).
set -u
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
cd /global/u1/c/cjacobus/LocalPM/investigations
echo "=== $(date +%T) ours fid512 1x/8 diffpm"
QH_PHYS=diffpm QH_LPORD=2 QH_LRSRC=convf QH_NDEV=1 QH_RES=512 QH_MF=1 QH_NP=8 QH_C=256 QH_G=16 python quijote_hr_matched_forward.py run fid512 16 2>&1 | grep -E "evolved field|dynamics total|Error|Traceback|RESOURCE"
echo "=== $(date +%T) DISCO-DJ 1x/8"
DJ_SAVE_DELTA=1 python bench_discodj_matched.py 1 8 2>&1 | grep -E "djbench|Error|Traceback|RESOURCE"
for cfg in 512:1:12:256:16:16 256:1:12:128:8:8 256:2:12:128:8:8 512:2:12:256:16:16; do
  IFS=: read RES MF NP C B G <<< "$cfg"
  for z in 3.0 2.0 1.0 0.5 0; do
    if [ $z = 0 ]; then unset QH_ZEND; else export QH_ZEND=$z; fi
    echo "=== $(date +%T) RES $RES MF $MF NP $NP z $z"
    QH_PHYS=diffpm QH_LPORD=2 QH_LRSRC=convf QH_NDEV=1 QH_RES=$RES QH_MF=$MF QH_NP=$NP QH_C=$C QH_G=$G python quijote_hr_matched_forward.py run 0 $B 2>&1 | grep -E "evolved field|Error|Traceback|RESOURCE"
  done
done
unset QH_ZEND
for b in "512:512:1:16:8" "512:256:2:16:8" "256:512:1:8:4" "256:256:2:8:4"; do
  IFS=: read N C MF B G <<< "$b"
  echo "=== $(date +%T) bench n$N C$C mf$MF np12"
  CH_DX=$(python -c "print(1000/$N)") CH_GHOST=$G LH_LR=lptbc LH_DEVCACHE=full BENCH_C=$C BENCH_B=$B LH_NCH=1 LH_NDEV=1 LH_TRACER=none LH_MF=$MF LH_NP=12 \
    BENCH_TAG=_diffpm_n${N}_c${C}_mf${MF}_none_np12 python bench_lc_chunk512_full.py 2>&1 | grep -E "chunk force|OPEN tile|rep 2|IC absolute|Error|Traceback|RESOURCE" | cut -c1-200
done
echo "=== $(date +%T) QUEUE DONE"
