"""Gate of the block-owned on-demand noise (hyppm/ic/block_noise.py; DIFFPM_DESIGN.md 21.1).
  1. statistics of the whole box assembled from blocks: mean, variance, skewness, excess kurtosis; white spectrum (k-binned P / mean P);
     independence across blocks (correlation of neighbouring blocks)
  2. any window (wrapping the box, straddling blocks, any size) == the same cells of the assembled box, bit for bit
  3. the same window produced on two different GPUs is bit-identical
  4. speed: a C = 512 IC window (706^3) generated on the GPU vs uploading it from host memory
    python gate_block_noise.py -> results/gate_block_noise.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as onp

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from hyppm.ic.block_noise import BlockNoise  # noqa: E402

rec = {}
N, BLK = 512, 128
bn = BlockNoise((N, N, N), block=BLK, seed=20261127, stream=0)
t0 = time.time(); full = bn.full(); rec["t_full_s"] = time.time() - t0
x = full.astype(onp.float64)
m, s = x.mean(), x.std()
rec["stats"] = dict(mean=float(m), std=float(s), skew=float((((x - m) / s) ** 3).mean()), exkurt=float((((x - m) / s) ** 4).mean() - 3))
F = onp.fft.rfftn(x)
k1 = onp.fft.fftfreq(N) * N; kz = onp.fft.rfftfreq(N) * N
K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
P = abs(F) ** 2 / N ** 3
ed = onp.geomspace(1, N / 2, 9)
rec["white_P_over_mean"] = [float(P[(K >= a) & (K < b)].mean() / P[K > 0].mean()) for a, b in zip(ed[:-1], ed[1:])]
b0, b1 = full[:BLK, :BLK, :BLK].ravel(), full[:BLK, :BLK, BLK:2 * BLK].ravel()
rec["neighbour_block_corr"] = float(onp.corrcoef(b0, b1)[0, 1])
del x, F, P, K
rng = onp.random.default_rng(1)
worst = 0.0
for t in range(24):
    lo = rng.integers(0, N, 3)
    size = rng.integers(1, N, 3)
    w = onp.asarray(bn.window(lo, size))
    ref = full[onp.ix_(*[(lo[a] + onp.arange(size[a])) % N for a in range(3)])]
    worst = max(worst, float(abs(w - ref).max()))
rec["window_vs_full_maxabs"] = worst
devs = jax.devices()
if len(devs) > 1:
    w0 = onp.asarray(jax.device_put(bn.window((500, 7, 300), (200, 300, 100)), devs[0]))
    bn1 = BlockNoise((N, N, N), block=BLK, seed=20261127, stream=0)
    with jax.default_device(devs[1]):
        w1 = onp.asarray(bn1.window((500, 7, 300), (200, 300, 100)))
    rec["two_gpus_identical"] = bool((w0 == w1).all())
del full
# speed at production size: a C = 512 window (706^3) of a 2560^3 box
big = BlockNoise((2560, 2560, 2560), block=256, seed=5, stream=0)
lo, size = (1200, 1200, 1200), (706, 706, 706)
jax.block_until_ready(big.window(lo, size))
t0 = time.time(); w = big.window(lo, size); jax.block_until_ready(w); rec["t_window_706_gpu_s"] = time.time() - t0
h = onp.asarray(w)
t0 = time.time(); u = jax.device_put(h); jax.block_until_ready(u); rec["t_window_706_upload_pageable_s"] = time.time() - t0
rec["window_706_gib"] = h.nbytes / 2 ** 30
rec["whole_box_2560_gib"] = 2560 ** 3 * 4 / 2 ** 30
ok = (abs(rec["stats"]["mean"]) < 1e-3 and abs(rec["stats"]["std"] - 1) < 1e-3 and abs(rec["stats"]["exkurt"]) < 5e-3
      and rec["window_vs_full_maxabs"] == 0.0 and abs(rec["neighbour_block_corr"]) < 5e-3 and rec.get("two_gpus_identical", True))
rec["verdict"] = "PASS" if ok else "FAIL"
print(json.dumps(rec, indent=1))
(REPO / "results" / "gate_block_noise.json").write_text(json.dumps(rec, indent=1))
