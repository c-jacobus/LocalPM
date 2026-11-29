"""Gate of the composed (on-demand) nested-tier noise (hyppm/ic/block_noise.py ComposedNoise; DIFFPM_DESIGN.md 21.1 step 1b).
  1. child = ComposedNoise(root BlockNoise, offset, n, detail BlockNoise): its whole box == onion_forward.synth_blocked(parent crop, details)
     (the host path the onion uses today) and == the periodic transform wavelet.synthesize, to float32 roundoff
  2. random windows (wrapping, straddling blocks, odd corners) == the same cells of the whole box, bit for bit
  3. a GRANDCHILD composed on the child == the host chain (synth of synth), and its analysis returns the child's crop + its details
  4. statistics of the child (unit white) and the speed of a production tile window (tier 1 / 2 sizes) vs synthesising + uploading
    python gate_composed_noise.py -> results/gate_composed_noise.json"""
import json, sys, time
from pathlib import Path
import numpy as onp
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "investigations"))
import jax, jax.numpy as jnp  # noqa: E402
from hyppm.ic.block_noise import BlockNoise, ComposedNoise  # noqa: E402
from hyppm.ic import wavelet as wv  # noqa: E402

def take3(a, r):
    ix = [onp.arange(lo, hi) % a.shape[-3 + k] for k, (lo, hi) in enumerate(r)]
    return a[..., ix[0][:, None, None], ix[1][None, :, None], ix[2][None, None, :]]

def synth_blocked(cpar, d, block=128):          # = onion_forward.synth_blocked (copied: importing the driver runs it)
    h = cpar.shape[0]; n = 2 * h
    (a0, b0), = [wv.window_boxes((0, 0, 0), (block,) * 3, 1)[0]]
    f = jax.jit(lambda cw, dw: wv.synthesize_window(cw, [dw], (0, 0, 0), (block,) * 3))
    out = onp.empty((n, n, n), onp.float32)
    for x in range(0, n, block):
        for y in range(0, n, block):
            for z in range(0, n, block):
                r = [(v // 2 + a0[k], v // 2 + b0[k]) for k, v in enumerate((x, y, z))]
                out[x:x + block, y:y + block, z:z + block] = onp.asarray(f(jnp.asarray(take3(cpar, r)), jnp.asarray(take3(d, r))))
    return out

rec = {}
N0, N1, N2 = 512, 256, 256                       # root, child (on 128 parent cells), grandchild (on 128 child cells)
root = BlockNoise((N0,) * 3, block=128, seed=11, stream=0)
o1, o2 = 200, 70                                 # child at parent cell 200 (crosses root blocks), grandchild at child cell 70
d1 = BlockNoise((N1 // 2,) * 3, block=64, seed=11, stream=1, lead=(7,))
d2 = BlockNoise((N2 // 2,) * 3, block=64, seed=11, stream=2, lead=(7,))
ch = ComposedNoise(root, (o1,) * 3, N1, d1, block=128)
gc = ComposedNoise(ch, (o2,) * 3, N2, d2, block=128)
R = root.full()
cpar = onp.ascontiguousarray(R[o1:o1 + N1 // 2, o1:o1 + N1 // 2, o1:o1 + N1 // 2])
D1 = d1.full()
ref1 = synth_blocked(cpar, D1)
per1 = onp.asarray(wv.synthesize(jnp.asarray(cpar), [jnp.asarray(D1)]))
t = time.time(); C1 = ch.full(); rec["t_child_full_s"] = time.time() - t
rec["child_vs_synth_blocked_maxabs"] = float(abs(C1 - ref1).max())
rec["child_vs_periodic_maxabs"] = float(abs(C1 - per1).max())
x = C1.astype(onp.float64); m, s = x.mean(), x.std()
rec["child_stats"] = dict(mean=float(m), std=float(s), exkurt=float((((x - m) / s) ** 4).mean() - 3))
rng = onp.random.default_rng(3); worst = 0.0
for _ in range(16):
    lo = rng.integers(-N1, 2 * N1, 3); size = rng.integers(1, N1, 3)
    w = onp.asarray(ch.window(lo, size))
    worst = max(worst, float(abs(w - take3(C1, [(lo[a], lo[a] + size[a]) for a in range(3)])).max()))
rec["child_window_vs_full_maxabs"] = worst
# grandchild: host chain
cpar2 = onp.ascontiguousarray(C1[o2:o2 + N2 // 2, o2:o2 + N2 // 2, o2:o2 + N2 // 2])
D2 = d2.full()
ref2 = synth_blocked(cpar2, D2)
G = gc.full()
rec["grandchild_vs_host_chain_maxabs"] = float(abs(G - ref2).max())
an = onp.asarray(wv.analyze(jnp.asarray(G), 1)[0]), onp.asarray(wv.analyze(jnp.asarray(G), 1)[1][0])
rec["grandchild_analysis_scaling_maxabs"] = float(abs(an[0] - cpar2).max())
rec["grandchild_analysis_detail_maxabs"] = float(abs(an[1] - D2).max())
devs = jax.devices()
if len(devs) > 1:
    ch_b = ComposedNoise(BlockNoise((N0,) * 3, block=128, seed=11, stream=0), (o1,) * 3, N1,
                         BlockNoise((N1 // 2,) * 3, block=64, seed=11, stream=1, lead=(7,)), block=128)
    with jax.default_device(devs[1]):
        w1 = onp.asarray(ch_b.window((250, 3, 100), (100, 200, 150)))
    rec["two_gpus_identical"] = bool((w1 == onp.asarray(ch.window((250, 3, 100), (100, 200, 150)))).all())
del R, C1, ref1, per1, G, ref2, x
# speed at production size: tier 1 of the graded layout (1280^3 child on a 2560^3 root), a tile window of 416^3 (C 320 + 2 x 16 + 2 x 32)
big = BlockNoise((2560,) * 3, block=256, seed=5, stream=0)
dbig = BlockNoise((640,) * 3, block=128, seed=5, stream=1, lead=(7,))
cb = ComposedNoise(big, (640,) * 3, 1280, dbig, block=128)
for lw in (416, 512):
    lo = (300, 301, 302)
    cb = ComposedNoise(big, (640,) * 3, 1280, dbig, block=128, cache_blocks=0)      # cold: every block synthesised
    jax.block_until_ready(cb.window((0, 0, 0), (lw,) * 3))                          # compile
    t = time.time(); w = cb.window(lo, (lw,) * 3); jax.block_until_ready(w); rec[f"t_window_{lw}_cold_s"] = time.time() - t
    h = onp.asarray(w)
    t = time.time(); u = jax.device_put(h); jax.block_until_ready(u); rec[f"t_window_{lw}_upload_pageable_s"] = time.time() - t
rec["whole_child_1280_gib"] = 1280 ** 3 * 4 / 2 ** 30
ok = (rec["child_vs_synth_blocked_maxabs"] == 0.0 and rec["child_vs_periodic_maxabs"] < 1e-5 and rec["child_window_vs_full_maxabs"] == 0.0
      and rec["grandchild_vs_host_chain_maxabs"] < 1e-5 and rec["grandchild_analysis_scaling_maxabs"] < 1e-5
      and rec["grandchild_analysis_detail_maxabs"] < 1e-5 and abs(rec["child_stats"]["std"] - 1) < 2e-3
      and abs(rec["child_stats"]["exkurt"]) < 1e-2 and rec.get("two_gpus_identical", True))
rec["verdict"] = "PASS" if ok else "FAIL"
print(json.dumps(rec, indent=1))
(REPO / "results" / "gate_composed_noise.json").write_text(json.dumps(rec, indent=1))
