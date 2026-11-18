"""Section timers for the lightcone mosaic model (LH_PROF=1; inert otherwise).

mark(name, *arrays) blocks on the arrays and charges the wall time since the previous mark to `name`,
so a sequence of marks partitions the elapsed time into named sections.
"""
from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import collections
import os
import time

ON = ENV.get("LH_PROF", "0") == "1"
MEM = ENV.get("LH_PROFMEM", "0") == "1"
acc = collections.defaultdict(float)
live = {}                       # section -> max over devices of bytes in use at its end (GiB)
peak = {}                       # section -> running max over devices of the allocator peak at its end (GiB)
cnt = collections.defaultdict(int)
_t = [time.time()]


def reset():
    _t[0] = time.time()


def mark(name, *xs):
    if not ON:
        return
    import jax
    for x in xs:
        jax.block_until_ready(x)
    t = time.time()
    if MEM:
        st = [d.memory_stats() or {} for d in jax.local_devices()]
        live[name] = max(live.get(name, 0.0), max(v.get("bytes_in_use", 0) for v in st) / 2 ** 30)
        peak[name] = max(peak.get(name, 0.0), max(v.get("peak_bytes_in_use", 0) for v in st) / 2 ** 30)
    acc[name] += t - _t[0]
    cnt[name] += 1
    _t[0] = t


def clear():
    acc.clear()
    cnt.clear()
    reset()


def report(log=lambda *a: print(*a, flush=True), title=""):
    if not ON:
        return
    tot = sum(acc.values())
    log(f"[prof] {title} total {tot:.1f}s")
    for k, v in sorted(acc.items(), key=lambda kv: -kv[1]):
        m = f"  live {live[k]:6.2f} GiB  peak {peak[k]:6.2f} GiB" if k in live else ""
        log(f"[prof]   {k:24s} {v:8.1f}s  {100 * v / max(tot, 1e-9):5.1f}%  (n={cnt[k]}){m}")
