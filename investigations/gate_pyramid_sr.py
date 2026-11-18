"""Gate + timing of the pyramid short range (hyppm/gravity/split/pyramid_sr.py, 2026-11-04) on the 2x force mesh of a C = 256 + 24
chunk with 8-cell ghosts (Lm = 640, h0 = dx / 2, dx = 1000 / 1024): the force D_a (K_S rho) against the ALL-FINE fitted kernel
(short_range_gsum.force_open_potential, the reference the current multilevel was gated against at 1e-4) and the current multilevel
(make_open_multilevel, s_ratio_lo 2.5), for two sources:
  * noise: a lattice deposit with 2.5 Mpc/h random displacements (white at high k: the hardest case for the transfers);
  * lss:   a clustered Zel'dovich deposit (displacements of a P(k) ~ k^-2.5 field cut at 0.5 Mpc/h, a few Mpc/h rms).
Errors: rms of the force difference over the interior (24 fine cells in from each face) / rms force, and per k band (FFT of the
difference, diagnostic only). Times: compiled, best of 3, float32.
    python gate_pyramid_sr.py [s_r,...]   -> results/gate_pyramid_sr.json
"""
import json, sys, time
from pathlib import Path
import numpy as onp
import jax
import jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.gravity.split import short_range_gsum as sg, pyramid_sr as PY
from hyppm.paint_gather import scatter_multi_scan

SRS = [float(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1.0, 1.2, 1.5]
DX = 1000 / 1024
MF = 2
C, B, G = 256, 24, 8
Lp = C + 2 * B + 2 * G
Lm, h0 = Lp * MF, DX / MF
DT = jnp.float32
sd, _ = sg.fit_kernel_potential(1.8 * MF, h0)
spec, dtaps = sd
J = (len(dtaps) - 1) // 2


def dep(pos):
    return scatter_multi_scan(pos, jnp.ones((pos.shape[0], 1), DT), Lm, Lp * DX, 2 ** 21, 2)[0].reshape((Lm,) * 3) * float(MF ** 3) - 1.0


rng = onp.random.default_rng(0)
ax = (onp.arange(Lp) + 0.5) * DX
q = onp.stack(onp.meshgrid(ax, ax, ax, indexing="ij"), -1)
src = {}
src["noise"] = dep(jnp.asarray(onp.mod(q + rng.normal(0, 2.5, q.shape), Lp * DX).reshape(-1, 3), DT))
k1 = 2 * onp.pi * onp.fft.fftfreq(Lp, DX)
kx, ky, kz = onp.meshgrid(k1, k1, k1, indexing="ij")
k2 = kx ** 2 + ky ** 2 + kz ** 2
k2[0, 0, 0] = 1.0
amp = k2 ** (-2.5 / 4) * onp.exp(-k2 / (2 * 0.5 ** 2))
amp[0, 0, 0] = 0.0
ph = onp.fft.fftn(rng.normal(size=(Lp,) * 3))
psi = onp.stack([onp.real(onp.fft.ifftn(1j * kk / k2 * amp * ph)) for kk in (kx, ky, kz)], -1)
psi *= 4.0 / onp.sqrt((psi ** 2).sum(-1).mean())
src["lss"] = dep(jnp.asarray(onp.mod(q + psi, Lp * DX).reshape(-1, 3), DT))
del psi, ph, kx, ky, kz, k2, amp


def tm(f, *a):
    f = jax.jit(f)
    r = f(*a); jax.block_until_ready(r)
    b = 1e9
    for _ in range(3):
        t0 = time.time(); jax.block_until_ready(f(*a)); b = min(b, time.time() - t0)
    return b * 1e3, r


I = slice(24, -24)
kb = [0.0, 0.5, 1.0, 2.0, 3.0, onp.pi / h0 * 1.01]


def err(F, Fr):
    d = (F - Fr)[:, I, I, I]
    rel = float(jnp.sqrt(jnp.mean(d ** 2) / jnp.mean(Fr[:, I, I, I] ** 2)))
    n = d.shape[1]
    kk = 2 * onp.pi * onp.fft.fftfreq(n, h0)
    K = onp.sqrt(kk[:, None, None] ** 2 + kk[None, :, None] ** 2 + kk[None, None, :] ** 2)
    pd = sum(onp.abs(onp.fft.fftn(onp.asarray(d[a], onp.float64))) ** 2 for a in range(3))
    pr = sum(onp.abs(onp.fft.fftn(onp.asarray(Fr[a, I, I, I], onp.float64))) ** 2 for a in range(3))
    bands = {f"{lo:.1f}-{hi:.1f}": float(onp.sqrt(pd[(K >= lo) & (K < hi)].sum() / max(pr[(K >= lo) & (K < hi)].sum(), 1e-300)))
             for lo, hi in zip(kb[:-1], kb[1:])}
    return rel, bands


rec = dict(Lm=Lm, h0=h0, sigmas_h=[round(s / h0, 3) for s in spec.sigmas], results={})
ml_force, ml_info = sg.make_open_multilevel(sd, Lm)
for name, rho in src.items():
    r = rec["results"].setdefault(name, {})
    t, Fr = tm(lambda x: sg.force_open_potential(x, sd), rho)
    r["allfine"] = dict(ms=t)
    t, Fm = tm(ml_force, rho)
    e, eb = err(Fm, Fr)
    r["multilevel_2.5"] = dict(ms=t, rel_rms=e, bands=eb)
    print(f"[{name}] all-fine {r['allfine']['ms']:.0f} ms; multilevel (current) {t:.0f} ms, rel rms {e:.2e}, bands {eb}", flush=True)
    for s_r, cmp in [(v, c) for v in SRS for c in (True, False)]:
        if not cmp and s_r != SRS[0]:
            continue
        pot, info = PY.make(sd, Lm, s_r=s_r, comp=cmp)
        t, F = tm(lambda x: PY.force_from(pot(x), dtaps, info["out_halo"]), rho)
        tp, _ = tm(pot, rho)
        e, eb = err(F, Fr)
        r[f"pyramid_{s_r}{'' if cmp else '_nocomp'}"] = dict(ms=t, ms_potential=tp, rel_rms=e, bands=eb, info={k: info[k] for k in ("levels", "sizes", "per_level", "fine_taps")})
        print(f"[{name}] pyramid s_r {s_r} comp {cmp}: {t:.0f} ms (potential {tp:.0f}), rel rms {e:.2e}, bands {eb}; levels {info['per_level']}", flush=True)
(Path(__file__).resolve().parents[1] / "results" / "gate_pyramid_sr.json").write_text(json.dumps(rec, indent=1))
