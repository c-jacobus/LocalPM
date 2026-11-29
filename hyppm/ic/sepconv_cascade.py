"""The fine IC synthesis (sepconv.synthesize_fine) restructured for ~2x fewer convolution passes (2026-11-15, OPT-IN draft:
IC_CASCADE=1 in fftfree_ic_chunked.fine_linear). Same fitted operator (ic_fits.pkl) to <= 4e-5 pointwise in its 3-D symbol over the
whole fitted band |k_i| <= 0.65 k_Nyq (psi; delta 5e-7): investigations/gate_ic_cascade.py.

Two identities of the SAMPLED kernels (sigma >= 1.2 h: gauss_fit's plain sampled Gaussians / derivative-of-Gaussians, truncated at
5 sigma), each holding to ~1e-5 wherever the kernel is not already ~1e-6 of its peak:

  1. cascade:   G[s] = G[inc] G[p],  s^2 = p^2 + inc^2          (inc >= 1.2 h: a wide Gaussian from a narrower one already computed)
  2. factored derivative:   D[s] (x) G[s] (x) G[s] = (D[s0] (x) G[s0] (x) G[s0]) G3[tau],  tau^2 = s^2 - s0^2
     so   Psi_i = sum_m c_m D_i G G [s_m] eps = (D_i G G)[s0]  Phi,   Phi = sum_m c_m G3[tau_m] eps
     -- the 8 passes per wide kernel become 3 (a scalar), plus ONE 8-pass derivative stage at the narrow s0 for all of them.

Kernels below 1.2 h (band-optimised stencils) and those too close to s0 keep the original passes. Tap-passes of the production fits:
main operator 2298 -> 1189, the psi_2 operator 1424 -> 664.

HALO. A cascade's stages each truncate at 5 sigma, so its total support exceeds the original kernel's (67 vs 29 cells for the widest).
The window still carries only `halo` cells: every register lives on core + (at most) `halo`, and a pass that needs rows beyond what
its input has reads ZEROS there. For an output in the core the dropped terms are tails of the composite kernel beyond ~`halo` cells
(<= ~1e-6 of the field; the original operator drops the same tail by its own truncation). Consequence: re-chunking / re-slabbing
reproduces the field to ~1e-6 instead of to summation order.

One op list runs forward and, reversed, as the explicit transpose (conv^T = zero-pad 2J + reversed taps, crop^T = zero-pad,
zero-pad^T = crop) -- no autodiff, no residuals, as fftfree_ic_chunked.fine_linear's hand-written rule.
"""
from __future__ import annotations

import numpy as onp
import jax.numpy as jnp

from . import sepconv as sc

TRUNC = 5.0          # default truncation (taps = 2 ceil(TRUNC sigma / h) + 1); build() infers the spec's own
S_MIN = 1.19         # in h: kernels at / above this are plain sampled Gaussians
INC_MIN = 1.2        # smallest incremental sigma (h) a cascade stage may have


def _g(sig_h, J=None, trunc=None):
    J = int(onp.ceil((TRUNC if trunc is None else trunc) * sig_h)) if J is None else int(J)
    j = onp.arange(-J, J + 1)
    g = onp.exp(-0.5 * (j / sig_h) ** 2)
    return tuple((g / g.sum()).tolist())


def _d(sig_h, h, trunc=None):
    g = onp.asarray(_g(sig_h, trunc=trunc))
    J = (len(g) - 1) // 2
    x = onp.arange(-J, J + 1) * h
    return tuple((-x * g / onp.sum(x * x * g)).tolist())


def _chain(taus, trunc, budget=None):
    """per target tau (ascending, in h): (parent index or -1 = the input, incremental sigma, J of the incremental kernel, total reach).
    The narrowest admissible increment; with a `budget` (EXACT mode: cells of halo the chain may use) only chains whose total reach
    fits, and a kernel that cannot fit even alone is cut at the budget (a sampled Gaussian truncated a little inside trunc sigma)."""
    out = []
    for i, t in enumerate(taus):
        J = int(onp.ceil(trunc * t))
        best = (-1, t, J if budget is None else min(J, budget), J if budget is None else min(J, budget))
        for j in range(i):
            inc = float(onp.sqrt(max(t * t - taus[j] ** 2, 0.0)))
            Ji = int(onp.ceil(trunc * inc))
            reach = out[j][3] + Ji
            if inc >= INC_MIN and Ji < best[2] and (budget is None or reach <= budget):
                best = (j, inc, Ji, reach)
        out.append(best)
    return out


def build(spec: sc.FineSpec, halo: int, fields=("delta", "psi"), exact=True):
    """-> program dict(ops, outs, halo): ops over registers; 'eps' is the input (halo on every axis), outputs have halo 0.
    exact=True (the default mode, IC_CASCADE=1): every chain's total reach fits the window halo, so every pass is a VALID convolution
    of data the window holds -- chunked == periodic to summation order, as the original operator (gate G7). exact=False
    (IC_CASCADE=zf): unconstrained chains, rows beyond the halo read zeros (~1e-6; fewer passes)."""
    h = spec.h
    sig = [s / h for s in spec.sigmas]
    # the spec's own truncation, and which kernels ARE plain sampled Gaussians at it (the identities hold for those only)
    cand_t = [((len(g) - 1) // 2) / s for s, g in zip(sig, spec.g_taps) if s >= S_MIN]
    trunc = min(cand_t) if cand_t else TRUNC
    def plain(m):
        g = spec.g_taps[m]
        if sig[m] < S_MIN or len(g) != 2 * int(onp.ceil(trunc * sig[m])) + 1:
            return False
        ok = onp.max(onp.abs(onp.asarray(g) - onp.asarray(_g(sig[m], trunc=trunc)))) < 1e-12
        d = spec.d_taps[m]
        return bool(ok and (not d or onp.max(onp.abs(onp.asarray(d) - onp.asarray(_d(sig[m], h, trunc=trunc)))) < 1e-9 * onp.max(onp.abs(d))))
    isplain = [plain(m) for m in range(len(sig))]
    ops, need = [], {}
    cnt = [0]

    def reg(pfx):
        cnt[0] += 1
        return f"{pfx}{cnt[0]}"

    def conv(dst, src, taps, axis, hout):
        ops.append(("conv", dst, src, tuple(taps), axis, tuple(hout)))

    def acc(dst, src, c):
        ops.append(("acc", dst, src, float(c)))

    def g3(src, taps, hout):
        """3-D Gaussian of src onto halo hout (same on every axis): passes along 2, 1, 0."""
        a, b, c = reg("t"), reg("t"), reg("t")
        J = (len(taps) - 1) // 2
        hin = min(halo, hout + J)                       # what the earlier passes keep on the not-yet-convolved axes
        conv(a, src, taps, 2, (hin, hin, hout))
        conv(b, a, taps, 1, (hin, hout, hout))
        conv(c, b, taps, 0, (hout, hout, hout))
        return c

    def psi_stage(src, g, d, c, hin_src):
        """the original 8 passes from src: Psi_x = D_x G_y G_z, Psi_y = G_x D_y G_z, Psi_z = G_x G_y D_z, each times c into the outputs."""
        J = (len(g) - 1) // 2
        A, B, C, Dz, E = reg("t"), reg("t"), reg("t"), reg("t"), reg("t")
        px, py, pz = reg("t"), reg("t"), reg("t")
        conv(A, src, g, 2, (J, J, 0)); conv(B, A, g, 1, (J, 0, 0)); conv(px, B, d, 0, (0, 0, 0)); acc("psi0", px, c)
        conv(C, A, d, 1, (J, 0, 0)); conv(py, C, g, 0, (0, 0, 0)); acc("psi1", py, c)
        conv(Dz, src, d, 2, (J, J, 0)); conv(E, Dz, g, 1, (J, 0, 0)); conv(pz, E, g, 0, (0, 0, 0)); acc("psi2", pz, c)

    def cascade(members, s0, sink, hsink):
        """sink += sum_m c_m G3[tau_m] eps over members [(sigma_h, c)], tau^2 = sigma^2 - s0^2 (tau = 0: eps itself)."""
        mem = sorted(members)
        taus = [float(onp.sqrt(max(s * s - s0 * s0, 0.0))) for s, _ in mem]
        pos = [i for i, t in enumerate(taus) if t > 1e-9]
        ch = _chain([taus[i] for i in pos], trunc, (halo - hsink) if exact else None)
        # halo each chain field must keep: the sink's, or what its children's passes read (capped at the window's)
        hk = [hsink] * len(pos)
        for k in range(len(pos) - 1, -1, -1):
            p, inc, Ji, _ = ch[k]
            if p >= 0:
                hk[p] = min(halo, max(hk[p], hk[k] + Ji))
        regs = []
        for k, i in enumerate(pos):
            p, inc, Ji, _ = ch[k]
            regs.append(g3("eps" if p < 0 else regs[p], _g(inc, J=Ji), hk[k]))
            acc(sink, regs[k], mem[i][1])
        for i, t in enumerate(taus):
            if t <= 1e-9:
                acc(sink, "eps", mem[i][1])

    want_d, want_p = "delta" in fields, "psi" in fields
    if want_d:
        wide = [(s, cd) for m, (s, cd) in enumerate(zip(sig, spec.c_delta)) if cd and isplain[m]]
        for m, (s, cd, g) in enumerate(zip(sig, spec.c_delta, spec.g_taps)):
            if cd and not isplain[m]:
                acc("delta", g3("eps", g, 0), cd)
        if wide:
            cascade(wide, 0.0, "delta", 0)
    if want_p:
        cand = [s for m, (s, cp) in enumerate(zip(sig, spec.c_phi)) if cp and isplain[m]]
        s0 = min(cand) if cand else None
        fac = [(s, cp) for m, (s, cp) in enumerate(zip(sig, spec.c_phi))
               if cp and isplain[m] and s0 is not None and (abs(s - s0) < 1e-9 or s * s - s0 * s0 >= INC_MIN ** 2)]
        for s, cp, g, d in zip(sig, spec.c_phi, spec.g_taps, spec.d_taps):
            if cp and not any(abs(s - f[0]) < 1e-12 for f in fac):
                psi_stage("eps", g, d, cp, halo)
        if fac:
            g0, d0 = _g(s0, trunc=trunc), _d(s0, h, trunc=trunc)
            J0 = (len(g0) - 1) // 2
            cascade(fac, s0, "Phi", J0)
            psi_stage("Phi", g0, d0, 1.0, J0)
    outs = (["delta"] if want_d else []) + (["psi0", "psi1", "psi2"] if want_p else [])
    # register halos: outputs 0, Phi its stage's, conv dsts as given
    hal = {"eps": (halo,) * 3, "delta": (0,) * 3, "psi0": (0,) * 3, "psi1": (0,) * 3, "psi2": (0,) * 3}
    for o in ops:
        if o[0] == "conv":
            hal[o[1]] = o[5]
    if want_p and fac:
        hal["Phi"] = (J0,) * 3
    n_pass = sum(len(o[3]) for o in ops if o[0] == "conv")
    pads = 0                                              # passes that read zeros beyond what their input holds (0 in exact mode)
    for o in ops:
        if o[0] == "conv":
            J = (len(o[3]) - 1) // 2
            pads += int(any(o[5][a] + (J if a == o[4] else 0) > hal[o[2]][a] for a in range(3)))
    assert not (exact and pads), ("exact cascade: a pass would read beyond its input", pads)
    return dict(ops=ops, outs=outs, hal=hal, halo=halo, tap_passes=n_pass, zero_fill_passes=pads, exact=exact, trunc=trunc)


_PROGS = {}


def program(spec, halo, fields, exact=True):
    key = (spec, int(halo), tuple(fields), bool(exact))
    if key not in _PROGS:
        _PROGS[key] = build(spec, halo, fields, exact)
    return _PROGS[key]


def _fit(x, hin, hout):
    """centre crop (hin > hout) or zero-pad (hin < hout) each axis from halo hin to halo hout."""
    sl, pad, do_pad = [], [], False
    for a in range(3):
        dlt = hin[a] - hout[a]
        sl.append(slice(dlt, x.shape[a] - dlt) if dlt > 0 else slice(None))
        pad.append((-dlt, -dlt) if dlt < 0 else (0, 0))
        do_pad |= dlt < 0
    x = x[tuple(sl)]
    return jnp.pad(x, pad) if do_pad else x


def _last_use(ops, outs):
    last = {}
    for i, o in enumerate(ops):
        last[o[2]] = i
    return last


def forward(eps, prog, conv=None):
    """eps (core + 2 halo)^3 -> dict(delta=(core), psi=(3, core)) per prog['outs']."""
    conv = conv or sc.conv1d_fast
    R, hal, ops = {"eps": eps}, prog["hal"], prog["ops"]
    last = _last_use(ops, prog["outs"])
    for i, o in enumerate(ops):
        if o[0] == "conv":
            _, dst, src, taps, axis, hout = o
            J = (len(taps) - 1) // 2
            hneed = tuple(hout[a] + (J if a == axis else 0) for a in range(3))
            R[dst] = conv(_fit(R[src], hal[src], hneed), taps, axis)
        else:
            _, dst, src, c = o
            t = c * _fit(R[src], hal[src], hal[dst])
            R[dst] = t if dst not in R else R[dst] + t
        if o[2] != "eps" and last.get(o[2]) == i:
            del R[o[2]]
    out = {}
    if "delta" in prog["outs"]:
        out["delta"] = R["delta"]
    if "psi0" in prog["outs"]:
        out["psi"] = jnp.stack([R["psi0"], R["psi1"], R["psi2"]])
    return out


def transpose(shape, ct, prog, conv=None):
    """the explicit transpose: cotangents dict(delta=, psi=) (any subset of prog's outputs) -> g_eps of `shape`."""
    conv = conv or sc.conv1d_fast_T
    hal, ops = prog["hal"], prog["ops"]
    G = {}
    if "delta" in prog["outs"] and ct.get("delta") is not None:
        G["delta"] = ct["delta"]
    if "psi0" in prog["outs"] and ct.get("psi") is not None:
        for a in range(3):
            G[f"psi{a}"] = ct["psi"][a]
    first = {}
    for i, o in enumerate(ops):
        first.setdefault(o[1], i)
    for i in range(len(ops) - 1, -1, -1):
        o = ops[i]
        dst = o[1]
        if dst not in G:
            continue
        if o[0] == "conv":
            _, _, src, taps, axis, hout = o
            J = (len(taps) - 1) // 2
            hneed = tuple(hout[a] + (J if a == axis else 0) for a in range(3))
            pad = [(0, 0)] * 3
            pad[axis] = (2 * J, 2 * J)
            t = _fit(conv(jnp.pad(G[dst], pad), tuple(taps[::-1]), axis), hneed, hal[src])
        else:
            _, _, src, c = o
            t = _fit(c * G[dst], hal[dst], hal[src])
        G[src] = t if src not in G else G[src] + t
        if first[dst] == i and dst not in ("eps",):
            del G[dst]
    g = G.get("eps")
    return jnp.zeros(shape, jnp.float32) if g is None else g
