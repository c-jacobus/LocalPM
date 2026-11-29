"""Data for the 5 x 5 light-cone + BullFrog figure (lightcone_bullfrog_5x5): the sculpted 2-D gravity toy of make_data_lc2d_sculpt.py,
re-sculpted for the central 5 x 5 shown particles (|q_x|, |q_y| <= 4 h^-1 Mpc, 2 h^-1 Mpc spacing). An ILLUSTRATION, not a calibrated
cosmological field (no sigma_8 / skewness check applies; the figure says so), like its parent.

    python diagrams/make_data_lc2d_sculpt5.py           (numpy, a few minutes: searches the design below, writes the best)

Same box, particles, force, Gaussian random field (the parent's chosen seed and rms) and BullFrog steps as the parent; its functions are
reused verbatim (the parent's code above its search is executed). Starting from the parent's final design, the search moves the
cluster blob along screen-left (4.5 - 6 h^-1 Mpc out: closer in it captures the central particle too) and makes it heavier and wider
(so more of the 5 x 5's left particles fall into the curling knot),
strengthens the central particle's own line-of-sight filament and varies its offset / length (a larger non-linear correction) and adds a void on the screen-right
(the right side disperses away from the central path, so it is visible). Rules: the central tip ends >= 2.5 h^-1 Mpc from the knot,
its correction as seen is 1.5 - 2.5 h^-1 Mpc (2-3x the parent's; stronger filaments give up to 4 but then gather the right side and
empty the knot), every drawn point lies within 6.5 h^-1 Mpc and the cone (the shown particles' max Zel'dovich speed) within 5 (the
parent's J > 0 rule for the central particle is dropped: its own final design had J = -0.18); scored on the 5 x 5:
  (central correction as seen) x (cluster members among the 25) x min(1, swing / 90 deg) x (1 + median screen distance of the
  right-side particles' tips from the central tip) / (1 + # right-side tips within 1.5 h^-1 Mpc of it).
The 4 right-side particles in the central particle's own line-of-sight column always end near it (its filament runs along that
column); the rest disperse. Writes diagrams/data/lc3d_sculpt5.npz (layout of lc3d_sculpt.npz, the 25 shown particles only).
"""
import itertools
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_src = (HERE / "make_data_lc2d_sculpt.py").read_text()
exec(compile(_src[:_src.index("best, n_ok = None, 0")], "make_data_lc2d_sculpt.py", "exec"))   # Q, KS, run, blobs, grf, ... verbatim

P0 = np.load(HERE / "data" / "lc3d_sculpt.npz")
SEED, RMS = int(P0["grf_seed"]), float(P0["grf_rms"])
D0 = [list(r) for r in P0["sculpt"]]                                 # parent design: blob, tilted filament, centre's filament, back void
G = grf(SEED) * RMS
K5 = np.array([k for k in KS if np.abs(Q[:, k]).max() <= 4.0 + 1e-9])
O5 = int(np.nonzero(K5 == (NP // 2) * NP + NP // 2)[0][0])
LEFT = -RIGHT


def measure5(PSI, traj, cen0):
    xf = traj[-1].reshape(2, NP, NP)
    Jf = np.gradient(xf[0], dq, axis=0) * np.gradient(xf[1], dq, axis=1) - np.gradient(xf[0], dq, axis=1) * np.gradient(xf[1], dq, axis=0)
    J = Jf.ravel()
    # the knot: the full field's collapsed particles that started within 4 of the blob; its centre = their median final position
    near = (np.hypot(*(Q - np.asarray(cen0)[:, None])) < 3.0) & (J < 0.3)
    if near.sum() < 3:
        return None
    kc = np.median(traj[-1][:, near], axis=1)
    q5, psi5, tr5 = Q[:, K5], PSI[:, K5], traj[:, :, K5]
    rel = tr5 - tr5.mean(2, keepdims=True)
    vr = psi5 - psi5.mean(1, keepdims=True)
    zan = q5[None] + Dn[:, None, None] * vr[None]
    cl = np.hypot(*(tr5[-1] - kc[:, None])) < 1.5                      # members: shown particles ending in the knot
    if cl.sum() >= 2:
        rc = tr5[:, :, cl] - kc[None, :, None]
        sw = float(np.median(np.degrees(np.abs(np.unwrap(np.arctan2(rc[:, 1], rc[:, 0]), axis=0)[-1] - np.arctan2(rc[0, 1], rc[0, 0])))))
    else:
        sw = 0.0
    dc_ = rel[-1][:, O5] - zan[-1][:, O5]
    nl_scr = float(np.hypot(RIGHT @ dc_, SIN_EL * (DEPTH @ dc_)))
    right = (RIGHT @ q5) > 0.5
    dtip = tr5[-1][:, right] - tr5[-1][:, [O5]]
    d_scr = np.hypot(RIGHT @ dtip, SIN_EL * (DEPTH @ dtip))           # tip-to-tip distance as seen
    return dict(J=J[K5], q=q5, psi=psi5, tr=tr5, ncl=int(cl.sum()), swing=sw, nl_scr=nl_scr, nl_c=float(np.hypot(*dc_)),
                J_c=float(J[K5][O5]), d_c=float(np.hypot(*(tr5[-1][:, O5] - kc))), d_right=float(np.median(d_scr)),
                n_right_near=int((d_scr < 1.5).sum()), ext=float(max(np.abs(zan).max(), np.abs(rel).max())),
                vmax=float(np.hypot(*vr).max()), kc=kc)


best, n_ok = None, 0
for dist, perp, amp, sg, cf, co, cl_, (rd, rv, rw) in itertools.product(
        (5.5, 6.0), (0.0, 0.8), (7.0, 10.0, 14.0), (1.5,), (8.0, 12.0, 16.0, 22.0), (1.0, 1.4, 2.0), (1.5, 2.5),
        ((3.5, -2.0, 2.5), (4.5, -3.0, 3.0), (5.5, -3.0, 3.0), (5.0, -5.0, 3.0), (6.0, -5.0, 3.5))):
    perp_v = np.array([-LEFT[1], LEFT[0]])
    cx, cy = dist * LEFT + perp * perp_v
    blob = [amp, cx, cy, sg, sg, 0.0]
    fil = [D0[1][0] * amp / D0[0][0], cx + (D0[1][1] - D0[0][1]), cy + (D0[1][2] - D0[0][2])] + D0[1][3:]   # the tilted filament, moved with it
    own = [cf, co * RIGHT[0], co * RIGHT[1], cl_] + D0[2][4:]   # the centre's own filament: stronger, co to the screen-right, cl_ long
    design = [blob, fil, own, D0[3]] + ([[rv, rd * RIGHT[0], rd * RIGHT[1], rw, rw, 0.0]] if rv else [])
    m = measure5(*run(blobs(design) + G), (cx, cy))
    if (m is None or m["d_c"] < 2.5 or m["ext"] > 6.5 or m["vmax"] > 5.0 or not 1.5 <= m["nl_scr"] <= 2.5):
        continue
    n_ok += 1
    sc = m["nl_scr"] * m["ncl"] * min(1.0, m["swing"] / 90.0) * (1 + m["d_right"]) / (1 + m["n_right_near"])
    if best is None or sc > best[0]:
        best = (sc, design, m)
assert best is not None, "no design met the rules"
sc, design, m = best
print(f"[sculpt5] {n_ok} designs met the rules; best design:\n{np.array(design).round(3)}")
print(f"[sculpt5] central: correction {m['nl_c']:.2f} h^-1 Mpc ({m['nl_scr']:.2f} as seen; parent 7 x 7 ~0.7), J {m['J_c']:.2f}, "
      f"{m['d_c']:.2f} from the knot")
print(f"[sculpt5] knot: {m['ncl']} of the 25 shown particles, median swing {m['swing']:.0f} deg")
print(f"[sculpt5] right side: median tip distance from the central tip {m['d_right']:.2f} as seen, {m['n_right_near']} within 1.5")
print(f"[sculpt5] drawn extent {m['ext']:.2f}; cone radius {m['vmax']:.2f}")
np.savez_compressed(HERE / "data" / "lc3d_sculpt5.npz", D=Dn, a=np.asarray(S["all_a"]), D_t=P0["D_t"], D2_t=P0["D2_t"], q=m["q"],
                    p1=m["psi"], p2=np.zeros_like(m["psi"]), traj=m["tr"], origin=O5, R=m["vmax"], Rbox=m["ext"], J=m["J"], EXAG=1.0,
                    sculpt=np.array(design), grf_seed=SEED, grf_rms=RMS)
print("[sculpt5] saved diagrams/data/lc3d_sculpt5.npz")
