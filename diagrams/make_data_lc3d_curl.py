"""Data for more displacement-cone light-cone CANDIDATES like the chosen one (lc3d_pick.npz): a small CURLING cluster, a strong
non-linear correction at the centre, nothing leaving the frame.

    python diagrams/make_data_lc3d_curl.py      (after make_data_toy.py; numpy, seconds)

Same drawing frame as the light-cone figures, searched over 16 Lagrangian sheets of the toy PM (toy_slabs.npz from
make_data_toy_slabs.py; 1.95 h^-1 Mpc spacing; bulk flow removed;
departures from the 1LPT lines drawn x EXAG = 1.5). The window is FIXED at the chosen figure's +-11 h^-1 Mpc. Rules:
  * a sparse patch: (2 m + 1)^2 lattice points, m = 3 or 4, every lattice point (<= 81 world lines);
  * NOTHING LEAVES THE FRAME: every drawn point (the 1LPT line's end and the exaggerated BullFrog positions at every node) has
    |x|, |y| <= 0.97 W;
  * the displacement cone (radius = the patch's max in-plane Zel'dovich speed |psi_1 - <psi_1>| x D): 0.55 W <= radius <= W
    (>= 0.75 W left 5 patches in frame at +-11, none with a small cluster to the left);
  * a SMALL cluster: 5 - 16 particles collapsed below an in-plane Jacobian J = 0.3 at a = 1, rms radius <= 0.25 W about their final
    centroid, which lies >= 0.15 W toward the screen-left of the figure's view (azim -122 deg) and >= 0.3 W from the central particle;
  * CURLING: the cluster particles' drawn positions, relative to the cluster's centroid, sweep an angle between a = 0.1 and 1
    (unwrapped over the 9 nodes); curl = the median |swept angle| (rad) + the fraction of the cluster that shell-crossed (J < 0);
  * the central particle away from clustering (J >= 0.8 at it and on average around it) with a STRONG non-linear correction,
    |N-body - 1LPT| at a = 1 >= 1.5 h^-1 Mpc;
  score = non-linear correction / W x (1 + 2 curl) x min(1.5, 0.25 W / cluster rms radius) x sqrt(cone radius / W).
The chosen patches (option 1 at (51, 52); candidate 1 at (85, 19), kept as lc3d_pick.npz) and centres within 4 cells of them are
excluded; of the four best with centres at least 4 cells apart, the chosen one (candidate 3) is written as
diagrams/data/lc3d_pick.npz (Rbox = W). Absolute calibration of the toy field asserted first (CLAUDE.md READ FIRST).
"""
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BULK = Path(os.environ.get("DIAG_BULK", "/pscratch/sd/c/cjacobus/hyppm_runs/diagrams"))
TS = np.load(BULK / "toy_slabs.npz")                  # 16 Lagrangian sheets of the same toy PM (make_data_toy_slabs.py)
N, dx = int(TS["N"]), float(TS["dx"])
calib = json.loads(str(TS["calib"]))
assert calib["skew_delta"] > 2 and calib["max_delta"] > 50
EXAG, W = 1.5, 11.0
Dn = np.asarray(TS["D"])
az = np.deg2rad(-122.0)
LEFT = -np.array([-np.sin(az), np.cos(az)])
EXCL = [(51, 52), (85, 19)]                          # sheet 0 (iz = 64): the chosen patches (option 1, candidate 1 = lc3d_pick.npz)


def sheet(sh):
    traj = TS["traj"][:, :2, sh].reshape(9, 2, N, N)
    q = TS["q"][:2, sh].reshape(2, N, N)
    p1 = TS["psi1"][:2, sh].reshape(2, N, N)
    p2 = TS["psi2"][:2, sh].reshape(2, N, N)
    xf = traj[-1]
    J = np.gradient(xf[0], dx, axis=0) * np.gradient(xf[1], dx, axis=1) - np.gradient(xf[0], dx, axis=1) * np.gradient(xf[1], dx, axis=0)
    return traj, q, p1, p2, J


cands = []
for sh in range(len(TS["iz"])):
    traj, q, p1, p2, J = sheet(sh)
    for m in (3, 4):
        for ic in range(m + 2, N - m - 2):
            for jc in range(m + 2, N - m - 2):
                if sh == 0 and any(max(abs(ic - e[0]), abs(jc - e[1])) < 4 for e in EXCL):
                    continue
                if J[ic, jc] < 0.8 or J[ic - 1:ic + 2, jc - 1:jc + 2].mean() < 0.8:
                    continue
                sl = (slice(ic - m, ic + m + 1), slice(jc - m, jc + m + 1))
                Jp = J[sl].ravel()
                cl = Jp < 0.3
                ncl = int(cl.sum())
                if not 5 <= ncl <= 16:
                    continue
                v = p1[(slice(None),) + sl].reshape(2, -1)
                vr = v - v.mean(1, keepdims=True)
                vmax = np.hypot(*vr).max()
                if not 0.55 * W <= vmax <= W:
                    continue
                qq = (q[(slice(None),) + sl] - q[:, ic, jc][:, None, None]).reshape(2, -1)
                tr = (traj[(slice(None), slice(None)) + sl] - q[:, ic, jc][None, :, None, None]).reshape(9, 2, -1)
                trb = tr.mean(2, keepdims=True)
                zan = qq[None] + Dn[:, None, None] * vr[None]
                nb = zan + EXAG * ((tr - trb) - zan)
                if max(np.abs(zan).max(), np.abs(nb).max()) > 0.97 * W:
                    continue
                c = len(Jp) // 2
                xr = (tr - trb)[-1]
                mc = xr[:, cl].mean(1)
                rcl = np.sqrt(((xr[:, cl] - mc[:, None]) ** 2).sum(0).mean())
                if rcl > 0.25 * W or LEFT @ mc < 0.15 * W or np.hypot(*(xr[:, c] - mc)) < 0.3 * W:
                    continue
                rel = nb[:, :, cl] - nb[:, :, cl].mean(2, keepdims=True)    # drawn cluster positions about their centroid, per node
                ang = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]), axis=0)
                sweep = np.abs(ang[-1] - ang[0])
                curl = float(np.median(sweep)) + float((Jp[cl] < 0).mean())
                nl = float(np.hypot(*(xr[:, c] - zan[-1][:, c])))
                if nl < 1.5:                                       # a strong non-linear correction at the centre
                    continue
                sc = nl / W * (1 + 2 * curl) * min(1.5, 0.25 * W / max(rcl, 1e-6)) * (vmax / W) ** 0.5
                cands.append((sc, sh, m, ic, jc, float(vmax), nl, ncl, float(rcl), float(LEFT @ mc / W), float(J[ic, jc]), curl,
                              float(np.median(sweep)), float((Jp[cl] < 0).mean())))
cands.sort(reverse=True)
pick = []
for cd in cands:
    if all(cd[1] != p[1] or max(abs(cd[3] - p[3]), abs(cd[4] - p[4])) >= 4 for p in pick):
        pick.append(cd)
    if len(pick) == 4:
        break
print(f"[lc3d_curl] {len(cands)} candidates; picked {len(pick)}")
CHOSEN = 3                                           # the chosen patch (candidate 3 of this search): written as lc3d_pick.npz
sc, sh, m, ic, jc, vmax, nl, ncl, rcl, lft, jc0, curl, sw, fx = pick[CHOSEN - 1]
traj, q, p1, p2, J = sheet(sh)
I = np.arange(ic - m, ic + m + 1)
ii, jj = np.meshgrid(I, np.arange(jc - m, jc + m + 1), indexing="ij")
ii, jj = ii.ravel(), jj.ravel()
qo = q[:, ic, jc]
o = int(np.nonzero((ii == ic) & (jj == jc))[0][0])
np.savez_compressed(HERE / "data" / "lc3d_pick.npz", D=TS["D"], a=TS["a"], D_t=TS["D_t"], D2_t=TS["D2_t"],
                    q=q[:, ii, jj] - qo[:, None], p1=p1[:, ii, jj], p2=p2[:, ii, jj],
                    traj=traj[:, :, ii, jj] - qo[None, :, None], origin=o, R=vmax, Rbox=W, J=J[ii, jj],
                    centre=np.array([ic, jc]), stride=1, iz=int(TS['iz'][sh]))
print(f"[lc3d_curl] chosen (candidate {CHOSEN}): sheet iz = {int(TS['iz'][sh])}, centre ({ic}, {jc}), {len(ii)} particles, cone {vmax:.1f} "
      f"h^-1 Mpc; central J {jc0:.2f}, non-linear correction {nl:.2f}; cluster {ncl}, {lft:.2f} W left; curl: median sweep "
      f"{np.degrees(sw):.0f} deg, shell-crossed {fx:.0%}; saved diagrams/data/lc3d_pick.npz")
