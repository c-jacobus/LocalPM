"""SAMPLING_RESULTS.md 9.8 item 1 (CPU, numpy only): per-k-band, per-region autocorrelation of the SAMPLED phase field s'
from a chain's whole-state snapshots (OM_SNAP_EVERY trajectories apart), plus the Omega_m autocorrelation and block means
from the log. Regions: the footprint cube (OM_NC cells at the centre), the buffer shell of BUF cells around it, and the rest.
The band-filtered real-space field restricted to a region is correlated between snapshots; tau_int is integrated to the
first lag where the ACF drops below 0.05 (or 200). A negative ACF at long lags means a monotone drift across the window,
i.e. tau longer than the window. Measured 2026-10-15: under the k-diagonal mass 1 + F(k) every band below k = 0.2 drifts
across 480 trajectories in every region; under OM_MASS=regional the same bands have tau 4-28.
    python omega_band_acf.py CHAINDIR LOG NC BUF OUT.json [MIN_IT]      (run from investigations/)
e.g. python omega_band_acf.py $PSCRATCH/hyppm_runs/omega_hmc_wh_rm/chain0 ../results/omega-hmc-wh_rm-chain0-node.out 64 16 \
        ../results/omega_band_acf_wh_rm0.json 520"""
import sys, glob, json, re, numpy as np
cd, log, NC, BUF = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
fs = sorted(glob.glob(cd + "/snap_*.npz")); MIN_IT = int(sys.argv[6]) if len(sys.argv) > 6 else 0
fs = [f for f in fs if int(re.search(r"snap_(\d+)", f).group(1)) >= MIN_IT]; its = np.array([int(re.search(r"snap_(\d+)", f).group(1)) for f in fs])
RES = 128; DX = 250.0 / RES
k1 = 2 * np.pi * np.fft.fftfreq(RES, DX); kz = 2 * np.pi * np.fft.rfftfreq(RES, DX)
km = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
EDGES = [0.03, 0.075, 0.125, 0.2, 0.3, 0.4, 0.6, 1.0, 1.61]
bands = [(km > lo) & (km <= hi) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
c0 = (RES - NC) // 2; idx = np.arange(RES)
inside1 = (idx >= c0) & (idx < c0 + NC); near1 = (idx >= c0 - BUF) & (idx < c0 + NC + BUF)
IN = inside1[:, None, None] & inside1[None, :, None] & inside1[None, None, :]
NEAR = (near1[:, None, None] & near1[None, :, None] & near1[None, None, :]) & ~IN
FAR = ~(IN | NEAR)
regions = {"in": IN, "near": NEAR, "far": FAR}
print(f"{len(fs)} snapshots, trajectories {its[0]}..{its[-1]}; footprint {NC} cells (+{BUF} buffer): in/near/far fractions "
      f"{IN.mean():.3f}/{NEAR.mean():.3f}/{FAR.mean():.3f}")
# which unshear is right? variance of the in-footprint k<0.125 field for sp, sp - C dth, sp + C dth
sh = np.load(cd + "/shear_state.npz"); C = sh["C"]; th_ref = float(sh["theta_ref"][0])
print("shear_state theta_ref", th_ref, "C rms in/far", float(np.sqrt((C[IN] ** 2).mean())), float(np.sqrt((C[FAR] ** 2).mean())))
lowk = (km > 0.03) & (km <= 0.125)
fields = np.zeros((len(fs), len(bands), RES, RES, RES), np.float32)
oms = np.zeros(len(fs)); var_low = {v: [] for v in ("sp", "sp-Cdth", "sp+Cdth")}
for i, f in enumerate(fs):
    d = np.load(f); sp = d["s"].astype(np.float64); oms[i] = float(d["om"])
    dth = oms[i] - th_ref
    for name, s in (("sp", sp), ("sp-Cdth", sp - C * dth), ("sp+Cdth", sp + C * dth)):
        fk = np.fft.rfftn(s); fl = np.fft.irfftn(np.where(lowk, fk, 0), s=s.shape, axes=(0, 1, 2))
        var_low[name].append(float((fl[IN] ** 2).mean()))
    fk = np.fft.rfftn(sp)
    for b, sel in enumerate(bands):
        fields[i, b] = np.fft.irfftn(np.where(sel, fk, 0), s=sp.shape, axes=(0, 1, 2)).astype(np.float32)
# the in-footprint low-k field's variance over snapshots per variant (the tight F>>1 modes should barely move in the RIGHT coordinates)
print("\nin-footprint k<0.125 field: mean over snapshots of <f^2>_in, and variance over TIME of f per cell (lower = tighter):")
# which unshear is right: the in-footprint low-k field in sp, sp - C dth, sp + C dth; the correct one is the tightest over time
Ck = np.fft.rfftn(C); Clow = np.fft.irfftn(np.where(lowk, Ck, 0), s=C.shape, axes=(0, 1, 2))
flow_sp = np.stack([np.fft.irfftn(np.where(lowk, np.fft.rfftn(np.load(f)["s"].astype(np.float64)), 0), s=(RES, RES, RES), axes=(0, 1, 2))[IN] for f in fs])
dth = oms - th_ref
for name, sign in (("sp", 0.0), ("sp-Cdth", -1.0), ("sp+Cdth", 1.0)):
    fv = flow_sp + sign * Clow[IN][None, :] * dth[:, None]
    print(f"  {name:8s}: <f^2> {float((fv ** 2).mean()):.4f}   time-variance per cell {float(fv.var(axis=0).mean()):.4f}")
# ACF per band and region
lags = sorted(set(int(b - a) for a in its for b in its if b > a))
out = dict(nc=NC, buf=BUF, its=its.tolist(), oms=oms.tolist(), edges=EDGES, acf={})
print("\nACF of the sampled field s' per k-band and region; lag in trajectories. tau_int (trunc. at first ACF<0.05 or lag 200).")
hdr = "band        region   var/cell   " + " ".join(f"L{l:<4d}" for l in (10, 20, 30, 50, 100, 150, 200, 300)) + "   tau_int"
print(hdr)
for b, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
    for rn, rm in regions.items():
        x = fields[:, b][:, rm]            # [T, cells]
        x = x - x.mean(axis=0, keepdims=True)
        v = float((x ** 2).mean())
        acf = {}
        for l in lags:
            pairs = [(i, j) for i in range(len(its)) for j in range(len(its)) if its[j] - its[i] == l]
            if len(pairs) < 3: continue
            acf[l] = float(np.mean([(x[i] * x[j]).mean() for i, j in pairs]) / v)
        tau = 1.0; 
        for l in sorted(acf):
            if l > 200 or acf[l] < 0.05: break
            tau += 2 * 10 * acf[l] if l == 10 else 2 * (l - prev) * 0.5 * (acf[l] + acf[prev])
            prev = l
        out["acf"][f"{lo}-{hi}/{rn}"] = dict(var=v, acf=acf, tau=tau)
        print(f"{lo:5.3f}-{hi:5.3f} {rn:6s} {v:9.4f}   " + " ".join(f"{acf.get(l, float('nan')):+5.2f}" for l in (10, 20, 30, 50, 100, 150, 200, 300)) + f"   {tau:6.0f}")
# Omega_m from the log, every trajectory
rows_ = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r"\[run\] it +(\d+) Om ([0-9.]+) U", open(log).read())]
m_rel = re.search(r"relaxation over at trajectory (\d+)", open(log).read())
it_from = int(m_rel.group(1)) + 40 if m_rel else MIN_IT            # a continued chain: window from MIN_IT
om_t = np.array([o_ for i_, o_ in rows_ if i_ >= it_from]); o = om_t - om_t.mean()
print(f"\nOmega_m from the log: {len(rows_)} trajectories, window from {it_from}: n={len(o)}, mean {om_t.mean():.4f} sd {o.std():.4f}")
acf_om = [float((o[:-l] * o[l:]).mean() / (o ** 2).mean()) for l in range(1, min(250, len(o) // 2))]
print("  ACF at lags 1,2,5,10,20,50,100,150,200: " + " ".join(f"{acf_om[l-1]:+.2f}" for l in (1, 2, 5, 10, 20, 50, 100, 150, 200) if l - 1 < len(acf_om)))
w = len(o) // 4
print("  quarter-window means: " + " ".join(f"{om_t[i*w:(i+1)*w].mean():.4f}" for i in range(4)))
out["om_acf"] = acf_om
json.dump(out, open(sys.argv[5] if len(sys.argv) > 5 else "acf_out.json", "w"))
