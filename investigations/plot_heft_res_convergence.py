"""SAMPLING_RESULTS 9.116: T(k) = sqrt(P_model / P_Abacus) and r(k) = P_x / sqrt(P_model P_Abacus) of the potential-width HEFT galaxies (coefficients
fitted per configuration on k <= 0.4, mean of 4 Abacus boxes at their own phases) and of the matter (ph3001, real space) against Abacus, for
128 / 256 / 512 particles (and 1x mesh) per Gpc at 2 / 4 / 8 / 12 steps, 512 / 16 as the reference; plus the band summary and the matched-IC check.
    python plot_heft_res_convergence.py   -> figures/heft_res_convergence.{png,pdf}, results/heft_res_convergence.json"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.plotting import style as S   # noqa: E402
D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/heft_resconv"); ROOT = Path(__file__).resolve().parents[1]
NS, NPS = [64, 128, 256], [2, 4, 8, 12]; BOXES = ["3000", "3001", "3002", "3003"]
C = {(n, p): dict(np.load(D / f"conf_N{n}_np{p}.npz")) for n in NS for p in NPS + [16] if (D / f"conf_N{n}_np{p}.npz").exists()}
REF = C[(256, 16)]; k = REF["k"]


def gal(c, kfit=0.4, q="T"):
    Pm = np.mean([c[f"gPm_{b}_k{kfit:g}"] for b in BOXES], 0); Pd = np.mean([c[f"gPd_{b}_k{kfit:g}"] for b in BOXES], 0); Px = np.mean([c[f"gPx_{b}_k{kfit:g}"] for b in BOXES], 0)
    Pr = np.mean([c[f"gPr_{b}_k{kfit:g}"] for b in BOXES], 0)
    return {"T": np.sqrt(Pm / Pd), "r": Px / np.sqrt(Pm * Pd), "res": Pr / Pd}[q]


mat = lambda c, q: np.sqrt(c["mPm"] / c["mPa"]) if q == "T" else c["mPx"] / np.sqrt(c["mPm"] * c["mPa"])
# matched-IC check: the linear delta_L shell power must agree across grids
chk = max(float(np.max(np.abs(c[f"PL_{b}"] / REF[f"PL_{b}"] - 1))) for c in C.values() for b in BOXES)
print(f"[check] matched ICs: max |P_L(config) / P_L(512/Gpc) - 1| over k <= 0.4, 4 boxes, all configs = {chk:.2e}")
bands = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4)]; summ = {}
print(f"{'per Gpc':>7s} {'steps':>5s} | galaxy T (fit k<=0.4) per band 0-.1 .1-.2 .2-.3 .3-.4 | galaxy r | resid / resid(512/16) | matter T | matter r   (k bands)")
for (n, p), c in sorted(C.items()):
    row = {}
    for nm, f in (("gT", lambda: gal(c, 0.4, "T")), ("gr", lambda: gal(c, 0.4, "r")), ("gres", lambda: gal(c, 0.4, "res") / gal(REF, 0.4, "res")),
                  ("gT03", lambda: gal(c, 0.3, "T")), ("gr03", lambda: gal(c, 0.3, "r")), ("gres03", lambda: gal(c, 0.3, "res") / gal(REF, 0.3, "res")),
                  ("mT", lambda: mat(c, "T")), ("mr", lambda: mat(c, "r"))):
        v = f(); row[nm] = [float(v[(k >= a) & (k < b)].mean()) for a, b in bands]
    summ[f"{2 * n}/Gpc, {p} steps"] = row
    g = lambda v: " ".join(f"{x:.3f}" for x in v)
    print(f"{2 * n:7d} {p:5d} | {g(row['gT'])} | {g(row['gr'])} | {g(row['gres'])} | {g(row['mT'])} | {g(row['mr'])}")
json.dump(dict(check_PL=chk, k_bands=bands, rows=summ, note="galaxy rows: fit on k<=0.4 (gT, gr, gres) and k<=0.3 (gT03, gr03, gres03); gres = post-fit residual power / data power, relative to 512/Gpc 16 steps"),
          open(ROOT / "results" / "heft_res_convergence.json", "w"), indent=1)
# figure: columns = resolution, rows = galaxy T, galaxy r, matter T, matter r; lines = steps
S.use_prd_style(0.8); fig, ax = plt.subplots(4, 3, figsize=(13, 13), sharex=True); cols = {2: S.SERIES[3], 4: S.SERIES[1], 8: S.SERIES[2], 12: S.SERIES[0]}
rows = [("galaxies: $T(k)$", lambda c: gal(c, 0.4, "T")), ("galaxies: $r(k)$", lambda c: gal(c, 0.4, "r")), ("matter: $T(k)$", lambda c: mat(c, "T")), ("matter: $r(k)$", lambda c: mat(c, "r"))]
for j, n in enumerate(NS):
    for i, (lab, f) in enumerate(rows):
        a = ax[i, j]
        for p in NPS:
            if (n, p) in C:
                a.plot(k, f(C[(n, p)]), color=cols[p], lw=1.6, label=f"{p} steps")
        a.plot(k, f(REF), color=S.INK, lw=1.2, ls="--", label="512/Gpc, 16 steps")
        for kk in (0.3, 0.4):
            a.axvline(kk, color=S.INK, lw=0.6, ls=":")
        if i in (0, 2):
            a.axhline(1, color=S.INK, lw=0.6)
        if j == 0:
            a.set_ylabel(lab)
        if i == 0:
            a.set_title(f"{2 * n}$^3$ per Gpc ($dx$ = {500 / n:.2f} Mpc/$h$)")
        if i == 3:
            a.set_xlabel(r"$k$ [$h$/Mpc]")
    ax[0, 0].legend(fontsize=8)
ylims = [(0.6, 1.15), (0.55, 1.0), (0.5, 1.1), (0.75, 1.0)]
for i, yl in enumerate(ylims):
    for a in ax[i]:
        a.set_ylim(*yl); a.set_xlim(0.0, 0.41)
fig.suptitle("Forward resolution vs Abacus at matched ICs: potential-width HEFT galaxies (coefficients fitted to $k\\leq0.4$, 4 boxes) and matter (ph3001)\n"
             "Abacus fields re-windowed to each model mesh; 1x mesh, 2LPT at $a=0.1$, no PGD", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95))
for e in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"heft_res_convergence.{e}", dpi=140)
print("-> figures/heft_res_convergence.{png,pdf}, results/heft_res_convergence.json")

# ---- stochasticity-corrected comparison (user, 2026-11-12: "include/account for stochasticity when comparing galaxies") ----
# The Abacus galaxies = deterministic part + HOD stochasticity N(k) that no forward can predict. N = the measured floor (hod_floor.py, SAMPLING_RESULTS
# 9.89: the realised HOD galaxies vs their EXPECTED occupation on the true haloes): a box-averaged fraction f(k) of the Poisson shot noise V / N_gal per
# band (0.44-0.50, flat), carried through each model mesh's re-windowing (shell mean of W_N^2 / W_256^2). Then P_det = P_d - N and
#   T_det = sqrt(P_m / P_det),  r_det = P_x / sqrt(P_m P_det)   (ceiling 1; the perfect expected-occupation field reaches r = sqrt(P_det / P_d)).
FL = json.load(open(ROOT / "results" / "hod_floor_sat.json")); FB = ["0.02-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4"]; BE = [0.0, 0.1, 0.2, 0.3, 0.41]
fband = np.array([np.mean([FL[b][x]["Perr_over_Pshot"] for b in FL]) for x in FB]); rceil = np.array([np.mean([FL[b][x]["r_expected_vs_data"] for b in FL]) for x in FB])
PSHOT = 500.0 ** 3 / 37500.0; fk = fband[np.clip(np.searchsorted(BE, k, side="right") - 1, 0, 3)]


def wratio(n):
    kf_ = 2 * np.pi / 500.0; sc = lambda kk, m: np.sinc(kk * 500.0 / m / 2 / np.pi) ** 2
    k1 = 2 * np.pi * np.fft.fftfreq(n, 500.0 / n); k3 = 2 * np.pi * np.fft.rfftfreq(n, 500.0 / n); kk = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    w = lambda m: sc(k1, m)[:, None, None] * sc(k1, m)[None, :, None] * sc(k3, m)[None, None, :]; R_ = (w(n) / w(256)) ** 2
    e_ = kf_ * np.arange(0.5, 0.4 / kf_ + 0.5 + 1e-9, 2); e_ = e_[e_ <= 0.4 + 1e-12]
    return np.array([R_[(kk >= a) & (kk < b)].mean() for a, b in zip(e_[:-1], e_[1:])])


WR = {n: wratio(n) for n in NS}


def gal_det(c, n, q, kfit=0.4):
    Pm = np.mean([c[f"gPm_{b}_k{kfit:g}"] for b in BOXES], 0); Pd = np.mean([c[f"gPd_{b}_k{kfit:g}"] for b in BOXES], 0); Px = np.mean([c[f"gPx_{b}_k{kfit:g}"] for b in BOXES], 0)
    Pdet = Pd - fk * PSHOT * WR[n]
    return np.sqrt(Pm / Pdet) if q == "T" else Px / np.sqrt(Pm * Pdet)


print(f"\n[stochasticity] floor f(k) = N / P_shot per band {np.round(fband, 3)}; ceiling r of the expected-occupation field {np.round(rceil, 3)}")
print(f"{'per Gpc':>7s} {'steps':>5s} | galaxy T_det per band 0-.1 .1-.2 .2-.3 .3-.4 | galaxy r_det                | r / ceiling")
summ_det = {}
for (n, p), c in sorted(C.items()):
    Td, rd = gal_det(c, n, "T"), gal_det(c, n, "r"); rr = gal(c, 0.4, "r")
    row = dict(T_det=[float(Td[(k >= a) & (k < b)].mean()) for a, b in bands], r_det=[float(rd[(k >= a) & (k < b)].mean()) for a, b in bands],
               r_over_ceiling=[float(rr[(k >= a) & (k < b)].mean()) / rc for (a, b), rc in zip(bands, rceil)])
    summ_det[f"{2 * n}/Gpc, {p} steps"] = row; g = lambda v: " ".join(f"{x:.3f}" for x in v)
    print(f"{2 * n:7d} {p:5d} | {g(row['T_det'])} | {g(row['r_det'])} | {g(row['r_over_ceiling'])}")
J = json.load(open(ROOT / "results" / "heft_res_convergence.json")); J.update(stochasticity=dict(floor_fraction=fband.tolist(), r_ceiling=rceil.tolist(), P_shot=PSHOT, rows=summ_det))
json.dump(J, open(ROOT / "results" / "heft_res_convergence.json", "w"), indent=1)
fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
for j, n in enumerate(NS):
    for i, (q, lab) in enumerate((("T", r"galaxies, stochasticity removed: $T_{\rm det}(k)$"), ("r", r"galaxies, stochasticity removed: $r_{\rm det}(k)$"))):
        a = ax[i, j]
        for p in NPS:
            if (n, p) in C:
                a.plot(k, gal_det(C[(n, p)], n, q), color=cols[p], lw=1.6, label=f"{p} steps")
        a.plot(k, gal_det(REF, 256, q), color=S.INK, lw=1.2, ls="--", label="512/Gpc, 16 steps"); a.axhline(1, color=S.INK, lw=0.6)
        for kk in (0.3, 0.4):
            a.axvline(kk, color=S.INK, lw=0.6, ls=":")
        a.set_ylim(0.6, 1.1) if q == "T" else a.set_ylim(0.7, 1.02); a.set_xlim(0, 0.41)
        if j == 0:
            a.set_ylabel(lab, fontsize=9)
        if i == 0:
            a.set_title(f"{2 * n}$^3$ per Gpc ($dx$ = {500 / n:.2f} Mpc/$h$)")
        if i == 1:
            a.set_xlabel(r"$k$ [$h$/Mpc]")
ax[0, 0].legend(fontsize=8)
fig.suptitle("Potential-width HEFT vs Abacus galaxies with the HOD stochasticity removed: $P_{\\rm det} = P_d - N$, $N$ = the measured HOD floor (9.89)", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94))
for e in ("png", "pdf"):
    fig.savefig(ROOT / "figures" / f"heft_res_convergence_det.{e}", dpi=140)
print("-> figures/heft_res_convergence_det.{png,pdf}")

# ---- 2x force mesh (user, 2026-11-12: "try 1x and 2x for 128 and 256") ----
C2 = {(n, p): dict(np.load(D / f"conf_N{n}_np{p}_mf2.npz")) for n in (64, 128) for p in NPS if (D / f"conf_N{n}_np{p}_mf2.npz").exists()}
print(f"\n2x force mesh | galaxy r per band | resid / resid(512/16) | r_det | matter T | matter r")
s2 = {}
for (n, p), c in sorted(C2.items()):
    gr, gres, rd, mT, mr = gal(c, 0.4, "r"), gal(c, 0.4, "res") / gal(REF, 0.4, "res"), gal_det(c, n, "r"), mat(c, "T"), mat(c, "r")
    bm = lambda v: [float(v[(k >= a) & (k < b)].mean()) for a, b in bands]; row = dict(gr=bm(gr), gres=bm(gres), r_det=bm(rd), mT=bm(mT), mr=bm(mr)); s2[f"{2 * n}/Gpc x2, {p} steps"] = row
    g = lambda v: " ".join(f"{x:.3f}" for x in v)
    print(f"{2 * n:4d}/Gpc x2 {p:3d} st | {g(row['gr'])} | {g(row['gres'])} | {g(row['r_det'])} | {g(row['mT'])} | {g(row['mr'])}")
J = json.load(open(ROOT / "results" / "heft_res_convergence.json")); J["mesh_2x"] = s2; json.dump(J, open(ROOT / "results" / "heft_res_convergence.json", "w"), indent=1)

# ---- in-loop PGD at 256/Gpc (user, 2026-11-12: "256 at 2x mesh with in-loop PGD for 4 and 8 steps"): f mode, g 0.6 on the second half of the steps ----
CP = {}
for p in (4, 8):
    for tag, sfx in (("1x", ""), ("1x + PGD", "_pgdf"), ("2x", "_mf2"), ("2x + PGD", "_mf2_pgdf")):
        f = D / f"conf_N128_np{p}{sfx}.npz"
        if f.exists():
            CP[(tag, p)] = dict(np.load(f))
print(f"\n256/Gpc variants   | galaxy r per band 0-.1 .1-.2 .2-.3 .3-.4 | resid / resid(512/16) | r_det                      | matter T                   | matter r")
sp = {}
for (tag, p), c in sorted(CP.items(), key=lambda t: (t[0][1], t[0][0])):
    bm = lambda v: [float(v[(k >= a) & (k < b)].mean()) for a, b in bands]
    row = dict(gr=bm(gal(c, 0.4, "r")), gres=bm(gal(c, 0.4, "res") / gal(REF, 0.4, "res")), r_det=bm(gal_det(c, 128, "r")), T_det=bm(gal_det(c, 128, "T")), mT=bm(mat(c, "T")), mr=bm(mat(c, "r")))
    sp[f"256/Gpc {tag}, {p} steps"] = row; g = lambda v: " ".join(f"{x:.3f}" for x in v)
    print(f"{tag:9s} {p:2d} steps | {g(row['gr'])} | {g(row['gres'])} | {g(row['r_det'])} | {g(row['mT'])} | {g(row['mr'])}")
J = json.load(open(ROOT / "results" / "heft_res_convergence.json")); J["pgd_256"] = sp; json.dump(J, open(ROOT / "results" / "heft_res_convergence.json", "w"), indent=1)

# ---- galaxy-layer extensions (user, 2026-11-12: "other ways to recover galaxy power at 256^3"): 1x mesh, 4 steps, scored against the 512/16 baseline ----
VAR = [("base", ""), ("coll", "_coll"), ("ncol", "_ncol"), ("coll + ncol", "_cn"), ("k2, k4 counterterms", "_k24"), ("cubic (d3, ds2, s3t, gst)", "_cub"), ("coll + ncol + k2, k4", "_cnk"), ("operator smoothing rs 1.24 (Lambda 0.8)", "_rs124"), ("operator smoothing rs 1.8", "_rs18"), ("operator smoothing rs 0.62 (Lambda 1.6)", "_rs062")]
base512 = gal(C[(256, 4)], 0.4, "res"); base256 = gal(C[(128, 4)], 0.4, "res"); bm = lambda v: np.array([float(v[(k >= a) & (k < b)].mean()) for a, b in bands])
gap = bm(base256 / gal(REF, 0.4, "res")) - 1
print(f"\nextensions, 4 steps  | resid / resid(512/16 base) per band 0-.1 .1-.2 .2-.3 .3-.4 | r_det per band            | 256/Gpc: fraction of the 256->512 gap closed")
sx = {}
for name, tg in VAR:
    for n in (128, 256):
        f = D / f"conf_N{n}_np4{tg}.npz"
        if not f.exists():
            continue
        c = dict(np.load(f)); rr = bm(gal(c, 0.4, "res") / gal(REF, 0.4, "res")); rd = bm(gal_det(c, n, "r"))
        closed = (gap - (rr - 1)) / gap if n == 128 else None
        sx[f"{2 * n}/Gpc {name}"] = dict(resid_ratio=rr.tolist(), r_det=rd.tolist(), gap_closed=None if closed is None else closed.tolist())
        g = lambda v: " ".join(f"{x:.3f}" for x in v)
        print(f"{2 * n:4d}/Gpc {name:26s} | {g(rr)} | {g(rd)} | {'' if closed is None else g(closed)}")
J = json.load(open(ROOT / "results" / "heft_res_convergence.json")); J["galaxy_extensions"] = sx; json.dump(J, open(ROOT / "results" / "heft_res_convergence.json", "w"), indent=1)

# ---- 2026-11-17: the 256/Gpc arms with PHYSICAL widths (slurm/heft_resconv_arm_debug.sbatch). Every 256/Gpc row above was run with the FoG depth
# radius at 8 cells = 31 Mpc/h (the inverted 4 x 256 / N); these use 7.8125 Mpc/h. "gap closed" is against the OLD 256 base (radius 31 Mpc/h) ----
PV = [("radius 7.8 (only fix)", "_phys"), ("radius 7.8, D0 30", "_physd30"), ("radius 7.8, rs 1.243 (512's physical value)", "_physrs"),
      ("radius 7.8, D0 30, rs 1.243", "_physrsd30"), ("radius 7.8, D0 30, rs 1.243, + coll", "_physrsd30coll"),
      ("bimodal laplace (a 1.1, DP 70, WP 30)", "_physbm"), ("bimodal laplace + rs 1.243", "_physbmrs"),
      ("radius 7.8, D0 30, alpha 0.9", "_physd30a09"), ("radius 7.8, D0 30, alpha 1.2", "_physd30a12"), ("radius 7.8, D0 15", "_physd15"),
      ("radius 7.8, D0 30, rs 1.243, alpha 0.9", "_physrsd30a09"), ("radius 7.8, D0 30, rs 1.243, alpha 1.2", "_physrsd30a12"), ("bimodal laplace + rs 1.243 + coll", "_physbmrscoll")]
print(f"\nPHYSICAL widths, 256/Gpc, 4 steps | resid / resid(512/16) 0-.1 .1-.2 .2-.3 .3-.4 | r_det | gap closed vs the old (31 Mpc/h) base")
spx = {}
for name, tg in PV:
    f = D / f"conf_N128_np4{tg}.npz"
    if not f.exists():
        continue
    c = dict(np.load(f)); rr = bm(gal(c, 0.4, "res") / gal(REF, 0.4, "res")); rd = bm(gal_det(c, 128, "r")); closed = (gap - (rr - 1)) / gap
    spx[name] = dict(resid_ratio=rr.tolist(), r_det=rd.tolist(), gap_closed=closed.tolist(), r_mpc=float(c.get("r_mpc", np.nan)), heft_rs=float(c.get("heft_rs", np.nan)))
    g = lambda v: " ".join(f"{x:.3f}" for x in v)
    print(f"{name:44s} | {g(rr)} | {g(rd)} | {g(closed)}")
if spx:
    J = json.load(open(ROOT / "results" / "heft_res_convergence.json")); J["physical_widths_256"] = spx; json.dump(J, open(ROOT / "results" / "heft_res_convergence.json", "w"), indent=1)
