"""Can the per-epoch 2LPT FAR FIELD come from the IC's LPT potentials analytically (no deposit, no global solve)? (2026-10-23,
PM_CONVOLUTION_DESIGN.md Phase 2 / "Where B_k comes from".) Quijote fiducial 512^3 arrays, CPU backend.
  production PW_k : the L0 solve of the G_sigma*-smoothed DEPOSITED 2LPT density at epoch k (long_range_l0_potential_periodic)
  analytic        : phi_E(x) = phi_L(x) - Psi(x) . grad phi_L(x), phi_L = D phi_1 + (E - D^2) phi_2, Psi = D psi_1 + E psi_2,
                    phi_i from psi_i spectrally (psi = -grad phi), smoothed by G_sigma* (spectral), sampled on the coarse grid
                    (+ a second-order shift variant). Compared as coarse-grid FORCES (4th-order gradient), per |k| band.
    JAX_PLATFORMS=cpu python lpt_far_field_analytic_check.py   -> results/lpt_far_field_analytic_check.json
"""
import json, os, sys
from pathlib import Path
import numpy as onp
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyppm.lightcone import chunk_hmc_mosaic as M
from hyppm import forcesplit
from hyppm.paint_gather import scatter_multi_scan

RES, BOX = 512, 1000.0
DX = BOX / RES; F = 4; NC = RES // F; HC = F * DX
SIG = 1.8 * F * DX
O = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/fid512")
p1 = onp.load(O / "psi1_512.npy").astype(onp.float64); p2 = onp.load(O / "psi2_512.npy").astype(onp.float64)
meta = json.load(open(O / "prep.json"))["cosmology"]
from discodj import DiscoDJ
cosmo = DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=dict(Omega_c=meta["Omega_m"] - meta["Omega_b"], Omega_b=meta["Omega_b"], h=meta["h"],
                n_s=meta["n_s"], sigma8=meta["sigma_8"]), precision="double").with_timetables().cosmo
M.N_P = 12
sched = M.schedule(cosmo, 12)
a_tab = onp.geomspace(M.A_INI, 1.0, 4000); D_tab = onp.asarray([float(cosmo.Dplus(a)) for a in a_tab])
src = []
for n_ in range(12):
    Ds = float(sched["all_D"][n_] + sched["ddrift1"][n_])
    src.append((Ds, float(forcesplit.growth_E(cosmo, float(onp.interp(Ds, D_tab, a_tab))))))
k1 = 2 * onp.pi * onp.fft.fftfreq(RES, DX); kz = 2 * onp.pi * onp.fft.rfftfreq(RES, DX)
KX, KY, KZ = onp.meshgrid(k1, k1, kz, indexing="ij"); K2 = KX ** 2 + KY ** 2 + KZ ** 2; K2[0, 0, 0] = 1.0
def phi_of(psi):        # psi = -grad phi  ->  phi_hat = i k . psi_hat / k^2
    s = sum(1j * kk * onp.fft.rfftn(psi[..., a]) for a, kk in enumerate((KX, KY, KZ)))
    s = s / K2; s[0, 0, 0] = 0.0
    return s
ph1, ph2 = phi_of(p1), phi_of(p2)
Gs = onp.exp(-0.5 * K2 * SIG ** 2)
def coarse(fh):          # smoothed field, sampled at every F-th node (band-limited by G_sigma*: sigma* / HC = 1.8)
    return onp.fft.irfftn(fh, s=(RES,) * 3)[::F, ::F, ::F]
def grad_c(fh):
    return [onp.fft.irfftn(1j * kk * fh, s=(RES,) * 3)[::F, ::F, ::F] for kk in (KX, KY, KZ)]
q = (onp.stack(onp.meshgrid(*[onp.arange(RES) * DX] * 3, indexing="ij"), -1)).reshape(-1, 3)
kc = 2 * onp.pi * onp.fft.fftfreq(NC, HC); kcz = 2 * onp.pi * onp.fft.rfftfreq(NC, HC)
Kc = onp.sqrt(kc[:, None, None] ** 2 + kc[None, :, None] ** 2 + kcz[None, None, :] ** 2)
bands = [0.006, 0.02, 0.05, 0.1, 0.2, 0.4]
def g4(u):
    return onp.stack([(onp.roll(u, 2, a) - 8 * onp.roll(u, 1, a) + 8 * onp.roll(u, -1, a) - onp.roll(u, -2, a)) / (12 * HC) for a in range(3)])
def bandcmp(fa, fb):
    out = []
    A = [onp.fft.rfftn(x) for x in fa]; Bq = [onp.fft.rfftn(x) for x in fb]
    for lo, hi in zip(bands[:-1], bands[1:]):
        m = (Kc >= lo) & (Kc < hi)
        num = sum((abs(a - b) ** 2)[m].sum() for a, b in zip(A, Bq)); den = sum((abs(b) ** 2)[m].sum() for b in Bq)
        out.append(float(onp.sqrt(num / den)))
    return out
rec = {}
lrp = jax.jit(lambda d: M.lr.long_range_l0_potential_periodic(d, DX, F=F, alpha=1.8, order=5, n_v=2, n_dc=2))
for k in (0, 11):
    D, E = src[k]
    for SH in (0.0, 0.5):
        x = onp.mod(q + D * p1.reshape(-1, 3) + E * p2.reshape(-1, 3) + SH * DX, BOX)
        d = onp.asarray(scatter_multi_scan(jnp.asarray(x), jnp.ones((x.shape[0], 1)), RES, BOX, 2 ** 22, 3)[0]).reshape((RES,) * 3) - 1.0
        Z0 = onp.ones_like(K2); Z0[0, 0, 0] = 0.0; PWs = coarse(-onp.fft.rfftn(d) * Gs / K2 * Z0)
        PWp = onp.asarray(lrp(jnp.asarray(d)))
        phv = (D * ph1 + (E - D * D) * ph2) * Gs
        Psi_ = [onp.fft.irfftn(onp.fft.rfftn(D * p1[..., a] + E * p2[..., a]) * Gs, s=(RES,) * 3)[::F, ::F, ::F] for a in range(3)]
        gv = grad_c(phv)
        an = coarse(phv) - sum(Psi_[a] * gv[a] for a in range(3))
        print(f"epoch {k} shift {SH} dx: production L0 vs spectral(deposit) {['%.1e' % v for v in bandcmp(g4(PWp), g4(PWs))]}; "
              f"analytic(shifted) vs spectral(deposit) {['%.1e' % v for v in bandcmp(g4(an), g4(PWs))]}; "
              f"analytic(unshifted) vs spectral {['%.1e' % v for v in bandcmp(g4(coarse(phv)), g4(PWs))]}", flush=True)
    continue
    PW = PWp
    out_v = {}
    for vname, c2 in (("E-D2", E - D * D), ("E", E), ("-E", -E), ("D2/2+E", E + 0.5 * D * D)):
        phv = (D * ph1 + c2 * ph2) * Gs
        out_v[vname] = phv
    phL = (D * ph1 + (E - D * D) * ph2) * Gs
    Psi = [onp.fft.irfftn(onp.fft.rfftn(D * p1[..., a] + E * p2[..., a]) * Gs, s=(RES,) * 3)[::F, ::F, ::F] for a in range(3)]
    gL = grad_c(phL)
    an1 = coarse(phL) - sum(Psi[a] * gL[a] for a in range(3))
    an0 = coarse(phL)
    fP, f1, f0 = g4(PW), g4(an1), g4(an0)
    e1, e0 = bandcmp(f1, fP), bandcmp(f0, fP)
    for vname, phv in out_v.items():
        ev = bandcmp(g4(coarse(phv) - sum(Psi[a] * grad_c(phv)[a] for a in range(3))), fP)
        print(f"   variant c2 = {vname}: shifted {['%.1e' % v for v in ev]}; unshifted {['%.1e' % v for v in bandcmp(g4(coarse(phv)), fP)]}", flush=True)
    rec[f"epoch{k}_D{D:.3f}"] = dict(analytic_shift1=e1, analytic_noshift=e0, bands=bands)
    print(f"epoch {k} (D {D:.3f}): force |F_an - F_PW| / |F_PW| per band {bands}: shifted {['%.1e' % v for v in e1]}; unshifted {['%.1e' % v for v in e0]}", flush=True)
json.dump(rec, open(Path(__file__).resolve().parents[1] / "results" / "lpt_far_field_analytic_check.json", "w"), indent=1)
