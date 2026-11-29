"""Our forward model at MATCHED ICs on Quijote latin_hypercube_HR (2026-10-22): 1024^3 particles in 1 Gpc/h, dx = 0.977 Mpc/h --
the sCOLA paper's particle spacing (Aubin+ 2026) -- each sim with its OWN cosmology, against the sim's own z = 0 Gadget-III snapshot.
Forward only. The sim's own phases: psi_1 on the lattice from the IC particles (2LPTic "dummy glass" 64^3 grid tiled 16x; IDs decode to
(tile, in-tile) lattice indices), unit growth by the sim's D(z = 127); delta_L = i k . psi_1 (spectral, Nyquist planes zeroed;
CLAUDE.md: a finite-difference divergence carries sinc(k dx)); psi_2 from delta_L by fft_2lpt (aliased S2: no 3/2 zero-padding at
1024^3). Absolute check (CLAUDE.md READ FIRST): sigma_8 of the field vs the band-limited integral of the sim's own CAMB P(k)
(ICs/Pk_mm_z=0.000.txt) and vs Cosmo_params.dat.

The forward: the production chunk dynamics at this spacing -- a 4 x 4 x 4 mosaic of C = 256 + B chunks on the periodic box, the OPEN
tile with an 8-cell 2LPT ghost layer (chunk_hmc_mosaic.make_chunk G, 2026-10-22), 12 BullFrog steps uniform in D from 2LPT at a = 0.1,
CIC, the GLOBAL periodic long range (the L0 solve of the smoothed 2LPT density at the 12 source epochs; the chunk-local solve differs
from it by ~1e-4 and is gated separately); the chunks four at a time over the node's GPUs (jax.pmap). Final core-owned positions ->
CIC on the 1024^3 analysis grid, deconvolved -- the SAME analysis as the truth; k-resolved P / P_truth - 1 and 1 - r over the whole box.

    python quijote_hr_matched_forward.py prep    SIM      (CPU backend: JAX_PLATFORMS=cpu)  -> OUT/SIM/{psi1,psi2,dL}_1024.npy
    python quijote_hr_matched_forward.py truth   SIM      (GPU)                              -> OUT/SIM/delta_true_1024.npy
    python quijote_hr_matched_forward.py run     SIM [B]  (GPU, 4 devices)                   -> OUT/SIM/delta_model_1024.npy
    python quijote_hr_matched_forward.py compare SIM      (CPU)                              -> results/quijote_hr_matched_SIM.json
DEFAULT (since 2026-10-23, user): QH_LRSRC=convf -- the convolution-shaped step (evolved long range by the open multilevel far field +
the per-epoch 2LPT reference B_k, multilevel short range, one deposit, one 3-channel gather, uniform background subtracted before the far
convolution), 1x mesh only; its gradient is validated in convf_grad_c512.py (PM_CONVOLUTION_DESIGN.md). QH_LRSRC=lpt for production.
Env: QH_DIR (the sims), QH_OUT (outputs), QH_G (ghost layer, 8), QH_B (buffer, 24), QH_NDEV (4), QH_NP (steps, 12), QH_AINI (2LPT start,
0.1), QH_MF (short-range mesh factor, 1), QH_FL (long-range restriction, 4), QH_RES (1024; 512 = the production spacing on the Quijote
fiducial 512^3 arrays, sim dir fid512 -- run/compare only), QH_LRSRC: lpt = the production 2LPT-density long range; evolved = sourced
by the evolved density per step, step-synchronous over the chunks (the plain-PM sourcing, a diagnostic); local = the chunk-local
Dirichlet window (lptbc geometry) with the chunk's own EVOLVED density as the source inside its window, 2LPT beyond and on the shell
(the sCOLA-like scheme in our split, no exchange, no synchronisation -- the one that matched the global evolved source to every
digit; QH_LOCAL_CORR=0 turns the evolved source off = a geometry gate); nosplit = no Gaussian split, the whole force from a Dirichlet
Poisson multigrid solve on the chunk's open force mesh with the 2LPT potential on the shell (QH_NS_NV / QH_NS_NDC cycles, 4 + 4).
Records are tagged b{B}_g{G}[_mf{MF}][f{FL}][_np{NP}][_a{AINI}][_evsrc|_local|_local0|_nosplit[_nv{NV}]]. Results and verdicts:
GRAVITY_SPLIT_RESULTS.md, the 2026-10-22/23 sections from "Matched-IC forward vs Gadget-III".
QH_PP=1 (P3M-in-halos, P3M_HALO_CORRECTION_DESIGN.md secs 10-11): QH_PP_KERNEL=pallas = the fused stencil kernel (hyppm/gravity/pp_pallas.py),
QH_PP_LIST=1 = the Eulerian cell list, all pairs within r_cut (hyppm/gravity/pp_list.py; QH_PP_CELL = cell in dx, default r_cut);
QH_PP_W / EPS / M / K / RCUT / GATE / DLO / DHI as in the QH_PP block of run().
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

MODE, SIM = sys.argv[1], sys.argv[2]
# QH_PRESET (2026-11-20): named configurations; each sets defaults only (an explicit variable still wins).
#   pp16 -- the P3M-in-halos option that restores the FoF halo mass function (P3M_HALO_CORRECTION_DESIGN.md sec 13.1): 1x mesh, 16 BullFrog
#           steps uniform in D from a = 0.1, the all-pairs correction on EVERY particle (no window), eps 0.2 Mpc/h, r_cut 2 dx, one evaluation
#           per step, from step 1 (list kernel hyppm/gravity/pp_list.py). Quijote fid512 z = 0: haloes within 3% of the truth 1e13-1e15,
#           P -2.9% / 1 - r 2.05e-3 at k 0.3-0.5; 5.5 s per C = 256 chunk forward.
QH_PRESETS = {"pp16a05": dict(QH_MF="1", QH_NP="16", QH_AINI="0.05", QH_PP="1", QH_PP_LIST="1", QH_PP_GATE="none", QH_PP_EPS="0.29296875",
                                QH_PP_RCUT="2.0", QH_PP_K="0", QH_PP_M="1"),     # P3M sec 13.11 / 14.9: pp16 from a = 0.05, eps 0.15 dx (Mpc/h at the 512 tier)
              "pp24a05": dict(QH_MF="1", QH_NP="24", QH_AINI="0.05", QH_PP="1", QH_PP_LIST="1", QH_PP_GATE="none", QH_PP_EPS="0.29296875",
                                QH_PP_RCUT="2.0", QH_PP_K="0", QH_PP_M="1"),
              "pp16": dict(QH_MF="1", QH_NP="16", QH_AINI="0.1", QH_PP="1", QH_PP_LIST="1", QH_PP_GATE="none", QH_PP_EPS="0.2",
                           QH_PP_RCUT="2.0", QH_PP_K="0", QH_PP_M="1")}
if os.environ.get("QH_PRESET"):
    for _k, _v in QH_PRESETS[os.environ["QH_PRESET"]].items():
        os.environ.setdefault(_k, _v)
B_ARG = int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get("QH_B", 24))
REPO = Path(__file__).resolve().parents[1]
SIMD = Path(os.environ.get("QH_DIR", "/pscratch/sd/c/cjacobus/Quijote/latin_hypercube_HR")) / SIM
OUT = Path(os.environ.get("QH_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched")) / SIM
OUT.mkdir(parents=True, exist_ok=True)
RES, BOX = int(os.environ.get("QH_RES", 1024)), float(os.environ.get("QH_BOX", 1000.0))   # QH_RES=512: the production spacing (Quijote fiducial 512^3, sim dir fid512); QH_BOX (2026-11-04): 2000 for the AbacusSummit base box (sim dir abacus2g)
DX = BOX / RES
Z_IC = 127.0
A_IC = 1.0 / (1.0 + Z_IC)
TILE, NTILE = 64, 16                                       # 2LPTic: dummy_glass_dmonly_64 tiled 16x
C, G = int(os.environ.get("QH_C", 256)), int(os.environ.get("QH_G", 8))
NC = RES // C
assert RES % C == 0 and (RES == 1024 or MODE in ("run", "compare", "lpt")), "prep / truth stages are written for the 1024^3 latin_hypercube_HR sims"
NDEV = int(os.environ.get("QH_NDEV", 4))
BANDS = [b for b in (0.0063, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0) if b < onp.pi / DX] + [onp.pi / DX]


def tag(B, MF=None):
    MF = int(os.environ.get("QH_MF", 1)) if MF is None else MF
    FL = int(os.environ.get("QH_FL", 4))
    NPt = int(os.environ.get("QH_NP", 12))
    src = os.environ.get("QH_LRSRC", "convf")                # lpt = the production 2LPT-density long range; evolved = the evolved density
    aini = os.environ.get("QH_AINI")
    return (f"b{B}_g{G}" + (f"_r{RES}" if SIM != "fid512" and RES != 1024 else "") + (f"_mf{MF}" if MF > 1 else "") + (f"f{FL}" if FL != 4 else "") + (f"_np{NPt}" if NPt != 12 else "")
            + (f"_a{aini}" if aini else "")
            + ("_evsrc" if src == "evolved" else "") + ("_local" + ("0" if os.environ.get("QH_LOCAL_CORR", "1") == "0" else "")
                                                        if src == "local" else "")
            + (("_nosplit" + (f"_nv{os.environ['QH_NS_NV']}" if os.environ.get("QH_NS_NV") else "")) if src == "nosplit" else "")
            + ("_conv" if src == "conv" else "") + ("_convf" if src == "convf" else "") + ("_ml" if os.environ.get("QH_NEAR", "") == "ml" else "")
            + (f"_c{C}" if C != 256 else "") + (f"_soft{os.environ['SR_SOFT']}pw" if os.environ.get("SR_SOFT") else "") + (("_dt" + os.environ["SR_DTAPER"].replace(":", "")) if os.environ.get("SR_DTAPER") else "") + os.environ.get("QH_TAGX", "") + ("_rs2" if os.environ.get("QH_RS") == "2step" else "")
            + (f"_rlo{os.environ['QH_SR_RLO']}" if os.environ.get("QH_SR_RLO") else "")
            + ("_srpal" if os.environ.get("HYPPM_SR_PALLAS") == "1" else "")
            + (f"_pyr{os.environ['QH_PYR']}" + ("nc" if os.environ.get("QH_PYR_COMP", "1") != "1" else "") + ("x" if os.environ.get("QH_PYR_PALLAS", "1") != "1" else "") + ("s" if os.environ.get("QH_PYR_MERGE", "1") == "0" else "") + ("f" if (os.environ.get("QH_PYR_FINESRC", "0") == "1" and os.environ.get("QH_PYR_MERGE", "1") == "1") else "") if os.environ.get("QH_PYR") else "")
            + (f"_lp{os.environ['QH_LPORD']}" if os.environ.get("QH_LPORD", "3") != "3" else "")
            + (f"_sw{os.environ['QH_MFSW']}" if os.environ.get("QH_MFSW") else "")
            + (("_amr" + os.environ["QH_AMR"].replace(":", "-") + ("d4" if os.environ.get("QH_AMR_DIRECT", "0") == "1" else "")
                + ("live" if os.environ.get("QH_AMR_LIVE", "0") == "1" else "") + ("sym" if os.environ.get("QH_AMR_SYM", "0") == "1" else "") + (f"t{os.environ['QH_AMR_TAPER']}" if os.environ.get("QH_AMR_TAPER") else "") + (f"bl{os.environ['QH_AMR_BL']}" if os.environ.get("QH_AMR_BL") else ""))
               if os.environ.get("QH_AMR") else "")
            + (f"_z{float(os.environ['QH_ZEND']):g}" if os.environ.get("QH_ZEND") else "")          # QH_ZEND: end the dynamics at z_e, compare to the z_e truth
            + ("_dpm" if os.environ.get("QH_PHYS", "legacy") == "diffpm" else "")
            + (f"_sched{os.environ['CH_SCHED'].replace(':', '-')}" if os.environ.get("CH_SCHED") else "")
            + ((f"_pgdl{os.environ['QH_PGDL']}a{os.environ.get('QH_PGDL_A', 0.015)}k{os.environ.get('QH_PGDL_K', 6)}") if os.environ.get("QH_PGDL") else "")
            + (("_ppk" if os.environ.get("QH_PP_KERNEL") == "pallas" else "") if os.environ.get("QH_PP") else "")
            + (("_pplist" + (f"c{os.environ['QH_PP_CELL']}" if os.environ.get("QH_PP_CELL") else "")) if os.environ.get("QH_PP_LIST") == "1" else "")
            + (("_p3m" if os.environ.get("QH_PP_P3M") == "1" else "") + (f"_tree{os.environ['QH_PP_TREE'].replace(':', 'j')}" if os.environ.get("QH_PP_TREE") else "") + (f"_pp{os.environ.get('QH_PP_GATE', 's3')}{('c' + os.environ.get('QH_PP_CLO', '100') + '-' + os.environ.get('QH_PP_CHI', '300')) if os.environ.get('QH_PP_GATE') == 'cap' else ''}{os.environ.get('QH_PP_DLO', '') + '-' + os.environ.get('QH_PP_DHI', '') if os.environ.get('QH_PP_DLO') else ''}w{os.environ.get('QH_PP_W', 3)}e{os.environ.get('QH_PP_EPS', 0.3)}"
                f"m{os.environ.get('QH_PP_M', 1)}k{os.environ.get('QH_PP_K', 6)}r{os.environ.get('QH_PP_RCUT', 2.0)}") if os.environ.get("QH_PP") else ""))


def cosmo_params():
    om, ob, h, ns, s8 = [float(v) for v in open(SIMD / "Cosmo_params.dat").read().split()[:5]]
    return dict(Omega_m=om, Omega_b=ob, h=h, n_s=ns, sigma_8=s8)


def build_cosmo(P):
    if os.environ.get("QH_PHYS", "legacy") == "diffpm":
        # 2026-11-18 (user: "For our upgraded forward model ..."): the DiffPM cosmology object for the SIM's own parameters (growth tables to
        # 1e-11; driver.bullfrog_schedule dispatches on it -> DiffPM's own BullFrog coefficients), as hyppm.physics "diffpm" gives the
        # mosaic. Opt-in here (QH_PHYS, default legacy) so the harness's existing records keep their meaning; records tagged _dpm.
        import jax
        jax.config.update("jax_enable_x64", True)
        sys.path.insert(0, str(REPO))                     # the diffpm package lives at the repository root
        import diffpm
        return diffpm.Cosmology(diffpm.CosmoParams(h=P["h"], Omega_m=P["Omega_m"], Omega_b=P["Omega_b"], n_s=P["n_s"], sigma8=P["sigma_8"]))
    from discodj import DiscoDJ
    import jax
    jax.config.update("jax_enable_x64", True)
    kw = dict(Omega_c=P["Omega_m"] - P["Omega_b"], Omega_b=P["Omega_b"], h=P["h"], n_s=P["n_s"], sigma8=P["sigma_8"])
    return DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=kw, precision="double").with_timetables().cosmo


def read_particles(files, what=("Coordinates",), ids=True):
    """all particles of a Gadget HDF5 snapshot (blosc-compressed: hdf5plugin), Mpc/h; in file order."""
    import hdf5plugin  # noqa: F401  (registers the blosc filter)
    import h5py
    out = {k: [] for k in what}
    if ids:
        out["ids"] = []
    for f in files:
        with h5py.File(f, "r") as h:
            for k in what:
                v = h["PartType1/" + k][:]
                out[k].append(v / 1000.0 if k == "Coordinates" else v)
            if ids:
                out["ids"].append(h["PartType1/ParticleIDs"][:].astype(onp.int64))
    return {k: onp.concatenate(v) for k, v in out.items()}


def lattice_index(ids):
    """2LPTic glass-tile IDs -> flat lattice index (X * RES + Y) * RES + Z (verified: 0.08 Mpc/h rms displacement at z = 127)."""
    idx = ids - 1
    t, w = idx // TILE ** 3, idx % TILE ** 3
    X = (t // (NTILE * NTILE)) * TILE + w // (TILE * TILE)
    Y = ((t // NTILE) % NTILE) * TILE + (w // TILE) % TILE
    Z = (t % NTILE) * TILE + w % TILE
    return (X * RES + Y) * RES + Z


def kgrid():
    k1 = 2 * onp.pi * onp.fft.fftfreq(RES, DX)
    kz = 2 * onp.pi * onp.fft.rfftfreq(RES, DX)
    return k1[:, None, None], k1[None, :, None], kz[None, None, :]


def sigma8_check(dk, pk_tab):
    """sigma_8 of the field's rfft dk vs the band-limited integral of the sim's own P(k) on this grid."""
    kx, ky, kz = kgrid()
    K = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    wH = onp.full(K.shape, 2.0, onp.float32); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    x8 = K * 8.0
    W8 = onp.where(x8 > 1e-8, 3 * (onp.sin(x8) - x8 * onp.cos(x8)) / onp.where(x8 > 1e-8, x8, 1) ** 3, 1.0).astype(onp.float32)
    N = RES ** 3
    Pk = onp.where(K > 0, onp.interp(onp.where(K > 0, K, 1.0), pk_tab[0], pk_tab[1]), 0.0).astype(onp.float32)
    s8_exp = float(onp.sqrt((wH * Pk * W8 ** 2).sum(dtype=onp.float64) / (N * DX ** 3)))
    s8 = float(onp.sqrt((wH * (abs(dk) ** 2).astype(onp.float32) * W8 ** 2).sum(dtype=onp.float64)) / N)
    return s8, s8_exp


# ------------------------------------------------------------------------------------------------ prep (CPU)
def prep():
    import jax
    import jax.numpy as jnp
    from hyppm import forcesplit
    from hyppm.ic.local_2lpt import fft_2lpt
    P = cosmo_params()
    cosmo = build_cosmo(P)
    D1 = float(forcesplit.growth_D(cosmo, A_IC))
    print(f"[prep {SIM}] cosmology {P}; D(z=127) = {D1:.6f}", flush=True)
    t = time.time()
    if (OUT / f"psi1_{RES}.npy").exists():                     # resume (the IC read + lattice placement is ~20 min)
        psi1 = onp.load(OUT / f"psi1_{RES}.npy")
        print(f"[prep] psi_1 loaded from {OUT / f'psi1_{RES}.npy'}", flush=True)
    else:
        ic = read_particles(sorted(glob.glob(str(SIMD / "ICs" / "ics.*.hdf5"))))
        li = lattice_index(ic["ids"])
        assert len(onp.unique(li)) == RES ** 3, "ID -> lattice mapping is not a bijection"
        pos = onp.empty((RES ** 3, 3), onp.float32)
        pos[li] = ic["Coordinates"]
        del ic, li
        i = onp.arange(RES, dtype=onp.float32) * DX
        psi = pos.reshape(RES, RES, RES, 3)
        for a, sl in enumerate(((slice(None), None, None), (None, slice(None), None), (None, None, slice(None)))):
            psi[..., a] -= i[sl]
        psi = (psi + BOX / 2) % BOX - BOX / 2               # minimum-image displacement at z = 127
        print(f"[prep] IC read + lattice: {time.time() - t:.0f} s; displacement rms {psi.std(axis=(0, 1, 2))} Mpc/h, "
              f"mean {psi.mean(axis=(0, 1, 2))}", flush=True)
        psi1 = (psi / D1).astype(onp.float32)                # unit growth (the 2LPT part at z = 127 is 3/7 D1 ~ 0.3%: Zel'dovich read)
        del psi, pos
        onp.save(OUT / f"psi1_{RES}.npy", psi1)
    # delta_L = i k . psi_1, spectral; Nyquist planes zeroed
    kx, ky, kz = kgrid()
    nyq = onp.pi / DX
    dk = onp.zeros((RES, RES, RES // 2 + 1), onp.complex64)
    for a, ka in enumerate((kx, ky, kz)):
        dk -= (1j * onp.where(onp.abs(ka) >= nyq * (1 - 1e-9), 0.0, ka)).astype(onp.complex64) * onp.fft.rfftn(psi1[..., a]).astype(onp.complex64)
    dL = onp.fft.irfftn(dk, s=(RES,) * 3).astype(onp.float32)
    # the sim's CAMB table is in 2LPTic's units (InputSpectrum_UnitLength_in_cm = 1 Mpc): k in 1/Mpc, P in Mpc^3 -> h/Mpc, (Mpc/h)^3
    pk_tab = onp.loadtxt(SIMD / "ICs" / "Pk_mm_z=0.000.txt").T
    pk_tab = onp.stack([pk_tab[0] / P["h"], pk_tab[1] * P["h"] ** 3])
    s8, s8_exp = sigma8_check(dk, pk_tab)
    del dk
    rec = dict(sim=SIM, cosmology=P, D_ic=D1, std_dL=float(dL.std()), sigma8_field=s8, sigma8_expected_bandlimited=s8_exp,
               ratio_to_bandlimited_camb=s8 / s8_exp, sigma8_param=P["sigma_8"], ratio_to_param=s8 / P["sigma_8"])
    print(f"[prep] ABSOLUTE: sigma_8(field) {s8:.4f} vs the sim's sigma_8 {P['sigma_8']} (ratio {s8 / P['sigma_8']:.4f}) and vs the "
          f"band-limited CAMB integral {s8_exp:.4f} (ratio {s8 / s8_exp:.4f}); std(delta_L) {dL.std():.4f}", flush=True)
    assert 0.97 < s8 / P["sigma_8"] < 1.03, "linear field miscalibrated against the sim's own sigma_8"
    onp.save(OUT / f"dL_{RES}.npy", dL)
    t = time.time()
    _, p2 = fft_2lpt(jnp.asarray(dL), BOX, aliased=True)    # psi_2_ex (bare), float32 on the CPU backend
    p2 = onp.asarray(p2, onp.float32)
    del _
    print(f"[prep] psi_2 (aliased fft_2lpt, CPU): {time.time() - t:.0f} s; rms {p2.std(axis=(0, 1, 2))}", flush=True)
    onp.save(OUT / f"psi2_{RES}.npy", p2)
    json.dump(rec, open(OUT / "prep.json", "w"), indent=1)


# ------------------------------------------------------------------------------------------------ deposit + deconvolution (GPU)
def analysis_delta(pos):
    """CIC counts of the 1024^3 particles on the 1024^3 grid (16 batches on the GPU), minus 1, then the CIC window divided out --
    the same analysis for the truth and the model."""
    import jax
    import jax.numpy as jnp
    from hyppm.paint_gather import scatter_multi_scan
    n = pos.shape[0]
    cnt = jnp.zeros((RES,) * 3, jnp.float32)
    bs = n // 16
    dep = jax.jit(lambda c, p: c + scatter_multi_scan(p, jnp.ones((p.shape[0], 1), jnp.float32), RES, BOX, 2 ** 21, 2)[0])   # (C, res, res, res)[0]
    for lo in range(0, n, bs):
        cnt = dep(cnt, jnp.asarray(onp.mod(pos[lo:lo + bs], BOX), jnp.float32))
    # On the GPU in float32 (2026-10-30): the host float64 version peaked at 60 GB at 1024^3 and was OOM-killed under a 57 GB job limit
    # (the psi memmaps' mapped file pages count too; run() drops them before calling this). Device: delta + rfftn + W + irfftn ~ 15 GB.
    # The roundoff (~1e-6 relative per mode) is far below the 1 - r values quoted (>= 1e-7 in the lowest shell).
    delta = cnt * jnp.float32(RES ** 3 / n) - jnp.float32(1.0)
    del cnt
    kx, ky, kz = kgrid()
    sinc = lambda x: onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))
    W = jnp.asarray((sinc(kx * DX / 2) * sinc(ky * DX / 2) * sinc(kz * DX / 2)).astype(onp.float32) ** 2)
    fd = jnp.fft.rfftn(delta) / W
    del delta, W
    return onp.asarray(jnp.fft.irfftn(fd, s=(RES,) * 3, axes=(0, 1, 2)).astype(jnp.float32))


def evolved_check(d, name):
    d = d.astype(onp.float64)
    s = d.std()
    rec = dict(sigma=float(s), skew=float(((d - d.mean()) ** 3).mean() / s ** 3), max=float(d.max()), frac_gt_10=float((d > 10).mean()))
    print(f"[{name}] evolved field: sigma {rec['sigma']:.3f} skew {rec['skew']:+.1f} max {rec['max']:.0f} frac(delta > 10) {rec['frac_gt_10']:.4f}", flush=True)
    return rec


def truth():
    t = time.time()
    sn = read_particles(sorted(glob.glob(str(SIMD / "snapdir_004" / "snap_004.*.hdf5"))), ids=False)
    pos = sn["Coordinates"]
    print(f"[truth {SIM}] z = 0 snapshot: {pos.shape[0]} particles read in {time.time() - t:.0f} s", flush=True)
    d = analysis_delta(pos)
    onp.save(OUT / f"delta_true_{RES}.npy", d)
    json.dump(dict(sim=SIM, n=int(pos.shape[0]), evolved=evolved_check(d, "truth")), open(OUT / "truth.json", "w"), indent=1)


SNAPDIR_Z = {3.0: "000", 2.0: "001", 1.0: "002", 0.5: "003", 0.0: "004"}      # Quijote's five snapshots


def truthz():
    """2026-11-18: the sim's snapshot at z = QH_ZEND (0 if unset) on this RES's analysis grid -> OUT/delta_true_{RES}[_z{z}].npy (the same
    deposit + window removal as truth(); RES must be the sim's native 1024 for an HR sim: coarser tiers compare against its exact
    Fourier truncation, made by the figure script, never a coarser deposit)."""
    z = float(os.environ.get("QH_ZEND", 0.0))
    sd = SNAPDIR_Z[z]
    files = sorted(glob.glob(str(SIMD / f"snapdir_{sd}" / f"snap_{sd}.*.hdf5")))
    import hdf5plugin  # noqa: F401
    import h5py
    with h5py.File(files[0], "r") as h:
        zh = float(h["Header"].attrs["Redshift"])
    assert abs(zh - z) < 1e-3, (z, zh)
    t = time.time()
    pos = read_particles(files, ids=False)["Coordinates"]
    print(f"[truthz {SIM}] snapdir_{sd} (header z = {zh:.4f}): {pos.shape[0]} particles read in {time.time() - t:.0f} s", flush=True)
    d = analysis_delta(pos)
    del pos
    zsuf = f"_z{z:g}" if z > 0 else ""
    onp.save(OUT / f"delta_true_{RES}{zsuf}.npy", d)
    json.dump(dict(sim=SIM, z=zh, evolved=evolved_check(d, f"truth z = {z:g}")), open(OUT / f"truth{zsuf}.json", "w"), indent=1)


def lpt():
    """2026-11-18: the pure 2LPT field at z = QH_ZEND (0 if unset) from this RES's own psi_1 / psi_2 -- driver.initial_state, the SAME
    start the forward model takes at a = 0.1 -- at a = 1 / (1 + z), on the lattice q = i dx, deposited by analysis_delta ->
    OUT/delta_lpt_{RES}[_z{z}][_dpm].npy (the dashed reference of the T(k) / r(k) figures)."""
    import jax
    import jax.numpy as jnp
    from hyppm import driver
    jax.config.update("jax_enable_x64", True)
    z = float(os.environ.get("QH_ZEND", 0.0))
    cosmo = build_cosmo(cosmo_params())
    a = 1.0 / (1.0 + z)
    psi1 = onp.load(OUT / f"psi1_{RES}.npy", mmap_mode="r")
    psi2 = onp.load(OUT / f"psi2_{RES}.npy", mmap_mode="r")
    pos = onp.empty((RES ** 3, 3), onp.float32)
    ax = onp.arange(RES) * DX
    step = max(1, RES // 8)
    for x0 in range(0, RES, step):                                     # x-slabs: bounded host / device memory at 1024^3
        q = onp.stack(onp.meshgrid(ax[x0:x0 + step], ax, ax, indexing="ij"), -1).reshape(-1, 3)
        p1 = onp.asarray(psi1[x0:x0 + step], onp.float64).reshape(-1, 3)
        p2 = onp.asarray(psi2[x0:x0 + step], onp.float64).reshape(-1, 3)
        x, _ = driver.initial_state(cosmo, jnp.asarray(q), jnp.asarray(p1), jnp.asarray(p2), a)
        pos[x0 * RES * RES:(x0 + step) * RES * RES] = onp.mod(onp.asarray(x), BOX)
    del psi1, psi2
    d = analysis_delta(pos)
    del pos
    zsuf = (f"_z{z:g}" if z > 0 else "") + ("_dpm" if os.environ.get("QH_PHYS", "legacy") == "diffpm" else "")
    onp.save(OUT / f"delta_lpt_{RES}{zsuf}.npy", d)
    print(f"[lpt {SIM}] 2LPT at z = {z:g} (a = {a:.4f}) -> delta_lpt_{RES}{zsuf}.npy", evolved_check(d, "2LPT"), flush=True)


# ------------------------------------------------------------------------------------------------ the forward (GPU)
def run():
    import jax
    import jax.numpy as jnp
    from hyppm import forcesplit
    from hyppm.lightcone import chunk_hmc_mosaic as M
    from hyppm.lightcone.lightcone_hmc_mosaic import FC, HCW, HF4
    jax.config.update("jax_enable_x64", True)
    B = B_ARG
    P = cosmo_params()
    cosmo = build_cosmo(P)
    M.DX = DX                                               # read at call time by make_chunk and the long range
    M.N_P = int(os.environ.get("QH_NP", 12))                # the production dynamics: 12 steps (LH_NP) from 2LPT at a = 0.1
    M.A_INI = float(os.environ.get("QH_AINI", M.A_INI))     # QH_AINI: the 2LPT start (production 0.1; sCOLA starts at 0.05)
    from hyppm.lightcone import chunk_hmc_mosaic as CHM      # schedule() reads chunk_hmc_mosaic's A_INI / A_END
    CHM.A_INI = M.A_INI
    if os.environ.get("QH_ZEND"):                            # QH_ZEND=z: stop the dynamics at a = 1 / (1 + z) (a lightcone chunk's last crossing)
        M.A_END = CHM.A_END = 1.0 / (1.0 + float(os.environ["QH_ZEND"]))
        print(f"[run] end epoch a = {M.A_END:.4f} (z = {float(os.environ['QH_ZEND']):g})", flush=True)
    NP, A_INI = M.N_P, M.A_INI
    sched = M.schedule(cosmo, NP)
    a_tab = onp.geomspace(A_INI, M.A_END, 4000)
    D_tab = onp.asarray([float(cosmo.Dplus(a)) for a in a_tab])
    src = []
    for n_ in range(NP):
        Ds = float(sched["all_D"][n_] + sched["ddrift1"][n_])
        src.append((Ds, float(forcesplit.growth_E(cosmo, float(onp.interp(Ds, D_tab, a_tab))))))
    MF = int(os.environ.get("QH_MF", 1))                   # short-range force mesh at DX / MF (2 = sCOLA's N_pm = 2 N_p)
    # QH_FL: the long range's restriction factor from the lattice mesh. 4 = the production split (sigma 1.8 * 4 * DX, whatever MF: the
    # chunk refits its short-range kernel at the same sigma). 2 with MF = 2 (the first 2x attempt) halves the split scale and was WORSE:
    # the long range then carries most of the force to k ~ 0.5, where its lattice-mesh CIC deposit window is not deconvolved.
    FCL = int(os.environ.get("QH_FL", 4))
    assert FCL == 4 or FCL == 4 // MF, (FCL, MF)
    if os.environ.get("QH_NEAR", "") == "ml":
        # PM_CONVOLUTION_DESIGN.md Phase 2: the short-range kernel's wide Gaussians on coarser levels (sg.make_open_multilevel;
        # gate_short_range_multilevel.py: force 1e-4 rms vs the all-fine kernel). Swapped in at trace time for every open-mesh call.
        _orig, _cache = M.sg.force_open_potential, {}

        def _ml_force(rho, sd):
            key = (rho.shape[0], id(sd))
            if key not in _cache:
                _cache[key] = M.sg.make_open_multilevel(sd, rho.shape[0])
                print(f"[run] NEAR multilevel on the {rho.shape[0]}^3 mesh: fine sigmas/h {[round(x, 1) for x in _cache[key][1]['fine_sigmas_h']]}, "
                      f"moved {[round(x, 1) for x in _cache[key][1]['moved_sigmas_h']]}", flush=True)
            return _cache[key][0](rho)
        M.sg.force_open_potential = _ml_force
    CH = M.make_chunk(C, B, cosmo, sched, src, G=G, MF=MF)
    R, L, Lp = CH["raw"], CH["L"], CH["Lp"]
    DT = M.DT
    devs = jax.local_devices()[:NDEV]
    print(f"[run {SIM}] dx {DX:.4f}; {NC}^3 chunks of C = {C} + {B}, {'OPEN tile, ' + str(G) + '-cell ghost layer' if G else 'periodic tile'} "
          f"(lattice mesh {Lp}^3, short-range mesh {CH['Lm']}^3 at dx/{MF} = {CH['DXM']:.4f}, split sigma {1.8 * FCL * DX:.2f} Mpc/h, "
          f"long range on a {RES // FCL}^3 coarse grid); {NP} steps from a = {A_INI}, CIC order {M.PM_ORDER}; {len(devs)} GPUs", flush=True)
    t0 = time.time()
    psi1 = onp.load(OUT / f"psi1_{RES}.npy", mmap_mode="r")
    psi2 = onp.load(OUT / f"psi2_{RES}.npy", mmap_mode="r")
    chunks = [(cx, cy, cz) for cx in range(NC) for cy in range(NC) for cz in range(NC)]
    # QH_SUB=lo:hi (2026-11-20, P3M sec 13.9 -- the SUB-VOLUME harness): run only the chunks with lo <= index < hi on every axis (a cube of
    # (hi - lo) C cells); every chunk still gets its full buffer + 2LPT ghosts from the global IC, and the long range comes from QH_PW_FILE
    # (a global PW_k dumped by a coarser-lattice run, QH_DUMP_PW), so no global staging at this lattice is needed. Positions are saved
    # for the sub-cube only (QH_SAVE_POS: ((hi - lo) C)^3 x 3, origin lo C cells); no density / compare products.
    SUB = tuple(int(v) for v in os.environ["QH_SUB"].split(":")) if os.environ.get("QH_SUB") else None
    all_chunks = list(chunks)
    if SUB:
        chunks = [c for c in chunks if all(SUB[0] <= c[a_] < SUB[1] for a_ in range(3))]
        print(f"[run] SUB-VOLUME: chunks {SUB[0]}..{SUB[1] - 1} per axis = {len(chunks)} chunks, the cube "
              f"[{SUB[0] * C * DX:.1f}, {SUB[1] * C * DX:.1f})^3 Mpc/h", flush=True)
    groups = [chunks[i:i + NDEV] for i in range(0, len(chunks), NDEV)]
    # QH_SUB_SRC=full (2026-11-22, halo-profile crops): with QH_SUB, deposit the 2LPT long-range source from EVERY chunk of the box (the
    # crop's long range is then the whole box's, as without QH_SUB) while only the crop's chunks are evolved -- no QH_PW_FILE needed
    SRC_FULL = bool(SUB) and os.environ.get("QH_SUB_SRC", "") == "full"
    src_chunks = all_chunks if SRC_FULL else chunks
    src_groups = [src_chunks[i:i + NDEV] for i in range(0, len(src_chunks), NDEV)]

    def win(f, c, Lw, off):                                  # (RES, RES, RES, 3) -> (Lw^3, 3) at origin c*C - off
        ix = [(c[a] * C - off + onp.arange(Lw)) % RES for a in range(3)]
        return onp.ascontiguousarray(f[onp.ix_(*ix)].reshape(-1, 3))
    Q, OWN = jnp.asarray(CH["q_host"]), jnp.asarray(CH["own_host"])
    LRSRC = os.environ.get("QH_LRSRC", "convf")
    # ---- the long-range source: core-owned 2LPT deposits of every chunk at the NP source epochs -> global density per epoch.
    # Epoch-OUTER since 2026-10-23: the per-chunk L^3 psi windows are staged on the host once (64 x 2 x 0.34 GB) and re-sent to the
    # GPUs for every epoch; the first version kept every chunk's deposit at every epoch on the host (NP x 7.2 GB: 172 GB at 24 steps,
    # 344 GB at 48 -- the OOM kill of the 3x-mesh run while a 48-step run staged its deposits).
    # QH_LPORD (2026-10-23): the mass assignment of the 2LPT long-range SOURCE deposits (3 = TSC, the default and the mosaic's
    # LH_LP_ORDER; 2 = CIC, the order convf's own-window B_k subtraction uses)
    LPORD = int(os.environ.get("QH_LPORD", 3))
    lpt1 = jax.pmap(lambda p1, p2, q, own, de: M.scatter_multi_scan((q + de[0] * p1 + de[1] * p2).astype(DT), own.reshape(-1, 1), L, L * DX,
                                                                      min(L ** 3, 2 ** 21), LPORD)[0].reshape((L,) * 3),
                    in_axes=(0, 0, None, None, None), devices=devs, axis_name="gpu")
    NEED_SRC = LRSRC in ("lpt", "local", "nosplit", "conv", "convf")
    PW_FILE = os.environ.get("QH_PW_FILE", "")
    if PW_FILE:
        assert LRSRC == "convf", "QH_PW_FILE: convf only"
        NEED_SRC = False
    if NEED_SRC:
        PS1 = [onp.stack([win(psi1, c, L, B) for c in grp]) for grp in src_groups]      # host, (NDEV, L^3, 3) float32 per group
        PS2 = [onp.stack([win(psi2, c, L, B) for c in grp]) for grp in src_groups]
        print(f"[run] 2LPT lattice windows staged on the host ({len(chunks)} x 2 x {PS1[0][0].nbytes / 1e9:.2f} GB): {time.time() - t0:.0f} s", flush=True)
    widx = [tuple(jnp.asarray((c[a] * C - B + onp.arange(L)) % RES, jnp.int32) for a in range(3)) for c in chunks]
    widx_src = widx if not SRC_FULL else [tuple(jnp.asarray((c[a] * C - B + onp.arange(L)) % RES, jnp.int32) for a in range(3)) for c in src_chunks]
    add = jax.jit(lambda dev, v, ix, iy, iz: dev.at[ix[:, None, None], iy[None, :, None], iz[None, None, :]].add(v))
    dev0 = jax.devices()[0]
    # ---- the global periodic L0 potential per epoch (coarse (RES / FCL)^3), the production operator at this split
    # SR_SOFT (2026-11-20, P3M sec 13.8): the soft split smooths EVERY channel by r_s, so the 2LPT reference PW_k must be smoothed too:
    # sigma = 1.8 FCL DX -> sqrt(sigma^2 + (r_s DX / MF)^2). Before this, PW_k kept the unsoftened split while the short range, the far field
    # (soft_widths) and the pair table were softened: the 2LPT mass saw an inconsistent split (the +0.6 / +1.4% low-k power of sec 13).
    _rs = float(os.environ.get("SR_SOFT", "0") or 0)
    _alpha_pw = float(onp.sqrt(1.8 ** 2 + (_rs / (MF * FCL)) ** 2))
    phi = jax.jit(lambda d: M.lr.long_range_l0_potential_periodic(d, DX, F=FCL, alpha=_alpha_pw, order=5, n_v=2, n_dc=2))
    # QH_LRSRC=local keeps the smoothed, restricted coarse SOURCE per epoch too (the chunk-local solve's interior source)
    src_coarse = jax.jit(lambda d: M.lr.restrict_lagrange(M.lr.gaussian_fine(d, 1.8 * FCL * DX, DX), FCL, 5))
    solve_c = jax.jit(lambda r: M.lr.solve_periodic(r, FCL * DX, 2, 2))
    # QH_LRSRC=nosplit also keeps the UNSMOOTHED coarse potential per epoch: the Dirichlet boundary values of the fine-mesh solve
    # (small-scale boundary errors decay harmonically over the 32-cell ghost + buffer; the smoothed one would lack the mid scales)
    pot_raw = jax.jit(lambda d: M.lr.solve_periodic(M.lr.restrict_lagrange(d, FCL, 5), FCL * DX, 2, 2))
    DUMP_PW = os.environ.get("QH_DUMP_PW", "")
    if DUMP_PW:
        # QH_DUMP_PW=path (P3M sec 13.9): the global PW_k of THIS lattice's 2LPT on the coarse grid of a lattice TWICE as fine (same split
        # sigma 1.8 x 4 x DX / 2 = 1.8 x 2 x DX, restriction F = FCL / 2), for that lattice's QH_SUB run; the run exits after writing it
        assert FCL == 4 and LRSRC == "convf"
        phi = jax.jit(lambda d: M.lr.long_range_l0_potential_periodic(d, DX, F=FCL // 2, alpha=1.8 * _alpha_pw / 1.8, order=5, n_v=2, n_dc=2))
    PW, RC, PWU = [], [], []
    t_dep = 0.0
    for k in (range(NP) if NEED_SRC else []):
        t2 = time.time()
        dev = jnp.zeros((RES,) * 3, DT)
        de = jnp.asarray(src[k], DT)
        for gi, grp in enumerate(src_groups):
            d = lpt1(jax.device_put_sharded(list(PS1[gi]), devs[:len(grp)]), jax.device_put_sharded(list(PS2[gi]), devs[:len(grp)]), Q, OWN, de)
            for i in range(len(grp)):
                dev = add(dev, jax.device_put(d[i], dev0), *widx_src[gi * NDEV + i])
        t_dep += time.time() - t2
        if LRSRC == "local":
            rc = src_coarse(dev - 1.0)
            RC.append(onp.asarray(rc)); PW.append(onp.asarray(solve_c(rc)))
        elif LRSRC == "nosplit":
            PWU.append(onp.asarray(pot_raw(dev - 1.0))); PW.append(onp.asarray(phi(dev - 1.0)))
        else:
            PW.append(onp.asarray(phi(dev - 1.0)))
        del dev
    if DUMP_PW:
        onp.save(DUMP_PW, onp.stack(PW))
        json.dump(dict(sim=SIM, res=RES, n_p=NP, a_ini=A_INI, a_end=float(M.A_END), src=src, shape=list(onp.stack(PW).shape)),
                  open(DUMP_PW.replace(".npy", ".json"), "w"), indent=1)
        print(f"[run] dumped PW_k {onp.stack(PW).shape} for the 2x-finer lattice to {DUMP_PW}", flush=True)
        sys.exit(0)
    if PW_FILE:
        PW = onp.load(PW_FILE, mmap_mode="r")
        meta = json.load(open(PW_FILE.replace(".npy", ".json")))
        assert PW.shape[0] == NP and tuple(PW.shape[1:]) == (RES // FCL,) * 3, (PW.shape, NP, RES // FCL)
        assert meta["n_p"] == NP and abs(meta["a_ini"] - A_INI) < 1e-12 and abs(meta["a_end"] - float(M.A_END)) < 1e-9, meta
        assert onp.allclose(onp.asarray(meta["src"]), onp.asarray(src), rtol=1e-10), "PW epochs differ"
        print(f"[run] PW_k loaded from {PW_FILE} ({meta['res']}^3 lattice 2LPT; epochs checked)", flush=True)
    if NEED_SRC:
        PW = onp.stack(PW)                                                                       # (NP, RES/FCL, ...)
        RC = onp.stack(RC) if RC else None
        PWU = onp.stack(PWU) if PWU else None
        del PS1, PS2
        print(f"[run] 2LPT source deposits ({NP} epochs, epoch-outer): {t_dep:.0f} s; long-range potentials ({RES // FCL}^3 x {NP}): "
              f"{time.time() - t0:.0f} s since start", flush=True)
    # ---- per-chunk dynamics: the open tile's step with the long-range force window from the coarse potential
    nwin = Lp // FCL + 2 * HCW
    s0 = FCL * HCW - HF4
    CONSTS = jnp.asarray(R["consts"], DT)

    def fwin(w):
        fine = M.lr.prolong_lagrange(w, FCL, 5)[s0:s0 + Lp + 2 * HF4, s0:s0 + Lp + 2 * HF4, s0:s0 + Lp + 2 * HF4]
        return (-M.lr.grad4_fine(fine, DX)[:, HF4:-HF4, HF4:-HF4, HF4:-HF4]).astype(DT)

    def chunk_fwd(p1w, p2w, pw, q):
        (p1, p1g), (p2, p2g) = R["psi_split"](p1w), R["psi_split"](p2w)
        x, pi = M.driver.initial_state(cosmo, q, p1, p2, A_INI)
        x, pi = x.astype(DT), pi.astype(DT)

        def body(carry, xs):
            x, pi = carry
            c, w, k = xs
            return R["step"](x, pi, fwin(w), (c[0], c[1], c[2], c[3]), R["ghost_pos"](p1g, p2g, k)), None
        (x, pi), _ = jax.lax.scan(body, (x, pi), (CONSTS, pw, jnp.arange(NP, dtype=jnp.int32)))
        return x
    fwd = jax.pmap(chunk_fwd, in_axes=(0, 0, 0, None), devices=devs, axis_name="gpu")
    cshape = (RES // FCL,) * 3
    if LRSRC == "conv":
        # ---- QH_LRSRC=conv (PM_CONVOLUTION_DESIGN.md, Phase 1): the long range = the per-epoch production 2LPT potential PW_k (the LPT
        # "boundary condition" entering as a FIELD) + the far-field of the chunk's own (evolved - 2LPT) deposit as an OPEN multilevel
        # Gaussian-sum convolution (hyppm.gravity.split.multilevel_conv; free space, no Dirichlet solve, no image charges). Same
        # short range, same force window and prolongation as production. With the evolved particles on their 2LPT positions the
        # correction is identically zero, i.e. the production force.
        from hyppm.gravity.split import multilevel_conv as MLC
        NF = FCL * nwin                                        # padded fine mesh: Lp + 2 FCL HCW cells, coarse node i at fine FCL i
        assert NF == Lp + 2 * FCL * HCW, (NF, Lp)
        SIG_A = 2.0 * DX                                       # fine anti-alias smoothing before the F = 4 restriction
        sig_star = 1.8 * FCL * DX
        s0c = float(onp.sqrt(sig_star ** 2 - SIG_A ** 2))
        Sg, Wg = MLC.tail_gaussians(s0c, float(os.environ.get("QH_CONV_SMAX", 1.0)) * nwin * FCL * DX)
        far_apply, far_info = MLC.make(nwin, FCL * DX, Sg, Wg)
        OFFV = jnp.asarray((G + FCL * HCW) * DX, DT)
        SRC_C = jnp.asarray(src, DT)
        chs_c = min(2 * L ** 3, 2 ** 21)
        print(f"[run] CONV long range: PW_k + open multilevel far field of (evolved - 2LPT) on the {nwin}^3 coarse window: "
              f"{far_info['n_gauss']} Gaussians on {far_info['levels']} levels {far_info['per_level']} (sizes {far_info['sizes']}); "
              f"anti-alias {SIG_A:.2f} Mpc/h on the {NF}^3 padded fine mesh", flush=True)

        def far_corr(x_mid, p1, p2, q, k):
            de = SRC_C[k]
            xl = (q + de[0] * p1 + de[1] * p2).astype(DT)
            pos = jnp.concatenate([x_mid + OFFV, xl + OFFV])
            ins = jnp.all((pos >= 0.0) & (pos < NF * DX), axis=-1)
            w = jnp.concatenate([jnp.ones(x_mid.shape[0], DT), -jnp.ones(xl.shape[0], DT)]) * ins.astype(DT)
            pos = jnp.where(ins[:, None], pos, 0.5 * NF * DX)
            d = M.scatter_multi_scan(pos, w[:, None], NF, NF * DX, chs_c, 2)[0].reshape((NF,) * 3)
            r = M.lr.restrict_lagrange(M.lr.gaussian_fine(d, SIG_A, DX), FCL, 5)
            return far_apply(r).astype(DT)

        def chunk_fwd_conv(p1w, p2w, pws, q):
            (p1, p1g), (p2, p2g) = R["psi_split"](p1w), R["psi_split"](p2w)
            x, pi = M.driver.initial_state(cosmo, q, p1, p2, A_INI)
            x, pi = x.astype(DT), pi.astype(DT)

            def body(carry, xs):
                x, pi = carry
                c, w, k = xs
                wk = w + far_corr(x + c[0] * pi, p1, p2, q, k)
                return R["step"](x, pi, fwin(wk), (c[0], c[1], c[2], c[3]), R["ghost_pos"](p1g, p2g, k)), None
            (x, pi), _ = jax.lax.scan(body, (x, pi), (CONSTS, pws, jnp.arange(NP, dtype=jnp.int32)))
            return x
        KSW = int(os.environ.get("QH_MFSW", 0))
        if KSW:
            # QH_MFSW=K: the first K steps on the 1x short-range mesh (MF = 1), the rest on this run's MF mesh -- the fine mesh only
            # where small-scale structure forms. Same lattice, ghosts, long range; only the short-range mesh changes.
            assert MF > 1 and 0 < KSW < NP, (MF, KSW, NP)
            R1 = M.make_chunk(C, B, cosmo, sched, src, G=G, MF=1)["raw"]
            print(f"[run] mesh switch: steps 1-{KSW} on the 1x mesh, {KSW + 1}-{NP} on the {MF}x mesh", flush=True)

            def chunk_fwd_conv(p1w, p2w, pws, q):
                (p1, p1g), (p2, p2g) = R["psi_split"](p1w), R["psi_split"](p2w)
                x, pi = M.driver.initial_state(cosmo, q, p1, p2, A_INI)
                x, pi = x.astype(DT), pi.astype(DT)

                def mk(RR):
                    def body(carry, xs):
                        x, pi = carry
                        c, w, k = xs
                        wk = w + far_corr(x + c[0] * pi, p1, p2, q, k)
                        return RR["step"](x, pi, fwin(wk), (c[0], c[1], c[2], c[3]), RR["ghost_pos"](p1g, p2g, k)), None
                    return body
                ks = jnp.arange(NP, dtype=jnp.int32)
                (x, pi), _ = jax.lax.scan(mk(R1), (x, pi), (CONSTS[:KSW], pws[:KSW], ks[:KSW]))
                (x, pi), _ = jax.lax.scan(mk(R), (x, pi), (CONSTS[KSW:], pws[KSW:], ks[KSW:]))
                return x
        fwd_conv = jax.pmap(chunk_fwd_conv, in_axes=(0, 0, 0, None), devices=devs, axis_name="gpu")
    if LRSRC == "convf":
        # ---- QH_LRSRC=convf (2026-10-23): the conv long range + multilevel short range, restructured for time and memory.
        #  * ONE deposit per step, on the padded NF = Lp + 2 FCL HCW mesh (evolved inside NF + ghosts): its Lp crop is the short-range
        #    source (exactly production's Lp deposit up to the CIC wrap at the mesh faces), the whole of it the long-range source.
        #  * The 2LPT reference is per EPOCH: B_k = PW_k - far(RS(deposit of the lattice's 2LPT positions + ghosts)) precomputed once per
        #    forward (NP x nwin^3); per step w_k = B_k + far(RS(m)). Ghosts cancel; escapers beyond Lp are in the long-range source.
        #  * Forces gathered one component at a time (no 3-component mesh force alive).
        from hyppm.gravity.split import multilevel_conv as MLC
        # MF = 2 (2026-11-04, user: "try this on the 2x force mesh"): the per-epoch B_k long range as at 1x; the short range on the
        # fine Lm = 2 Lp mesh from its own deposit. QH_PYR unset: the current multilevel short range (make_open_multilevel) gathered
        # on the fine mesh + the long range gathered on the lattice mesh (two gathers). QH_PYR=s_r: the pyramid short range
        # (hyppm/gravity/split/pyramid_sr.py, cascade + transfer compensation) with the long-range potential merged in at level 1
        # (= the lattice mesh): one fine potential, one fine derivative, one fine gather.
        PYR = os.environ.get("QH_PYR", "")
        assert MF in (1, 2) or (MF == 4 and not PYR), "convf: 1x or 2x mesh (4x: the plain multilevel short range, a reference for QH_AMR)"
        assert not PYR or MF == 2, "QH_PYR needs QH_MF=2"
        NF = FCL * nwin
        PADF = FCL * HCW
        assert NF == Lp + 2 * PADF, (NF, Lp)
        SIG_A = 2.0 * DX
        s0c = float(onp.sqrt((1.8 * FCL * DX) ** 2 - SIG_A ** 2))
        Sg, Wg = MLC.tail_gaussians(s0c, nwin * FCL * DX)
        Sg = M.sg.soft_widths(Sg, DX / MF)                         # SR_SOFT: the long range smoothed like the short range
        far_apply, far_info = MLC.make(nwin, FCL * DX, Sg, Wg)
        sd_sr, _ = M.sg.fit_kernel_potential(1.8 * MF, DX / MF)
        Lm_f, BOXL_ = Lp * MF, Lp * DX
        _, sr_info = M.sg.make_open_multilevel(sd_sr, Lm_f, s_ratio_lo=float(os.environ.get("QH_SR_RLO", 2.5)))
        sr_pot, sr_der = sr_info["potential"], sr_info["deriv"]
        if PYR:
            from hyppm.gravity.split import pyramid_sr as PYM
            PYR_PAL = os.environ.get("QH_PYR_PALLAS", "1") == "1"         # forward only (no autodiff rule through the Pallas passes)
            pyr_pot, pyr_info = PYM.make(sd_sr, Lm_f, s_r=float(PYR), comp=os.environ.get("QH_PYR_COMP", "1") == "1",
                                         pallas_fine=PYR_PAL, n_levels_max=int(os.environ.get("QH_PYR_LEVELS", 2)))
            assert pyr_info["halos"][1] == FCL * HCW, (pyr_info["halos"], FCL * HCW)     # level 1 = the lattice mesh = prolong(w)'s NF^3
            # QH_PYR_FAST=1 (default, 2026-11-04): pyramid_sr.make_fast -- masked same-size Pallas passes (no padded copies), the cascade's
            # last pass dual (state + accumulated potential), the derivative read at an offset; the hand-coded adjoint rides along
            PYR_FAST = PYR_PAL and os.environ.get("QH_PYR_FAST", "1") == "1"
            if PYR_FAST:
                pyr_force, _ = PYM.make_fast(sd_sr, Lm_f, s_r=float(PYR), comp=os.environ.get("QH_PYR_COMP", "1") == "1",
                                             n_levels_max=int(os.environ.get("QH_PYR_LEVELS", 2)))
            print(f"[run] PYRAMID short range s_r {PYR}: levels {pyr_info['per_level']} (sizes {pyr_info['sizes']}, fine taps "
                  f"{pyr_info['fine_taps']}, compensation {pyr_info['comp']}, Pallas fine passes {pyr_info['pallas_fine']}); long range merged at level 1, one fine gather", flush=True)
        GDL, GDF, BOXL, BOXF = G * DX, (G + PADF) * DX, Lp * DX, NF * DX
        SRC_F = jnp.asarray(src, DT)
        chs_f = 2 ** 21
        S0W = FCL * HCW - HF4
        print(f"[run] CONVF: one deposit on the {NF}^3 padded mesh per step; short range multilevel on its {Lp}^3 crop "
              f"(fine sigmas/h {[round(v, 1) for v in sr_info['fine_sigmas_h']]}, moved {[round(v, 1) for v in sr_info['moved_sigmas_h']]}); "
              f"long range B_k + far(RS(m)), far = {far_info['n_gauss']} Gaussians on {far_info['levels']} levels of the {nwin}^3 window", flush=True)

        def dep_nf(xl_frame, gpos_lp):
            xm = xl_frame + GDF
            ins = jnp.all((xm >= 0.0) & (xm < BOXF), axis=-1)
            gp = gpos_lp + PADF * DX
            pos = jnp.concatenate([jnp.where(ins[:, None], xm, 0.5 * BOXF), gp])
            w = jnp.concatenate([ins.astype(DT), jnp.ones(gp.shape[0], DT)])[:, None]
            return M.scatter_multi_scan(pos, w, NF, BOXF, chs_f, M.PM_ORDER)[0].reshape((NF,) * 3)

        def RS(m):
            # the FIXED uniform background (1 on the lattice + ghost cells) comes off first: it cancels between the evolved term and
            # B_k in exact arithmetic, but in float32 its far field dwarfs the difference and the scatter's summation-order noise
            # became force noise (found by the gradient test, PM_CONVOLUTION_DESIGN.md "Gradient")
            return RS_raw(m) - R0_BG

        def RS_raw(m):
            if os.environ.get("QH_RS", "fine") == "2step":
                # restrict by 2 first (quintic, mass-weighted), anti-alias on the 2 dx grid (1 cell there), restrict by 2 again
                m2 = M.lr.restrict_lagrange(m, 2, 5)
                return M.lr.restrict_lagrange(M.lr.gaussian_fine(m2, SIG_A, 2 * DX), FCL // 2, 5)
            return M.lr.restrict_lagrange(M.lr.gaussian_fine(m, SIG_A, DX), FCL, 5)

        R0_BG = jax.jit(RS_raw)(jnp.zeros((NF,) * 3, DT).at[PADF:PADF + Lp, PADF:PADF + Lp, PADF:PADF + Lp].set(1.0))
        # QH_PYR_FINESRC=1 (opt-in, 2026-11-04; measured: no change in P, 1.6x slower per chunk -- the 704^3 smoothing + F = 8 restriction): the long-range SOURCE from the same fine deposit (padded fine
        # mesh MF NF, restricted by FCL MF) instead of a second, lattice-mesh deposit -- one deposit per step, and the long range's
        # deposit and gather are then the SAME fine CIC pair (deposit 1x / gather fine was a mismatched pair: a self-force, measured
        # as +0.12-0.18% in P at k < 0.1 on fid512). B_k uses the same pipeline.
        FINESRC = MF == 2 and bool(PYR) and os.environ.get("QH_PYR_MERGE", "1") == "1" and os.environ.get("QH_PYR_FINESRC", "0") == "1"
        NFf, PADFf = MF * NF, MF * PADF

        def dep_nf_f(xl_frame, gpos_lp):
            xm = xl_frame + GDF
            ins = jnp.all((xm >= 0.0) & (xm < BOXF), axis=-1)
            gp = gpos_lp + PADF * DX
            pos = jnp.concatenate([jnp.where(ins[:, None], xm, 0.5 * BOXF), gp])
            w = jnp.concatenate([ins.astype(DT), jnp.ones(gp.shape[0], DT)])[:, None]
            return M.scatter_multi_scan(pos, w, NFf, BOXF, chs_f, M.PM_ORDER)[0].reshape((NFf,) * 3) * float(MF ** 3)

        def RS_raw_f(m):
            return M.lr.restrict_lagrange(M.lr.gaussian_fine(m, SIG_A, DX / MF), FCL * MF, 5)
        if FINESRC:
            R0_BG_f = jax.jit(RS_raw_f)(jnp.zeros((NFf,) * 3, DT).at[PADFf:PADFf + Lm_f, PADFf:PADFf + Lm_f, PADFf:PADFf + Lm_f].set(1.0))
            print(f"[run] long-range source from the fine deposit ({NFf}^3 padded fine mesh, restricted by {FCL * MF}): one deposit per step", flush=True)

        def lr_src(xl_frame, gpos_lp):                         # the long-range source on the nwin^3 window, background off
            if FINESRC:
                return RS_raw_f(dep_nf_f(xl_frame, gpos_lp)) - R0_BG_f
            return RS(dep_nf(xl_frame, gpos_lp))

        def lr_comp(w, a):                                     # one component of -grad4 (prolong w) on the Lp mesh
            fine = M.lr.prolong_lagrange(w, FCL, 5)[S0W:S0W + Lp + 2 * HF4, S0W:S0W + Lp + 2 * HF4, S0W:S0W + Lp + 2 * HF4]
            c = (1.0 / 12, -8.0 / 12, 0.0, 8.0 / 12, -1.0 / 12)
            g = sum(cj * jnp.roll(fine, -(j - 2), a) for j, cj in enumerate(c) if cj != 0.0) / DX
            return (-g[HF4:-HF4, HF4:-HF4, HF4:-HF4]).astype(DT)

        def dep_fine(x_mid, gpos):
            xm = x_mid + G * DX
            ins = jnp.all((xm >= 0.0) & (xm < BOXL_), axis=-1)
            gin = jnp.all((gpos >= 0.0) & (gpos < BOXL_), axis=-1)
            pos = jnp.concatenate([jnp.where(ins[:, None], xm, 0.5 * BOXL_), jnp.where(gin[:, None], gpos, 0.5 * BOXL_)])
            w = jnp.concatenate([ins, gin]).astype(DT)[:, None]
            return M.scatter_multi_scan(pos, w, Lm_f, BOXL_, chs_f, M.PM_ORDER)[0].reshape((Lm_f,) * 3) * float(MF ** 3) - 1.0

        def acc_f2(x_mid, gpos, Bk):
            if FINESRC:
                mfull = dep_nf_f(x_mid, gpos)
                w = Bk + far_apply(RS_raw_f(mfull) - R0_BG_f).astype(DT)
                mf = mfull[PADFf:PADFf + Lm_f, PADFf:PADFf + Lm_f, PADFf:PADFf + Lm_f] - 1.0
                del mfull
            else:
                w = Bk + far_apply(RS(dep_nf(x_mid, gpos))).astype(DT)
                mf = dep_fine(x_mid, gpos)
            xm = x_mid + G * DX
            inside = jnp.all((xm >= 0.0) & (xm < BOXL_), axis=-1)
            pos = jnp.where(inside[:, None], xm, 0.5 * BOXL_)
            if PYR and os.environ.get("QH_PYR_MERGE", "1") == "0":
                # diagnostic: the pyramid short range alone on the fine mesh, the long range gathered on the lattice mesh as before
                FS = (pyr_force(mf, None) if PYR_FAST else PYM.force_from(pyr_pot(mf), sd_sr[1], pyr_info["out_halo"], pallas=PYR_PAL)).astype(DT)
                FLp = jnp.stack([lr_comp(w, a) for a in range(3)])
                return (M.gather_multi(FS, pos, Lm_f, BOXL_, chs_f, M.PM_ORDER) + M.gather_multi(FLp, pos, Lp, BOXL_, chs_f, M.PM_ORDER)) \
                    * inside[:, None].astype(DT)
            if PYR:
                if PYR_FAST:
                    F = pyr_force(mf, -M.lr.prolong_lagrange(w, FCL, 5)).astype(DT)
                else:
                    F = PYM.force_from(pyr_pot(mf, extra=-M.lr.prolong_lagrange(w, FCL, 5)), sd_sr[1], pyr_info["out_halo"], pallas=PYR_PAL).astype(DT)
                return M.gather_multi(F, pos, Lm_f, BOXL_, chs_f, M.PM_ORDER) * inside[:, None].astype(DT)
            u = sr_pot(mf)
            FS = jnp.stack([sr_der(u, a).astype(DT) for a in range(3)])
            FLp = jnp.stack([lr_comp(w, a) for a in range(3)])
            return (M.gather_multi(FS, pos, Lm_f, BOXL_, chs_f, M.PM_ORDER) + M.gather_multi(FLp, pos, Lp, BOXL_, chs_f, M.PM_ORDER)) \
                * inside[:, None].astype(DT)

        def acc_f(x_mid, gpos, Bk):
            if MF > 1:
                return acc_f2(x_mid, gpos, Bk)
            m = dep_nf(x_mid, gpos)
            u = sr_pot((m[PADF:PADF + Lp, PADF:PADF + Lp, PADF:PADF + Lp] - 1.0).astype(DT))
            w = Bk + far_apply(RS(m)).astype(DT)
            del m
            xm = x_mid + GDL
            inside = jnp.all((xm >= 0.0) & (xm < BOXL), axis=-1)
            pos = jnp.where(inside[:, None], xm, 0.5 * BOXL)
            if os.environ.get("QH_GATHER", "one") == "one":
                # short + long range summed on the Lp mesh, ONE 3-channel gather (profile: six 1-channel gathers were 44% of the step)
                F = jnp.stack([sr_der(u, a).astype(DT) + lr_comp(w, a) for a in range(3)])
                return M.gather_multi(F, pos, Lp, BOXL, chs_f, M.PM_ORDER) * inside[:, None].astype(DT)
            cols = []
            for a in range(3):
                fa = M.gather_multi(sr_der(u, a)[None].astype(DT), pos, Lp, BOXL, chs_f, M.PM_ORDER)[:, 0]
                fa = fa + M.gather_multi(lr_comp(w, a)[None], pos, Lp, BOXL, chs_f, M.PM_ORDER)[:, 0]
                cols.append(fa)
            return jnp.stack(cols, -1) * inside[:, None].astype(DT)

        # ---- QH_AMR (2026-11-10, user: "Try running end to end for real, using predefined mask, test P(k) r(k) vs 1x and 2x, also try the AMR
        # mask allowing up to 4x res"): an EMULATION of block-sparse Eulerian refinement in the real dynamics. The 1x convf force everywhere,
        # plus inside refined blocks the short-range correction to a finer mesh: F = F_1x + W_2 (SR_2x - SR_1x) [+ W_4 (SR_4x - SR_2x)], SR_r =
        # the multilevel short-range force of the r x mesh (the same long range in every term, so it cancels). The full fine forces are
        # computed everywhere and masked: accuracy only, not cost. The mask per step: 8^3-cell blocks of the Lp mesh ranked by sum n_cell^2 of
        # the chunk's particles at their 2LPT positions at the step's source epoch (PREDEFINED: a function of the ICs only;
        # QH_AMR_LIVE=1 ranks at the live x_mid instead, the control), the top fraction refined; block mask -> cells -> a separable
        # [1 2 3 2 1]/9 taper (2-cell ramps across block faces) -> CIC-gathered weight W_i in [0, 1].
        # QH_AMR=f2 (2x in the top f2 of blocks), f2:f4 (nested: 4x in the top f4 <= f2), QH_AMR_DIRECT=1 with one budget = straight to 4x.
        AMR = os.environ.get("QH_AMR", "")
        if AMR:
            assert MF == 1 and not PYR, "QH_AMR runs on the 1x base (QH_MF=1)"
            AMR_F = [float(v) for v in AMR.split(":")]
            AMR_R = [4] if os.environ.get("QH_AMR_DIRECT", "0") == "1" else [2, 4][:len(AMR_F)]
            assert len(AMR_R) == len(AMR_F) and all(a >= b for a, b in zip(AMR_F, AMR_F[1:])), (AMR_F, AMR_R)
            AMR_LIVE = os.environ.get("QH_AMR_LIVE", "0") == "1"
            ABL = int(os.environ.get("QH_AMR_BL", 8))
            assert Lp % ABL == 0, (Lp, ABL)
            nbk = Lp // ABL
            NBK = nbk ** 3
            AMR_N = [max(1, int(round(f * NBK))) for f in AMR_F]
            SRR = {}
            for r in sorted(set([1] + AMR_R)):
                sd_r, _ = M.sg.fit_kernel_potential(1.8 * r, DX / r)
                _, inf_r = M.sg.make_open_multilevel(sd_r, Lp * r, s_ratio_lo=float(os.environ.get("QH_SR_RLO", 2.5)))
                SRR[r] = (inf_r["potential"], inf_r["deriv"])
            print(f"[run] AMR EMULATION: {'live' if AMR_LIVE else 'PREDEFINED (2LPT)'} mask, {ABL}^3-cell blocks ({nbk}^3 per chunk), "
                  f"levels {AMR_R} in the top {AMR_F} of blocks ({AMR_N} blocks), taper 2 cells", flush=True)
            # QH_AMR_TAPER=n (default 3 = the original [1 2 3 2 1]/9): two box passes of width n, a ramp of n - 1 cells each side of a face
            ATAP = int(os.environ.get("QH_AMR_TAPER", 3))
            _tap = jnp.asarray(onp.convolve(onp.ones(ATAP), onp.ones(ATAP)) / ATAP ** 2, DT)
            TH = ATAP - 1
            AMR_DIAG = os.environ.get("QH_AMR_DIAG", "0") == "1"

            # QH_AMR_SYM=1 (momentum-conserving form): the correction's SOURCE is weighted by the same mask as its gather,
            # dF_i = W_i [SR_r(W rho - W) - SR_1(W rho - W)] -- each pair gets W_i W_j times the correction, antisymmetric in (i, j);
            # the gather-only form (default) gives a refined particle the fine force from an unrefined neighbour that feels the coarse one back
            AMR_SYM = os.environ.get("QH_AMR_SYM", "0") == "1"

            def sr_force_r(x_mid, gpos, r, wpar=None, wf=None):
                """the open short-range force of the r x mesh at the evolved particles (ghosts deposited), per component gathers.
                wpar (n + n_g,) / wf (Lp^3): the masked source (particle weights, background = the weight field linearly upsampled)."""
                xm = x_mid + GDL
                ins = jnp.all((xm >= 0.0) & (xm < BOXL), axis=-1)
                gin = jnp.all((gpos >= 0.0) & (gpos < BOXL), axis=-1)
                pos = jnp.concatenate([jnp.where(ins[:, None], xm, 0.5 * BOXL), jnp.where(gin[:, None], gpos, 0.5 * BOXL)])
                w = jnp.concatenate([ins, gin]).astype(DT)
                if wpar is not None:
                    w = w * wpar
                w = w[:, None]
                Lr = Lp * r
                m = M.scatter_multi_scan(pos, w, Lr, BOXL, chs_f, M.PM_ORDER)[0].reshape((Lr,) * 3) * float(r ** 3)
                if wpar is None:
                    m = m - 1.0
                else:
                    m = m - (wf if r == 1 else jax.image.resize(wf, (Lr,) * 3, "linear"))
                u = SRR[r][0](m.astype(DT))
                del m
                cols = [M.gather_multi(SRR[r][1](u, a)[None].astype(DT), pos[:x_mid.shape[0]], Lr, BOXL, chs_f, M.PM_ORDER)[:, 0] for a in range(3)]
                return jnp.stack(cols, -1) * ins[:, None].astype(DT)

            def amr_weights(xs_rank):
                """block score at the ranking positions -> one taper field (Lp^3) per level."""
                xm = xs_rank + GDL
                ins = jnp.all((xm >= 0.0) & (xm < BOXL), axis=-1)
                pos = jnp.where(ins[:, None], xm, 0.5 * BOXL)
                cnt = M.scatter_multi_scan(pos, ins.astype(DT)[:, None], Lp, BOXL, chs_f, M.PM_ORDER)[0].reshape((Lp,) * 3)
                sc_ = (cnt ** 2).reshape(nbk, ABL, nbk, ABL, nbk, ABL).sum((1, 3, 5)).reshape(-1)
                srt = jnp.sort(sc_)[::-1]
                out = []
                for nsel in AMR_N:
                    bm = (sc_ >= srt[nsel - 1]).astype(DT).reshape(nbk, nbk, nbk)
                    wf = jnp.repeat(jnp.repeat(jnp.repeat(bm, ABL, 0), ABL, 1), ABL, 2)
                    for a in range(3):
                        wf = sum(_tap[j] * jnp.roll(jnp.pad(wf, [(TH, TH) if b == a else (0, 0) for b in range(3)]), -(j - TH), a)
                                 for j in range(2 * TH + 1))[tuple(slice(TH, -TH) if b == a else slice(None) for b in range(3))]
                    out.append(wf)
                return out

            def acc_amr(x_mid, gpos, Bk, xs_rank):
                F = acc_f(x_mid, gpos, Bk)
                xm = x_mid + GDL
                ins = jnp.all((xm >= 0.0) & (xm < BOXL), axis=-1)
                pos = jnp.where(ins[:, None], xm, 0.5 * BOXL)
                wfs = amr_weights(jax.lax.stop_gradient(xs_rank))
                if AMR_SYM:
                    gin = jnp.all((gpos >= 0.0) & (gpos < BOXL), axis=-1)
                    gp = jnp.where(gin[:, None], gpos, 0.5 * BOXL)
                    for r, wf in zip(AMR_R, wfs):
                        assert r == 2 or len(AMR_R) == 1, "QH_AMR_SYM: one refinement level"
                        wpar = M.gather_multi(wf[None], jnp.concatenate([pos, gp]), Lp, BOXL, chs_f, M.PM_ORDER)[:, 0]
                        dF = sr_force_r(x_mid, gpos, r, wpar, wf) - sr_force_r(x_mid, gpos, 1, wpar, wf)
                        F = F + wpar[:x_mid.shape[0], None] * ins[:, None].astype(DT) * dF
                    return F
                prev = sr_force_r(x_mid, gpos, 1)
                for r, wf in zip(AMR_R, wfs):
                    cur = sr_force_r(x_mid, gpos, r)
                    W = M.gather_multi(wf[None], pos, Lp, BOXL, chs_f, M.PM_ORDER)[:, 0] * ins.astype(DT)
                    dF = W[:, None] * (cur - prev)
                    if AMR_DIAG:
                        # net momentum the correction injects (a momentum-conserving force sums to ~0 over all particles) vs its rms, and the
                        # same for the FULL correction (cur - prev unmasked) and for the full 1x force -- the symmetric operators' own floor
                        n_ = jnp.maximum(ins.sum(), 1).astype(jnp.float64)
                        nrm = lambda v: jnp.linalg.norm(jnp.sum(v.astype(jnp.float64), 0)) / (jnp.sqrt(jnp.sum(v.astype(jnp.float64) ** 2)) * jnp.sqrt(n_))
                        jax.debug.print("[amr-diag] r {r}: |sum dF_masked| / (rms sqrt N) {a:.3e}; unmasked {b:.3e}; F_1x {c:.3e}; "
                                        "rms dF_masked / rms F {d:.3e}; mean W {e:.3f}", r=r, a=nrm(dF), b=nrm((cur - prev) * ins[:, None]),
                                        c=nrm(F * ins[:, None]), d=jnp.sqrt(jnp.sum(dF ** 2) / jnp.sum(F ** 2)), e=W.sum() / n_)
                    F = F + dF
                    prev = cur
                return F

        # ---- QH_PP=1 (2026-10-30, documentation/P3M_HALO_CORRECTION_DESIGN.md, Phase 0 prototype): the sub-mesh pair correction
        # dA = w_i sum_s w_{i+s} Delta_F(r) r_hat on the chunk's lattice-ordered particles (Lagrangian stencil of half-width QH_PP_W),
        # Delta_F = F_exact,eps - F_PM_pair with F_PM_pair MEASURED on this operator (pp_phase0_pairforce.py), tapered to 0 at
        # QH_PP_RCUT dx; window w = s3(q) (QH_PP_GATE=s3) or 1 (none), held per step; softening QH_PP_EPS Mpc/h; applied in steps
        # QH_PP_K+1..NP only. QH_PP_M sub-steps per BullFrog step (even, or 1): the DRIFT is split, the correction kicked M times
        # with weights summing to beta_n, the mesh kick stays BullFrog's own; the first half's kicks are summed at the BullFrog
        # weight outside the alpha scaling, so M = 2 reproduces M = 1 exactly and dA = 0 reproduces production for any M.
        PP = int(os.environ.get("QH_PP", 0))
        if PP:
            from hyppm.gravity import pp as PPM
            PP_W, PP_M, PP_K = int(os.environ.get("QH_PP_W", 3)), int(os.environ.get("QH_PP_M", 1)), int(os.environ.get("QH_PP_K", 6))
            PP_EPS, PP_GATE = float(os.environ.get("QH_PP_EPS", 0.3)), os.environ.get("QH_PP_GATE", "s3")
            PP_RCUT = float(os.environ.get("QH_PP_RCUT", 2.0)) * DX
            assert PP_M == 1 or PP_M % 2 == 0, PP_M
            assert 0 <= PP_K < NP, (PP_K, NP)
            # the measured mesh pair force of THIS force mesh: the 2x mesh (QH_MF=2) has its own table (pp_phase0_pairforce.py PP_DX=dx/2
            # PP_ALPHA=3.6, 2026-11-19), and QH_PP_RCUT is then naturally ~1 dx (2 cells of the 2x mesh)
            _MFp = int(os.environ.get("QH_MF", 1))
            _tab = (f"pp_pairforce_dx{DX:.4f}.json" if _MFp == 1 else f"pp_pairforce_dx{DX / _MFp:.4f}_a{1.8 * _MFp:g}.json")
            if os.environ.get("SR_SOFT"):                         # the soft split's own measured mesh pair force (sec 13)
                _tab = _tab.replace(".json", f"_soft{os.environ['SR_SOFT']}.json")
            pp_r, pp_dF, pp_rc, _cal = PPM.load_table(REPO / "results" / _tab, PP_EPS, r_cut=PP_RCUT)
            OFFS = PPM.offsets_for_width(PP_W)
            print(f"[run] PP: w = {PP_W} ({len(OFFS)} offsets), eps {PP_EPS} Mpc/h ({PP_EPS / DX:.3f} dx), r_cut {pp_rc:.2f} Mpc/h, gate {PP_GATE}, "
                  f"M = {PP_M}, steps {PP_K + 1}..{NP}; Delta_F table {_cal['dx']:.4f} dx, Gm {_cal.get('gm_analytic', _cal['gm_effective']):.4f}", flush=True)

            PP_DLO, PP_DHI = float(os.environ.get("QH_PP_DLO", 3.0)), float(os.environ.get("QH_PP_DHI", 10.0))

            def pp_gate(x, q):
                if PP_GATE == "s3":
                    return PPM.s3_gate(x.reshape(L, L, L, 3), q.reshape(L, L, L, 3), DX).astype(DT)
                if PP_GATE == "none":
                    return jnp.ones((L, L, L), DT)
                if PP_GATE == "cap":
                    # 2026-11-20 (P3M sec 13.4): pairs everywhere EXCEPT the dense cores -- w = 1 - smoothstep(log(1 + delta), QH_PP_CLO -> QH_PP_CHI),
                    # delta the CIC density of the chunk's own particles on the Lp mesh (as "dens"); the cores are ~6% of the particles, ~30% of the pairs
                    xm = x + GDL
                    inside = jnp.all((xm >= 0.0) & (xm < BOXL), axis=-1)
                    pos = jnp.where(inside[:, None], xm, 0.5 * BOXL)
                    cnt = M.scatter_multi_scan(pos, inside.astype(DT)[:, None], Lp, BOXL, chs_f, M.PM_ORDER)[0].reshape((Lp,) * 3)
                    d = M.gather_multi(cnt[None], pos, Lp, BOXL, chs_f, M.PM_ORDER)[:, 0] - 1.0
                    cl, ch = float(os.environ.get("QH_PP_CLO", 100.0)), float(os.environ.get("QH_PP_CHI", 300.0))
                    return ((1.0 - PPM.density_window(d, cl, ch)) * inside.astype(DT)).reshape(L, L, L)
                if PP_GATE == "dens":
                    # the CIC density at the particle from the chunk's own evolved particles on the Lp mesh (no ghosts), smoothstep in
                    # log(1 + delta) from QH_PP_DLO (w = 0) to QH_PP_DHI (w = 1); particles off the mesh get w = 0
                    xm = x + GDL
                    inside = jnp.all((xm >= 0.0) & (xm < BOXL), axis=-1)
                    pos = jnp.where(inside[:, None], xm, 0.5 * BOXL)
                    cnt = M.scatter_multi_scan(pos, inside.astype(DT)[:, None], Lp, BOXL, chs_f, M.PM_ORDER)[0].reshape((Lp,) * 3)
                    d = M.gather_multi(cnt[None], pos, Lp, BOXL, chs_f, M.PM_ORDER)[:, 0] - 1.0
                    return (PPM.density_window(d, PP_DLO, PP_DHI) * inside.astype(DT)).reshape(L, L, L)
                raise ValueError(PP_GATE)

            PP_KERNEL = os.environ.get("QH_PP_KERNEL", "jax")          # 2026-11-02: pallas = the fused Triton stencil kernel (hyppm/gravity/pp_pallas.py)
            PP_LIST = os.environ.get("QH_PP_LIST", "0") == "1"           # 2026-11-02: the Eulerian cell list (ALL pairs within r_cut) in place of the stencil
            if PP_LIST:
                from hyppm.gravity import pp_list as PPL
                _pp_list = PPL.make_list_force(pp_r, pp_dF, pp_rc, box=float(BOXL),
                                               cell=float(os.environ.get("QH_PP_CELL", 0)) * DX or None)
                print(f"[run] PP list: cell {_pp_list.cell:.3f} Mpc/h ({_pp_list.cell / DX:.2f} dx), frame {float(BOXL):.1f} Mpc/h", flush=True)
                if os.environ.get("QH_PP_P3M") == "1":
                    # QH_PP_P3M=1 (2026-11-21, P3M sec 14): the production P3M module (C^1 Hermite table, rsqrt, x-only VJP) in place of pp_list
                    from hyppm.gravity import p3m as _P3M
                    _pp_list = _P3M.make_p3m(pp_r, pp_dF, pp_rc, box=float(BOXL))
                    print("[run] PP P3M: hyppm.gravity.p3m (Hermite table)", flush=True)
                if os.environ.get("QH_PP_TREE"):
                    # QH_PP_TREE=theta[:TJ] (2026-11-21, P3M sec 13.10): the tile-tree pair correction (monopoles of well-separated Morton tiles),
                    # forward only -- the TreePM-like experiment
                    _th, _tj = (os.environ["QH_PP_TREE"].split(":") + ["16"])[:2]
                    PPL.TT_J = int(_tj)
                    _pp_list = PPL.make_tree_force(pp_r, pp_dF, pp_rc, box=float(BOXL), theta=float(_th))
                    print(f"[run] PP TREE: theta {_th}, tiles ({PPL.TT_I}, {PPL.TT_J})", flush=True)

                def dA(x, wg):                                       # the mesh frame x + GDL in [0, BOXL): outside particles clamp to edge cells (w = 0 there)
                    return _pp_list(x + GDL, wg.reshape(-1))
            elif PP_KERNEL == "pallas":
                from hyppm.gravity import pp_pallas as PPK
                _pp_fused = PPK.make_stencil(OFFS, pp_r, pp_dF, pp_rc)

                def dA(x, wg):
                    return _pp_fused(x.reshape(L, L, L, 3), wg).reshape(-1, 3)
            else:
                def dA(x, wg):
                    return PPM.stencil_force(x.reshape(L, L, L, 3), wg, OFFS, pp_r, pp_dF).reshape(-1, 3)
        SAVE_STATE = os.environ.get("QH_SAVE_STATE", "")
        PGDL = os.environ.get("QH_PGDL", "") in ("x", "xv", "f")
        if PGDL:
            from hyppm.gravity import pgd as PGDM
            PGDL_MODE, PGDL_A, PGDL_K = os.environ["QH_PGDL"], float(os.environ.get("QH_PGDL_A", 0.015)), int(os.environ.get("QH_PGDL_K", 6))
            assert 0 <= PGDL_K < NP, (PGDL_K, NP)
            PGDL_STEP = PGDL_A / (NP - PGDL_K)
            SDP, _pginfo = PGDM.fit_kernel(DX, float(os.environ.get("QH_PGDL_KL", 0.35)), float(os.environ.get("QH_PGDL_KS", 1.6)))
            print(f"[run] PGD IN THE LOOP: mode {PGDL_MODE}, {'g' if PGDL_MODE == 'f' else 'total alpha'} {PGDL_A} "
                  f"({'per step ' + str(round(PGDL_STEP, 5)) if PGDL_MODE != 'f' else 'force coefficient'}), steps {PGDL_K + 1}..{NP}; "
                  f"kernel {_pginfo['n_terms']} Gaussians, band err {_pginfo['err_avg']:.1e}", flush=True)

        def chunk_fwd_convf(p1w, p2w, pws, q):
            (p1, p1g), (p2, p2g) = R["psi_split"](p1w), R["psi_split"](p2w)

            def bk(args):
                pw, k = args
                de = SRC_F[k]
                return pw - far_apply(lr_src((q + de[0] * p1 + de[1] * p2).astype(DT), R["ghost_pos"](p1g, p2g, k))).astype(DT)
            B = jax.lax.map(bk, (pws, jnp.arange(NP, dtype=jnp.int32)))
            x, pi = M.driver.initial_state(cosmo, q, p1, p2, A_INI)
            x, pi = x.astype(DT), pi.astype(DT)

            def body(carry, xs):
                x, pi = carry
                c, Bk, k = xs
                x_mid = x + c[0] * pi
                pi1 = c[2] * pi + c[3] * acc_f(x_mid, R["ghost_pos"](p1g, p2g, k), Bk)
                return (x_mid + c[1] * pi1, pi1), None

            def body_amr(carry, xs):
                x, pi = carry
                c, Bk, k = xs
                x_mid = x + c[0] * pi
                de = SRC_F[k]
                xs_rank = x_mid if AMR_LIVE else (q + de[0] * p1 + de[1] * p2).astype(DT)
                pi1 = c[2] * pi + c[3] * acc_amr(x_mid, R["ghost_pos"](p1g, p2g, k), Bk, xs_rank)
                return (x_mid + c[1] * pi1, pi1), None

            def body_pp(carry, xs):
                x, pi = carry
                c, Bk, k = xs
                gpos = R["ghost_pos"](p1g, p2g, k)
                wg = pp_gate(x, q)                                   # the window, from the step's starting state, held for the step
                if PP_M == 1:
                    x_mid = x + c[0] * pi
                    pi1 = c[2] * pi + c[3] * (acc_f(x_mid, gpos, Bk) + dA(x_mid, wg))
                    return (x_mid + c[1] * pi1, pi1), None
                h, b = PP_M // 2, c[3] / PP_M
                dpi = jnp.zeros_like(pi)
                for _m in range(h):                                  # first half: drift with the momentum so far, correction kick
                    x = x + (c[0] / h) * (pi + dpi)
                    dpi = dpi + b * dA(x, wg)
                pi = c[2] * pi + c[3] * acc_f(x, gpos, Bk) + dpi      # BullFrog's mesh kick at x_mid, the sub-kicks summed outside alpha
                for _m in range(h):                                  # second half: correction kick, drift
                    pi = pi + b * dA(x, wg)
                    x = x + (c[1] / h) * pi
                return (x, pi), None
            ks = jnp.arange(NP, dtype=jnp.int32)
            if PGDL:
                # QH_PGDL (2026-11-05, user: "use PGD in the loop, small alpha each step, positions and velocities"): S(x) =
                # grad[K * delta], K = O_l O_s / k^2 (hyppm/gravity/pgd.py, the production FFT-free operator), delta = the chunk's own
                # CIC deposit on its Lp^3 mesh (no ghosts: the open-edge error stays in the buffer). Steps PGDL_K+1..NP:
                #   x : x1 += a S(x1)                 (a = QH_PGDL_A / n_applied; K = NP - 1 = post-hoc PGD, the control)
                #   xv: x1 += a S(x1), pi1 += a S(x1) / (c0 + c1)   (the displacement carried on as a coherent velocity)
                #   f : pi1 = c2 pi + c3 (acc(x_mid) + g S(x_mid)), g = QH_PGDL_A   (a band-passed extra force; position via the drift)
                def pgd_S(xf):
                    xm = xf + GDL
                    ins = jnp.all((xm >= 0.0) & (xm < BOXL), axis=-1)
                    pos = jnp.where(ins[:, None], xm, 0.5 * BOXL)
                    rho = M.scatter_multi_scan(pos, ins.astype(DT)[:, None], Lp, BOXL, chs_f, M.PM_ORDER)[0].reshape((Lp,) * 3) - 1.0
                    F = PGDM.displacement_field_open(rho, SDP)
                    return M.gather_multi(F.astype(DT), pos, Lp, BOXL, chs_f, M.PM_ORDER) * ins[:, None].astype(DT)

                def body_pgdl(carry, xs):
                    x, pi = carry
                    c, Bk, k = xs
                    gpos = R["ghost_pos"](p1g, p2g, k)
                    x_mid = x + c[0] * pi
                    acc = acc_f(x_mid, gpos, Bk)
                    if PGDL_MODE == "f":
                        acc = acc + PGDL_A * pgd_S(x_mid)
                    pi1 = c[2] * pi + c[3] * acc
                    x1 = x_mid + c[1] * pi1
                    if PGDL_MODE in ("x", "xv"):
                        Sx = pgd_S(x1)
                        x1 = x1 + PGDL_STEP * Sx
                        if PGDL_MODE == "xv":
                            pi1 = pi1 + PGDL_STEP * Sx / (c[0] + c[1])
                    return (x1, pi1), None
                if PGDL_K > 0:
                    (x, pi), _ = jax.lax.scan(body, (x, pi), (CONSTS[:PGDL_K], B[:PGDL_K], ks[:PGDL_K]))
                (x, pi), _ = jax.lax.scan(body_pgdl, (x, pi), (CONSTS[PGDL_K:], B[PGDL_K:], ks[PGDL_K:]))
            elif PP and PP_K > 0:
                (x, pi), _ = jax.lax.scan(body, (x, pi), (CONSTS[:PP_K], B[:PP_K], ks[:PP_K]))
                (x, pi), _ = jax.lax.scan(body_pp, (x, pi), (CONSTS[PP_K:], B[PP_K:], ks[PP_K:]))
            elif AMR:
                (x, pi), _ = jax.lax.scan(body_amr, (x, pi), (CONSTS, B, ks))
            else:
                (x, pi), _ = jax.lax.scan(body_pp if PP else body, (x, pi), (CONSTS, B, ks))
            return jnp.concatenate([x, pi], axis=-1) if SAVE_STATE else x
        fwd_convf = jax.pmap(chunk_fwd_convf, in_axes=(0, 0, 0, None), devices=devs, axis_name="gpu")
    if LRSRC == "nosplit":
        # ---- QH_LRSRC=nosplit: NO Gaussian split -- the whole force from a Dirichlet Poisson solve (the production multigrid: 4th-order
        # L by defect correction over V-cycles, lpt_bc.local_potential) on the chunk's open force mesh (Lm = Lp MF, interior
        # n = Lm - 1 = q 2^j - 1), sourced by the evolved particles + the 2LPT ghost shell, with the 2LPT potential (the global solve
        # of the unsmoothed restricted 2LPT density, prolonged to the fine shell) on the J = 2 boundary shell: the sCOLA structure
        # (their DST solve with a 2nd-order PT boundary potential), with our multigrid in place of the DST. Force = -grad4 phi,
        # CIC deposit and gather as the production PM. No exchange, no synchronisation.
        from hyppm.gravity.split import lpt_bc as LBC
        Lm, DXM = CH["Lm"], CH["DXM"]
        nI = Lm - 1
        assert nI == LBC.window_size(nI), (nI, LBC.window_size(nI))
        NV_NS, NDC_NS = int(os.environ.get("QH_NS_NV", 4)), int(os.environ.get("QH_NS_NDC", 4))
        ncw = 92                                               # coarse window: node o_f/FCL - 4 .. (16 MF cells of margin before the shell)
        s_bc = 16 * MF - 2
        assert ncw * FCL * MF >= s_bc + nI + 2 * LBC.J + 12 * MF, (ncw, s_bc, nI)
        GD, BOXM = CH["raw"].get("GD", G * DX), Lm * DXM
        n_ev = L ** 3
        chs = min(n_ev, 2 ** 21)
        print(f"[run] NO SPLIT: Dirichlet Poisson on the chunk's {Lm}^3 force mesh ({nI}^3 interior, {NV_NS} V + {NDC_NS} DC), 2LPT boundary "
              f"potential from the unsmoothed coarse solve; CIC order {M.PM_ORDER}; evolved + ghost source", flush=True)

        def acc_ns(x_mid, gpos, cw):
            xm = x_mid + GD
            inside = jnp.all((xm >= 0.0) & (xm < BOXM), axis=-1)
            gin = jnp.all((gpos >= 0.0) & (gpos < BOXM), axis=-1)
            pos = jnp.concatenate([jnp.where(inside[:, None], xm, 0.5 * BOXM), jnp.where(gin[:, None], gpos, 0.5 * BOXM)])
            w = jnp.concatenate([inside, gin]).astype(DT)[:, None]
            m = M.scatter_multi_scan(pos, w, Lm, BOXM, chs, M.PM_ORDER)[0].reshape((Lm,) * 3) * float(MF ** 3)
            r = (m - 1.0)[:nI, :nI, :nI].astype(jnp.float64)
            fine = M.lr.prolong_lagrange(cw, FCL * MF, 5)
            bc = fine[s_bc:s_bc + nI + 2 * LBC.J, s_bc:s_bc + nI + 2 * LBC.J, s_bc:s_bc + nI + 2 * LBC.J]
            phi_ = LBC.local_potential(r, bc, DXM, NV_NS, NDC_NS)
            F = -LBC.grad4_valid(phi_, DXM)                                         # (3, nI, nI, nI): nodes 0 .. Lm - 2
            F = jnp.pad(F, ((0, 0), (0, 1), (0, 1), (0, 1)))
            return M.gather_multi(F.astype(DT), pos[:n_ev], Lm, BOXM, chs, M.PM_ORDER) * inside[:, None].astype(DT)

        def step_ns(x, pi, c, gpos, cw):
            x_mid = x + c[0] * pi
            pi1 = c[2] * pi + c[3] * acc_ns(x_mid, gpos, cw)
            return x_mid + c[1] * pi1, pi1

        def chunk_fwd_ns(p1w, p2w, cws, q):
            (p1, p1g), (p2, p2g) = R["psi_split"](p1w), R["psi_split"](p2w)
            x, pi = M.driver.initial_state(cosmo, q, p1, p2, A_INI)
            x, pi = x.astype(DT), pi.astype(DT)

            def body(carry, xs):
                x, pi = carry
                c, cw, k = xs
                return step_ns(x, pi, (c[0], c[1], c[2], c[3]), R["ghost_pos"](p1g, p2g, k), cw), None
            (x, pi), _ = jax.lax.scan(body, (x, pi), (CONSTS, cws, jnp.arange(NP, dtype=jnp.int32)))
            return x
        fwd_ns = jax.pmap(chunk_fwd_ns, in_axes=(0, 0, 0, None), devices=devs, axis_name="gpu")

        def cwin_u(c):                                          # (NP, ncw^3) windows of the unsmoothed coarse potential, wrapped
            o = [(c[a] * C - B - G) // FCL - 4 for a in range(3)]
            ic = [(o[a] + onp.arange(ncw)) % (RES // FCL) for a in range(3)]
            return PWU[(slice(None),) + onp.ix_(*ic)]
        # force gate (chunk 0, step 0): the no-split acceleration vs the split one from the same state -- a geometry or sign error is O(1);
        # the two discretisations (4th-order FD Laplacian vs the fitted Gaussian-sum kernel + coarse long range) differ at the per-cent level
        c0 = chunks[0]
        P1w, P2w = jnp.asarray(win(psi1, c0, Lp, B + G)), jnp.asarray(win(psi2, c0, Lp, B + G))
        (p1_, p1g_), (p2_, p2g_) = R["psi_split"](P1w), R["psi_split"](P2w)
        x0, pi0 = M.driver.initial_state(cosmo, Q, p1_, p2_, A_INI)
        x0, pi0 = x0.astype(DT), pi0.astype(DT)
        c_0 = tuple(float(v) for v in CONSTS[0])
        gp0 = R["ghost_pos"](p1g_, p2g_, 0)
        o = [(c0[a] * C - B - G) // FCL - HCW for a in range(3)]
        ic = [(o[a] + onp.arange(nwin)) % (RES // FCL) for a in range(3)]
        FL0 = fwin(jnp.asarray(PW[0][onp.ix_(*ic)]))
        _, pi_s = R["step"](x0, pi0, FL0, c_0, gp0)
        _, pi_n = step_ns(x0, pi0, c_0, gp0, jnp.asarray(cwin_u(c0)[0]))
        a_s = (pi_s - c_0[2] * pi0) / c_0[3]; a_n = (pi_n - c_0[2] * pi0) / c_0[3]
        own = CH["own_host"].astype(bool)
        d_ = onp.asarray(a_n - a_s)[own]; a_ = onp.asarray(a_s)[own]
        gerr = float(onp.sqrt((d_ ** 2).sum() / (a_ ** 2).sum()))
        print(f"[run] force gate (chunk 0, step 0, core particles): |a_nosplit - a_split| / |a_split| rms {gerr:.3e}", flush=True)
        assert gerr < 0.1, gerr
        del P1w, P2w, p1_, p1g_, p2_, p2g_, x0, pi0, gp0, FL0, pi_s, pi_n, a_s, a_n
    if LRSRC == "local":
        # ---- QH_LRSRC=local: the sCOLA-like scheme in our split -- the long range solved on the chunk's own Dirichlet window
        # (the production lptbc geometry: LR_MARGIN = 12 coarse cells beyond the potential window, window_size, J = 2) with the
        # EVOLVED density of the chunk's own L window as the source inside it, the 2LPT density beyond it, and the 2LPT potential on
        # the shell. Linear algebra on the chunk's own data: r = (global 2LPT coarse source) - SR(2LPT deposit of the L window)
        # + SR(evolved deposit of the L window), SR = Gaussian smoothing + Lagrange restriction on a PADL-padded mesh (no wrap).
        # No step synchronisation, no exchange: each chunk runs its NP steps in one scan, as the production forward does.
        from hyppm.gravity.split import lpt_bc as LBC
        PADL, MARG = 48, 12                                   # the mosaic's PADLR and LR_MARGIN
        LPD = L + 2 * PADL
        n_s = LBC.window_size(nwin + 2 * MARG - 2 * LBC.J); WT = n_s + 2 * LBC.J; off_s = (WT - nwin) // 2
        o_pw_rel = -(G // FCL) - HCW                          # coarse origins relative to the chunk lattice origin (c C - B) / FCL
        o_src_rel = o_pw_rel - off_s + LBC.J
        o_bc_rel = o_src_rel - LBC.J
        o_corr_rel = -(PADL // FCL)
        ic0 = o_corr_rel - o_src_rel
        ncr = LPD // FCL
        assert G % FCL == 0 and PADL % FCL == 0 and (B % FCL == 0) and ic0 >= 0 and ic0 + ncr <= n_s, (G, PADL, B, ic0, ncr, n_s)
        CORR = os.environ.get("QH_LOCAL_CORR", "1") != "0"
        SIG = 1.8 * FCL * DX
        SRC_ = jnp.asarray(src, jnp.float64)
        ones_w = jnp.ones((L ** 3, 1), DT)
        chs = min(L ** 3, 2 ** 21)
        PADV = jnp.asarray(PADL * DX, DT)
        print(f"[run] chunk-LOCAL long range: Dirichlet window {WT}^3 coarse ({n_s}^3 interior, {off_s} cells = {off_s * FCL * DX:.0f} Mpc/h "
              f"beyond the {nwin}^3 potential window), evolved source on the chunk's {L}^3 window ({'ON' if CORR else 'OFF: gate'}), "
              f"2LPT source and potential beyond; {LBC.NV} V + {LBC.NDC} DC", flush=True)

        def local_force(x_mid, p1, p2, q, k, rg, bcw):
            if CORR:
                de = SRC_[k]
                dep_ev = M.scatter_multi_scan(x_mid + PADV, ones_w, LPD, LPD * DX, chs)[0].reshape((LPD,) * 3)
                xl = (q + de[0] * p1 + de[1] * p2).astype(DT) + PADV
                dep_lp = M.scatter_multi_scan(xl, ones_w, LPD, LPD * DX, chs)[0].reshape((LPD,) * 3)
                corr = M.lr.restrict_lagrange(M.lr.gaussian_fine(dep_ev - dep_lp, SIG, DX), FCL, 5)
                rg = rg.at[ic0:ic0 + ncr, ic0:ic0 + ncr, ic0:ic0 + ncr].add(corr.astype(rg.dtype))
            phi = LBC.local_potential(rg, bcw, FCL * DX)
            return fwin(phi[off_s:off_s + nwin, off_s:off_s + nwin, off_s:off_s + nwin])

        def chunk_fwd_local(p1w, p2w, rgs, bcs, q):
            (p1, p1g), (p2, p2g) = R["psi_split"](p1w), R["psi_split"](p2w)
            x, pi = M.driver.initial_state(cosmo, q, p1, p2, A_INI)
            x, pi = x.astype(DT), pi.astype(DT)

            def body(carry, xs):
                x, pi = carry
                c, rg, bcw, k = xs
                FLn = local_force(x + c[0] * pi, p1, p2, q, k, rg, bcw)
                return R["step"](x, pi, FLn, (c[0], c[1], c[2], c[3]), R["ghost_pos"](p1g, p2g, k)), None
            (x, pi), _ = jax.lax.scan(body, (x, pi), (CONSTS, rgs, bcs, jnp.arange(NP, dtype=jnp.int32)))
            return x
        fwd_local = jax.pmap(chunk_fwd_local, in_axes=(0, 0, 0, 0, None), devices=devs, axis_name="gpu")

        def cwin(A, c, orel, nw):                             # (NP, ...) coarse windows of A at the chunk's origin + orel, wrapped
            o = [(c[a] * C - B) // FCL + orel for a in range(3)]
            ic = [(o[a] + onp.arange(nw)) % cshape[a] for a in range(3)]
            return A[(slice(None),) + onp.ix_(*ic)]
        # geometry gate: with the correction off, the local solve of the global source with the global potential on the shell must
        # reproduce the global potential inside the window (an offset error would be O(1))
        c0 = chunks[0]
        rg0, bc0 = jnp.asarray(cwin(RC, c0, o_src_rel, n_s)[0]), jnp.asarray(cwin(PW, c0, o_bc_rel, WT)[0])
        ph0 = onp.asarray(LBC.local_potential(rg0, bc0, FCL * DX))[off_s:off_s + nwin, off_s:off_s + nwin, off_s:off_s + nwin]
        pw0 = cwin(PW, c0, o_pw_rel, nwin)[0]
        gerr = float(onp.abs(ph0 - pw0).max() / onp.abs(pw0).max())
        print(f"[run] geometry gate (chunk 0, epoch 0): local solve vs global potential on the {nwin}^3 window, max rel {gerr:.2e}", flush=True)
        assert gerr < 3e-2, gerr
    pos_out = onp.empty((len(chunks) * C ** 3, 3), onp.float32)
    own = CH["own_host"].reshape((L,) * 3).astype(bool)
    n_done, t_dyn = 0, 0.0
    if LRSRC == "evolved":
        # ---- QH_LRSRC=evolved: the long range sourced by the EVOLVED density -- every chunk's core-owned CIC deposit at the step's
        # midpoint (the same epoch the 2LPT source uses), overlap-added over the box and solved per step with the same L0 operator: the
        # sourcing of a plain PM code and of sCOLA's tile PM (whose boundary potential is the only 2LPT part). Step-synchronous over all
        # chunks, state on the host (64 x 0.7 GB at C = 256 + 24); the deposit of step k + 1's midpoint is made in step k's pass.
        n_g, nch = CH["n_g"], len(chunks)
        X = onp.empty((nch, L ** 3, 3), onp.float32); PI = onp.empty_like(X)
        P1G = onp.empty((nch, n_g, 3), onp.float32); P2G = onp.empty_like(P1G)
        DEP = onp.empty((nch, L, L, L), onp.float32)
        d1s = [float(sched["ddrift1"][k]) for k in range(NP)]
        chs = min(L ** 3, 2 ** 21)

        def init_f(p1w, p2w, q, own, d1):
            (p1, p1g), (p2, p2g) = R["psi_split"](p1w), R["psi_split"](p2w)
            x, pi = M.driver.initial_state(cosmo, q, p1, p2, A_INI)
            x, pi = x.astype(DT), pi.astype(DT)
            dep = M.scatter_multi_scan(x + d1 * pi, own.reshape(-1, 1), L, L * DX, chs)[0].reshape((L,) * 3)
            return x, pi, p1g, p2g, dep

        def step_f(x, pi, p1g, p2g, w, c, k, d1n, q, own):
            x1, pi1 = R["step"](x, pi, fwin(w), (c[0], c[1], c[2], c[3]), R["ghost_pos"](p1g, p2g, k))
            dep = M.scatter_multi_scan(x1 + d1n * pi1, own.reshape(-1, 1), L, L * DX, chs)[0].reshape((L,) * 3)
            return x1, pi1, dep
        initp = jax.pmap(init_f, in_axes=(0, 0, None, None, None), devices=devs, axis_name="gpu")
        stepp = jax.pmap(step_f, in_axes=(0, 0, 0, 0, 0, None, None, None, None, None), devices=devs, axis_name="gpu")
        t1 = time.time()
        for gi, grp in enumerate(groups):
            i0, i1 = gi * NDEV, gi * NDEV + len(grp)
            P1 = jnp.asarray(onp.stack([win(psi1, c, Lp, B + G) for c in grp]))
            P2 = jnp.asarray(onp.stack([win(psi2, c, Lp, B + G) for c in grp]))
            x, pi, p1g, p2g, dep = initp(P1, P2, Q, OWN, d1s[0])
            X[i0:i1], PI[i0:i1], P1G[i0:i1], P2G[i0:i1], DEP[i0:i1] = (onp.asarray(v) for v in (x, pi, p1g, p2g, dep))
        print(f"[run] initial states + first midpoint deposits: {time.time() - t1:.0f} s", flush=True)
        t_lr = 0.0
        for k in range(NP):
            t2 = time.time()
            dev = jnp.zeros((RES,) * 3, DT)
            for ci in range(nch):
                dev = add(dev, jnp.asarray(DEP[ci]), *widx[ci])
            PWk = onp.asarray(phi(dev - 1.0)); del dev
            t_lr += time.time() - t2
            t2 = time.time()
            for gi, grp in enumerate(groups):
                i0, i1 = gi * NDEV, gi * NDEV + len(grp)
                pw = []
                for c in grp:
                    o = [(c[a] * C - B - G) // FCL - HCW for a in range(3)]
                    ic = [(o[a] + onp.arange(nwin)) % cshape[a] for a in range(3)]
                    pw.append(PWk[onp.ix_(*ic)])
                x, pi, dep = stepp(jnp.asarray(X[i0:i1]), jnp.asarray(PI[i0:i1]), jnp.asarray(P1G[i0:i1]), jnp.asarray(P2G[i0:i1]),
                                   jnp.asarray(onp.stack(pw)), CONSTS[k], k, d1s[min(k + 1, NP - 1)], Q, OWN)
                X[i0:i1], PI[i0:i1], DEP[i0:i1] = onp.asarray(x), onp.asarray(pi), onp.asarray(dep)
            t_dyn += time.time() - t2
            print(f"[run] step {k + 1}/{NP}: long-range deposit sum + solve {t_lr:.0f} s cum, step pass {time.time() - t2:.1f} s "
                  f"(state round trip host <-> device included)", flush=True)
        for ci, c in enumerate(chunks):
            xl = X[ci].reshape(L, L, L, 3)[own] + (onp.asarray(c) * C - B) * DX
            pos_out[n_done:n_done + xl.shape[0]] = onp.mod(xl, BOX)
            n_done += xl.shape[0]
        print(f"[run] evolved-source long range: {NP} solves {t_lr:.0f} s; step passes {t_dyn:.0f} s", flush=True)
        groups_run = []
    else:
        groups_run = groups
    for gi, grp in enumerate(groups_run):
        # each chunk's windows straight onto its own GPU (a stacked jnp array lands whole on GPU 0 first: 2 x 9.2 GB at C = 512)
        P1 = jax.device_put_sharded([win(psi1, c, Lp, B + G) for c in grp], devs[:len(grp)])
        P2 = jax.device_put_sharded([win(psi2, c, Lp, B + G) for c in grp], devs[:len(grp)])
        pw = []
        for c in (grp if LRSRC in ("lpt", "conv", "convf") else []):
            o = [(c[a] * C - B - G) // FCL - HCW for a in range(3)]
            ic = [(o[a] + onp.arange(nwin)) % cshape[a] for a in range(3)]
            pw.append(PW[(slice(None),) + onp.ix_(*ic)])
        t1 = time.time()
        if LRSRC == "local":
            RG = jnp.asarray(onp.stack([cwin(RC, c, o_src_rel, n_s) for c in grp]))
            BC = jnp.asarray(onp.stack([cwin(PW, c, o_bc_rel, WT) for c in grp]))
            x = onp.asarray(fwd_local(P1, P2, RG, BC, Q))
        elif LRSRC == "conv":
            x = onp.asarray(fwd_conv(P1, P2, jnp.asarray(onp.stack(pw)), Q))
        elif LRSRC == "convf":
            x = onp.asarray(fwd_convf(P1, P2, jax.device_put_sharded(list(pw), devs[:len(grp)]), Q))
            if SAVE_STATE:
                # QH_SAVE_STATE=path: the final (x, pi) of every core-owned particle, lattice-indexed (RES, RES, RES, 6) float32 memmap
                # (x in the global frame mod BOX, pi in BullFrog's D-time momentum), for the Phase 0 census / impulse scripts
                if gi == 0:
                    ST = onp.lib.format.open_memmap(SAVE_STATE, mode="w+", dtype=onp.float32, shape=(RES, RES, RES, 6))
                for i, c in enumerate(grp):
                    blk = x[i].reshape(L, L, L, 6)[B:B + C, B:B + C, B:B + C]
                    blk = onp.concatenate([onp.mod(blk[..., :3] + (onp.asarray(c) * C - B) * DX, BOX), blk[..., 3:]], -1)
                    ST[c[0] * C:(c[0] + 1) * C, c[1] * C:(c[1] + 1) * C, c[2] * C:(c[2] + 1) * C] = blk
                if gi == len(groups) - 1:
                    ST.flush(); del ST
                x = x[..., :3]
            if gi == 0 or len(groups) <= 4:
                try:
                    ms = devs[0].memory_stats() or {}
                    print(f"[run] GPU 0 peak {ms.get('peak_bytes_in_use', 0) / 2 ** 30:.2f} GiB of {ms.get('bytes_limit', 0) / 2 ** 30:.1f}", flush=True)
                except Exception as e:
                    print(f"[run] memory_stats unavailable: {e}", flush=True)
        elif LRSRC == "nosplit":
            x = onp.asarray(fwd_ns(P1, P2, jnp.asarray(onp.stack([cwin_u(c) for c in grp])), Q))
        else:
            x = onp.asarray(fwd(P1, P2, jax.device_put_sharded(list(pw), devs[:len(grp)]), Q))
        t_dyn += time.time() - t1
        if os.environ.get("QH_TIMEREP") and gi == 0:
            # an in-process repeat of the same forward call: the compile-free time (QH_TIMEREP=1)
            fcall = {"convf": lambda: fwd_convf(P1, P2, jax.device_put_sharded(list(pw), devs[:len(grp)]), Q), "lpt": lambda: fwd(P1, P2, jax.device_put_sharded(list(pw), devs[:len(grp)]), Q),
                     "conv": lambda: fwd_conv(P1, P2, jnp.asarray(onp.stack(pw)), Q)}.get(LRSRC)
            if fcall is not None:
                t2 = time.time(); jax.block_until_ready(fcall()); print(f"[run] TIMEREP forward call, compiled: {time.time() - t2:.2f} s per {len(grp)} chunks", flush=True)
        for i, c in enumerate(grp):
            xl = x[i].reshape(L, L, L, 3)[own] + (onp.asarray(c) * C - B) * DX
            pos_out[n_done:n_done + xl.shape[0]] = onp.mod(xl, BOX)
            n_done += xl.shape[0]
        if gi % 4 == 0 or len(groups) <= 4:
            print(f"[run] group {gi + 1}/{len(groups)}: dynamics {time.time() - t1:.1f} s per {NDEV} chunks (incl. output assembly; "
                  f"forward call {t_dyn:.1f} s cumulative)", flush=True)
    assert n_done == len(chunks) * C ** 3, n_done
    print(f"[run] dynamics total {t_dyn:.0f} s ({t_dyn / len(chunks):.2f} s per chunk, {NDEV} in parallel); forward {time.time() - t0:.0f} s", flush=True)
    if os.environ.get("QH_SAVE_POS"):
        # QH_SAVE_POS=path: the final position of every core-owned particle, lattice-indexed (RES, RES, RES, 3) float32 memmap, mod BOX,
        # for ANY force path (pos_out is chunk-ordered: each chunk's core C^3 block in local C-order; pp_hmf.py's FoF / HMF reads this)
        assert own.sum() == C ** 3 and own[B:B + C, B:B + C, B:B + C].all(), "QH_SAVE_POS: the own mask is not the core block"
        o0 = SUB[0] if SUB else 0
        n_side = (SUB[1] - SUB[0]) * C if SUB else RES
        PL = onp.lib.format.open_memmap(os.environ["QH_SAVE_POS"], mode="w+", dtype=onp.float32, shape=(n_side, n_side, n_side, 3))
        for ci, c in enumerate(chunks):
            b = [(c[a_] - o0) * C for a_ in range(3)]
            PL[b[0]:b[0] + C, b[1]:b[1] + C, b[2]:b[2] + C] = pos_out[ci * C ** 3:(ci + 1) * C ** 3].reshape(C, C, C, 3)
        PL.flush(); del PL
        print(f"[run] saved lattice-indexed positions to {os.environ['QH_SAVE_POS']}", flush=True)
    del psi1, psi2                                           # the memmaps' mapped pages count against the job's host-memory limit
    if SUB:
        json.dump(dict(sim=SIM, sub=SUB, C=C, B=B, G=G, MF=MF, n_p=NP, a_ini=A_INI, t_dynamics=t_dyn, t_forward=time.time() - t0,
                       n_chunks=len(chunks), gpu=jax.devices()[0].device_kind), open(OUT / f"run_{tag(B, MF)}_sub{SUB[0]}-{SUB[1]}.json", "w"), indent=1)
        print(f"[run] SUB-VOLUME done: {len(chunks)} chunks, dynamics {t_dyn:.0f} s", flush=True)
        return
    d = analysis_delta(pos_out)
    del pos_out
    onp.save(OUT / f"delta_model_{tag(B, MF)}_{RES}.npy", d)
    json.dump(dict(sim=SIM, C=C, B=B, G=G, MF=MF, F_long=FCL, lr_source=LRSRC, n_p=NP, a_ini=A_INI, pm_order=int(M.PM_ORDER), t_dynamics=t_dyn,
                   t_forward=time.time() - t0, n_chunks=len(chunks), ndev=NDEV, gpu=jax.devices()[0].device_kind,
                   evolved=evolved_check(d, "model")), open(OUT / f"run_{tag(B, MF)}.json", "w"), indent=1)


# ------------------------------------------------------------------------------------------------ compare (CPU)
def compare():
    B = B_ARG
    # one field in memory at a time (2026-10-30: the 57 GB host limit of a jupyter job); FFTs in double, the k grid in single
    A = onp.fft.rfftn(onp.load(OUT / f"delta_model_{tag(B)}_{RES}.npy").astype(onp.float64))
    zsuf = f"_z{float(os.environ['QH_ZEND']):g}" if os.environ.get("QH_ZEND") else ""
    Bh = onp.fft.rfftn(onp.load(OUT / f"delta_true_{RES}{zsuf}.npy").astype(onp.float64))
    kx, ky, kz = kgrid()
    K = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2).astype(onp.float32)
    wH = onp.full(K.shape, 2.0, onp.float32); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    shells = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        s = (K >= lo) & (K < hi)
        Pa, Pb = (wH[s] * abs(A[s]) ** 2).sum(), (wH[s] * abs(Bh[s]) ** 2).sum()
        X = (wH[s] * (A[s] * Bh[s].conj()).real).sum()
        shells.append(dict(k_lo=float(lo), k_hi=float(hi), n_modes=int(s.sum()), P_ratio_minus_1=float(Pa / Pb - 1),
                           one_minus_r=float(1 - X / onp.sqrt(Pa * Pb))))
    rec = dict(sim=SIM, cosmology=cosmo_params(), prep=json.load(open(OUT / "prep.json")), truth=json.load(open(OUT / "truth.json")),
               run=json.load(open(OUT / f"run_{tag(B)}.json")), shells=shells)
    (REPO / "results" / f"quijote_hr_matched_{SIM}_{tag(B)}.json").write_text(json.dumps(rec, indent=1))
    print(f"[compare {SIM}] ours vs Quijote HR z = 0 (whole box, 1024^3 native mesh):")
    for s in shells:
        print(f"  k {s['k_lo']:.3f}-{s['k_hi']:.3f}  P/P_Q - 1 {s['P_ratio_minus_1']:+.4f}   1 - r {s['one_minus_r']:.2e}   ({s['n_modes']} modes)")


if __name__ == "__main__":
    dict(prep=prep, truth=truth, truthz=truthz, lpt=lpt, run=run, compare=compare)[MODE]()
