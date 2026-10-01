"""Galaxy-catalogue movie for the multi-chunk RSD + galaxy-bias anneal (PHASE_RESULTS.md sec 27).

    col 0   delta_IC             slab mean, diverging blue/red
    col 1   rho/rho_bar at z=0   HOUSE deposit + HOUSE stretch (see below)
    col 2   galaxies in RSD      point scatter drawn from the HEFT bias weights, with the model's
                                 own LOS dispersion (Fingers of God) per tracer

    row 0   TARGET (the mock's own initial field, forwarded once)
    row 1   FIT    (the snapshot `dL3d_<it>.npy`, forwarded per frame)

Supersedes `chunk_infer_galaxy_movie.py` for the `chunk_infer_rsd_smooth.py` runs. Three things
are different, each for a reason that was visible in the first version's frames:

1. THE DENSITY PANEL IS PAINTED THE WAY THE HOUSE RENDERERS PAINT THEIRS. The first version
   deposited 256^3 particles onto a 256^3 mesh with CIC and showed `log10(rho/rho_bar)` on a
   greyscale clipped at 0.1. With exactly one particle per cell, a stretched Lagrangian lattice
   in a void beats against the mesh, and a log scale that bottoms out at `rho/rho_bar = 0.1`
   turns that 20% cell-to-cell alternation into full contrast: the concentric "fingerprint"
   ripples across every void in both rows. The blue `delta_g` panels of
   `heft_smooth_ns_render2.py` / `_render_spaces.py` never show it because the runner's fields
   are TSC-deposited (`hyppm.paint.deposit_plain`, `worder=3`, the program's H0.4 convention)
   and displayed with an asinh stretch, which compresses `rho/rho_bar in [0, 1]` into a tenth
   of the colour range instead of a third of it. This renderer uses that deposit and that
   stretch (`asinh(rho/rho_bar)`, colormap `SEQ`, scale set by the TARGET and shared with the
   FIT row -- "shared within a row" in the house renderers' terms).

2. THE FORWARD IS THE INFERENCE'S OWN. The first version re-ran `run_chunk` at the full CFL
   budget with the ghost-box `tau`; the run fitted (and generated its mock with) Option A --
   `tau` at the chunk's lowest Dirichlet mode and a fixed 321-substep budget per step -- at
   `s = N_max`. Using `chunk_infer_rsd_smooth.option_a` / `resolve_fixed` / `global_pieces`
   here makes the TARGET row exactly the mock the run fitted and the FIT row exactly the model
   the run's objective saw, dispatched with the same `jax.pmap` pattern (one compile).

3. NO REAL-SPACE TAPER ON THE FIT. The band limit in this run is a smoothstep over a factor 6
   in `k`, not a hard cutoff, so there is no Gibbs ringing to remove and the house movies show
   the untapered fit. The FIT row here is the un-smoothed model prediction at that iterate.

The RSD shift is `(pi . n) a D'(a)` (BullFrog's momentum is `dx/dD`; `chunk_infer_galaxy_render.
rsd_factor` derives and validates this against Kaiser), taken from the runner's own `growth`;
the per-tracer LOS scatter is `N(0, sigma_x)` with `sigma_x` the runner's own
`sigma_v_lagrangian(...)/aH` field -- the particle-level realization of the likelihood's LOS
kernel, which is a Gaussian of that width along the LOS around each particle.

Usage (all GPUs on the node; the run's CO_* geometry must be set):
    CO_RES=256 CO_BUF=26 python3 chunk_infer_galaxy_movie_rsd.py \
        /pscratch/sd/c/cjacobus/hyppm_runs/rsd_smooth_prod256 \
        ../results/heft_rsdchunk_anneal_galaxy_movie.mp4
Env: GM_FPS (4), GM_MAX (0 = all frames), GM_NGAL (12000), GM_SLAB (40 Mpc/h), GM_SEED (0),
     GM_ICSMOOTH (4 Mpc/h), GM_DSTYLE ("house" | "grey" = the first version's CIC/log panel).
Writes `png_movie_rsd/frame_NNN.png` and `target_state.npz` into the run directory, the mp4,
and `<mp4 stem>_final.png`.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

FRAMES_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else
                  "/pscratch/sd/c/cjacobus/hyppm_runs/rsd_smooth_prod256")
_m = re.match(r"rsd_smooth_(.+)$", FRAMES_DIR.name)
# importing the runner creates its OUT directory: point it at the run being rendered
os.environ.setdefault("CR_TAG", _m.group(1) if _m else "movie_render")
os.environ.setdefault("CO_RES", "256")
os.environ.setdefault("CO_BUF", "26")

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

import jax
import jax.numpy as jnp

import chunk_infer_rsd_smooth as CR
import chunk_infer_openbc as CO
from hyppm import chunked
from hyppm.paint import deposit_plain

BOX, RES, NC, NL, BUF, DX, RES_GH = CR.BOX, CR.RES, CR.NC, CR.NL, CR.BUF, CR.DX, CR.RES_GH
FPS = int(os.environ.get("GM_FPS", 4))
MAX_FRAMES = int(os.environ.get("GM_MAX", 0))
N_GAL = int(os.environ.get("GM_NGAL", 12000))
SLAB = float(os.environ.get("GM_SLAB", 40.0))
SEED = int(os.environ.get("GM_SEED", 0))
IC_SMOOTH = float(os.environ.get("GM_ICSMOOTH", 4.0))
DSTYLE = os.environ.get("GM_DSTYLE", "house")
FFMPEG = "/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/ffmpeg"
if not Path(FFMPEG).exists():
    FFMPEG = "ffmpeg"

# the house renderers' colormap and stretch, verbatim
SEQ = LinearSegmentedColormap.from_list("hyppm_seq", [
    "#f7fafd", "#d7e6f7", "#a9c9ee", "#6ba3e0", "#2a78d6", "#1b529a", "#0e2f5c"])
S_ASINH = 1.0
DPI = 170

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.labelsize": 13, "axes.titlesize": 13, "legend.fontsize": 10.5,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.2,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def stretch(a):
    return onp.arcsinh(a / S_ASINH)


def slab_bounds(zc, dz):
    k0 = int(round((zc - dz / 2) / BOX * RES))
    k1 = max(int(round((zc + dz / 2) / BOX * RES)), k0 + 1)
    return k0, k1


# ---------------------------------------------------------------------------------------------
# the forward: every chunk's core particles (position, momentum) at s = N_max, Option A
# ---------------------------------------------------------------------------------------------
def make_state(cosmo, q_loc, q_gh, sched, tau):
    n = NL ** 3
    sl = (slice(BUF, BUF + NC),) * 3

    def state(psi1_patch, gp_ghost, gidx):
        x, _n, _b, _r, pi = chunked.run_chunk(
            cosmo, q_loc, psi1_patch.reshape(-1, 3), jnp.zeros((n, 3)),
            q_gh, gp_ghost.reshape(-1, 3), jnp.zeros((RES_GH ** 3, 3)),
            NL, CR.BOX_L, DX, RES_GH, BOX, CR.DX_GH,
            0, NL, 0, NL, 0, NL,
            CR.A_INI, CR.A_END, sched.n_steps, cs=CR.CS, shell_width=CR.SHELL,
            chunk_size_local=CR.CHUNK_LOCAL, chunk_size_ghost=None, n_chunks_ghost=1,
            apply_correction=CO.APPLY_CORR, correction_coeffs=CO.CORR,
            warmstart_step0=CR.WS0, warmstart_per_step=0, use_checkpoint=False,
            schedule=sched, tau=tau, return_momentum=True, ghost_idx=gidx)
        return (x.reshape(NL, NL, NL, 3)[sl], pi.reshape(NL, NL, NL, 3)[sl])
    return state


class Forward:
    """One pmap-compiled `run_chunk` serving all chunks, `ndev` at a time (sec 27 rule 1)."""

    def __init__(self, cosmo):
        self.devs = jax.local_devices()
        self.ndev = len(self.devs)
        self.origins = CO.chunk_origins()
        assert len(self.origins) % self.ndev == 0
        self.groups = [self.origins[i:i + self.ndev]
                       for i in range(0, len(self.origins), self.ndev)]
        self.gidx = {o: CR.ghost_idx_of(o) for o in self.origins}
        tau, deta, m = CR.option_a(cosmo)
        self.sched = CR.resolve_fixed(cosmo, float(CR.N_MAX), deta, m)
        self.tau = tau
        print(f"    forward: Option A tau={tau:.6f}, m={m}/step, n_steps={self.sched.n_steps}, "
              f"substeps={self.sched.total_substeps}; {self.ndev} devices, "
              f"{len(self.groups)} groups", flush=True)
        self.fn = jax.pmap(make_state(cosmo, CO.q_local_flat(), CO.q_ghost_flat(),
                                      self.sched, tau))

    def __call__(self, dL, aH):
        """Global-frame `(pos, vlos, w, sig)` for the core-owned particles of every chunk."""
        psi1, W, sig, gp_gh = CR.global_pieces(jnp.asarray(dL), aH)
        W, sig = onp.asarray(W), onp.asarray(sig)
        Gr = jax.device_put_replicated(gp_gh, self.devs)
        put = lambda xs: jax.device_put_sharded([jnp.asarray(v) for v in xs], self.devs)
        pos, vlos, wc, sc = [], [], [], []
        for group in self.groups:
            Ps = put([CO.extract(psi1, o) for o in group])
            gi = tuple(put([self.gidx[o][j] for o in group]) for j in range(9))
            x3, pi3 = self.fn(Ps, Gr, gi)
            x3, pi3 = onp.asarray(x3), onp.asarray(pi3)
            for j, o in enumerate(group):
                off = onp.array([(v - BUF) * DX for v in o], dtype=onp.float64)
                pos.append(onp.mod(x3[j].reshape(-1, 3) + off, BOX).astype(onp.float32))
                vlos.append(pi3[j].reshape(-1, 3)[:, 2].astype(onp.float32))
                cs = tuple(slice(v, v + NC) for v in o)
                wc.append(W[cs].reshape(-1).astype(onp.float32))
                sc.append(sig[cs].reshape(-1).astype(onp.float32))
        return (onp.concatenate(pos), onp.concatenate(vlos), onp.concatenate(wc),
                onp.concatenate(sc))


# ---------------------------------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------------------------------
def matter_slab_house(pos, zc, dz, per_chunk=8):
    """`rho/rho_bar` through the slab, TSC-deposited on the FULL periodic mesh (the runner's own
    `deposit_plain(..., worder=3)`), then averaged over the slab's planes. With `n = RES^3`
    unit-weight particles the raw deposit's mean is exactly 1, so it IS `rho/rho_bar`."""
    n = pos.shape[0]
    mesh = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    step = int(onp.ceil(n / per_chunk))
    for i in range(0, n, step):
        p = jnp.asarray(pos[i:i + step], dtype=jnp.float64)
        mesh = deposit_plain(p, jnp.ones((p.shape[0], 1), dtype=jnp.float64), RES, BOX,
                             worder=3, mesh=mesh)
    rho = onp.array(mesh)                  # a COPY: `asarray` of a jax array is read-only
    rho /= max(rho.mean(), 1e-30)
    k0, k1 = slab_bounds(zc, dz)
    return rho[:, :, k0:k1].mean(axis=2)


def matter_slab_grey(pos, zc, dz):
    """The first version's panel (CIC on the same mesh), kept only for the comparison figure."""
    g = onp.mod(pos, BOX) / BOX * RES
    i0 = onp.floor(g).astype(onp.int64)
    frac = g - i0
    rho = onp.zeros(RES ** 3, dtype=onp.float64)
    for cx in (0, 1):
        wx = frac[:, 0] if cx else 1.0 - frac[:, 0]
        ix = (i0[:, 0] + cx) % RES
        for cy in (0, 1):
            wy = frac[:, 1] if cy else 1.0 - frac[:, 1]
            iy = (i0[:, 1] + cy) % RES
            for cz in (0, 1):
                wz = frac[:, 2] if cz else 1.0 - frac[:, 2]
                iz = (i0[:, 2] + cz) % RES
                rho += onp.bincount((ix * RES + iy) * RES + iz, weights=wx * wy * wz,
                                    minlength=RES ** 3)
    rho = rho.reshape(RES, RES, RES)
    rho /= max(rho.mean(), 1e-30)
    k0, k1 = slab_bounds(zc, dz)
    return rho[:, :, k0:k1].mean(axis=2)


def sample_galaxies(pos, vlos, w, sig, growth, rng, zc, dz, n_gal=N_GAL):
    """RSD-advect every particle (coherent `(pi.n) a D'` shift plus its own `N(0, sigma_x)` LOS
    scatter), cut to the redshift-space slab, THEN draw `n_gal` tracers with probability
    proportional to `max(W, 0)` -- `chunk_infer_galaxy_render.sample_galaxies` plus the
    dispersion term."""
    ds = vlos.astype(onp.float64) * growth
    rms = float(onp.sqrt(onp.mean(ds ** 2)))
    fog = rng.normal(size=ds.shape) * sig.astype(onp.float64)
    s_z = onp.mod(pos[:, 2].astype(onp.float64) + ds + fog, BOX)
    m = onp.abs(((s_z - zc + BOX / 2) % BOX) - BOX / 2) < dz / 2
    p = onp.clip(w[m].astype(onp.float64), 0.0, None)
    if p.sum() <= 0 or m.sum() == 0:
        return onp.empty((0, 3)), rms, float(onp.sqrt(onp.mean(fog ** 2)))
    idx = rng.choice(p.size, size=n_gal, replace=True, p=p / p.sum())
    out = onp.empty((n_gal, 3))
    out[:, 0] = pos[m, 0][idx]
    out[:, 1] = pos[m, 1][idx]
    out[:, 2] = s_z[m][idx]
    return out, rms, float(onp.sqrt(onp.mean(fog ** 2)))


def ic_panel(dL, k0, k1):
    ic = dL[:, :, k0:k1].mean(axis=2)
    if IC_SMOOTH > 0:
        ic = gaussian_filter(ic, IC_SMOOTH / DX, mode="wrap")
    return ic


def build_row(fwd, dL, aH, growth, rng, label):
    pos, vlos, w, sig = fwd(dL, aH)
    zc = BOX / 2.0
    rho = matter_slab_house(pos, zc, SLAB) if DSTYLE == "house" else matter_slab_grey(pos, zc, SLAB)
    gal, rms, rms_fog = sample_galaxies(pos, vlos, w, sig, growth, rng, zc, SLAB)
    print(f"    {label}: {len(pos)/1e6:.1f}M particles, RSD rms shift {rms:.2f} Mpc/h, FoG rms "
          f"{rms_fog:.2f} Mpc/h, {len(gal)} galaxies in the {SLAB:.0f} Mpc/h slab", flush=True)
    return rho, gal, (pos, vlos, w, sig)


# ---------------------------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------------------------
PIN = 2.85
L_, R_, T_, B_, GX, GY, CB = 0.85, 0.22, 0.70, 1.55, 0.18, 0.18, 0.20
CB_Y = 0.62                                   # colorbar strip bottom, inches above the figure edge
FW, FH = L_ + R_ + 2 * GX + 3 * PIN, T_ + B_ + GY + 2 * PIN


def render_frame(ic_t, rho_t, gal_t, ic_f, rho_f, gal_f, dlim, headline, fp):
    fig = plt.figure(figsize=(FW, FH), dpi=DPI)
    ext = [0, BOX, 0, BOX]
    rows = [("TARGET", ic_t, rho_t, gal_t), ("FIT", ic_f, rho_f, gal_f)]
    for r, (nm, ic, rho, gal) in enumerate(rows):
        yy = (B_ + (1 - r) * (PIN + GY)) / FH
        for c in range(3):
            a = fig.add_axes([(L_ + c * (PIN + GX)) / FW, yy, PIN / FW, PIN / FH])
            if c == 0:
                im0 = a.imshow(ic.T, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1, extent=ext,
                               interpolation="none", aspect="auto")
            elif c == 1:
                if DSTYLE == "house":
                    im1 = a.imshow(stretch(rho).T, origin="lower", cmap=SEQ, vmin=dlim[0],
                                   vmax=dlim[1], extent=ext, interpolation="nearest",
                                   aspect="auto")
                else:
                    im1 = a.imshow(onp.log10(onp.maximum(rho, 1e-3)).T, origin="lower",
                                   cmap="Greys", vmin=-1, vmax=1, extent=ext,
                                   interpolation="none", aspect="auto")
            else:
                a.scatter(gal[:, 0], gal[:, 1], s=1.1, c="k", marker="o", linewidths=0, alpha=0.7)
                a.set_facecolor("white")
            a.set_xlim(0, BOX); a.set_ylim(0, BOX)
            tk = [0, 200, 400, 600, 800, 1000]
            a.set_xticks(tk); a.set_yticks(tk); a.set_yticklabels([])
            a.tick_params(which="both", direction="in", top=True, right=True)
            a.minorticks_off()
            if r == 0:
                a.set_title([r"initial conditions  $\delta_{\rm IC}$",
                             r"$z=0$ matter density  $\rho/\bar\rho$",
                             r"galaxies in redshift space"][c], pad=6)
                a.set_xticklabels([])
            else:
                a.set_xticklabels([f"{t/1000:g}" for t in tk])
                a.set_xlabel(r"$x \quad [h^{-1}\,\mathrm{Gpc}]$", labelpad=2)
            if c == 0:
                a.text(-0.06, 0.5, nm, transform=a.transAxes, rotation=90, va="center",
                       ha="center", fontsize=13.5, weight="bold", color="0.15")
    cax = fig.add_axes([L_ / FW, CB_Y / FH, PIN / FW, CB / FH])
    cb = fig.colorbar(im0, cax=cax, orientation="horizontal")
    cb.set_ticks([-1.0, 0.0, 1.0]); cb.set_label(r"$\delta_{\rm IC}$  (slab mean)", fontsize=10)
    cax = fig.add_axes([(L_ + PIN + GX) / FW, CB_Y / FH, PIN / FW, CB / FH])
    cb = fig.colorbar(im1, cax=cax, orientation="horizontal")
    if DSTYLE == "house":
        vals = [v for v in (0, 1, 3, 10, 30, 100) if dlim[0] <= stretch(v) <= dlim[1]]
        cb.set_ticks([stretch(v) for v in vals]); cb.set_ticklabels([f"{v:g}" for v in vals])
        cb.set_label(r"$\rho/\bar\rho$  (asinh stretch)", fontsize=10)
    else:
        cb.set_ticks([-1.0, 0.0, 1.0]); cb.set_ticklabels(["0.1", "1", "10"])
        cb.set_label(r"$\rho/\bar\rho$", fontsize=10)
    fig.text(0.5, 1 - 0.18 / FH, headline, ha="center", va="top", fontsize=11)
    fig.savefig(fp, dpi=DPI)
    plt.close(fig)


def main():
    out_path = (Path(sys.argv[2]) if len(sys.argv) > 2 else
                Path("../results/heft_rsdchunk_galaxy_movie.mp4")).resolve()
    snaps = []
    for p in sorted(FRAMES_DIR.glob("dL3d_*.npy")):
        mm = re.search(r"dL3d_(\d+)\.npy", p.name)
        if mm:
            snaps.append((int(mm.group(1)), p))
    if MAX_FRAMES:
        snaps = snaps[:MAX_FRAMES]
    if not snaps:
        raise SystemExit(f"no dL3d_*.npy in {FRAMES_DIR}")
    hist = {h["it"]: h for h in json.loads((FRAMES_DIR / "history.json").read_text())["history"]}
    print(f"    {len(snaps)} snapshots, {len(hist)} history entries, density style {DSTYLE}",
          flush=True)

    cosmo = CR.hc.build_cosmo()
    growth = float(CR.A_END * cosmo.Dplusda(CR.A_END))
    aH = CR.A_END * 100.0 * float(cosmo.E(CR.A_END))
    print(f"    RSD: shift factor a D'(a) = {growth:.4f} (f D at z=0), aH = {aH:.2f} km/s/Mpc/h",
          flush=True)
    fwd = Forward(cosmo)
    rng = onp.random.default_rng(SEED)
    k0, k1 = slab_bounds(BOX / 2.0, SLAB)

    t0 = time.time()
    dL_t = onp.load(FRAMES_DIR / "dL_true.npy").astype(onp.float64)
    ic_t = ic_panel(dL_t, k0, k1)
    rho_t, gal_t, st = build_row(fwd, dL_t, aH, growth, rng, "target")
    onp.savez(FRAMES_DIR / "target_state.npz", pos=st[0], vlos=st[1], w=st[2], sig=st[3],
              growth=growth, aH=aH)
    del st, dL_t
    if DSTYLE == "house":
        dlim = (float(stretch(rho_t).min()), float(stretch(rho_t).max()))
    else:
        dlim = (-1.0, 1.0)
    print(f"    target row: {time.time()-t0:.0f}s (incl. compile); slab rho/rho_bar range "
          f"[{rho_t.min():.3f}, {rho_t.max():.1f}], stretch limits {dlim}", flush=True)

    png_dir = FRAMES_DIR / "png_movie_rsd"
    png_dir.mkdir(exist_ok=True)
    for old in png_dir.glob("frame_*.png"):
        old.unlink()
    for n, (it, path) in enumerate(snaps):
        t1 = time.time()
        dL_f = onp.load(path).astype(onp.float64)
        h = hist.get(it, {})
        s_now, k_now = float(h.get("s", float("nan"))), float(h.get("k_max", float("nan")))
        ic_f = ic_panel(dL_f, k0, k1)
        rho_f, gal_f, _ = build_row(fwd, dL_f, aH, growth, rng, f"fit it={it}")
        del dL_f
        head = (f"{RES}" + r"$^3$ over 1 $h^{-1}$Gpc, 8 open chunks   |   iteration " + f"{it}"
                + f"   |   $s={s_now:.2f}$,  $k_{{\\max}}={k_now:.3f}$" + r" $h\,$Mpc$^{-1}$")
        render_frame(ic_t, rho_t, gal_t, ic_f, rho_f, gal_f, dlim, head,
                     png_dir / f"frame_{n:03d}.png")
        print(f"    frame {n+1}/{len(snaps)} (it={it}, s={s_now:.2f}, k_max={k_now:.3f}) "
              f"{time.time()-t1:.0f}s", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rc = os.system(f"cd {png_dir} && {FFMPEG} -y -loglevel error -framerate {FPS} "
                   f"-i frame_%03d.png -vf \"pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white\" "
                   f"-c:v libx264 -pix_fmt yuv420p -crf 16 {out_path}")
    if rc == 0:
        import shutil
        shutil.copy(png_dir / f"frame_{len(snaps)-1:03d}.png",
                    str(out_path).replace(".mp4", "_final.png"))
        print(f"    wrote {out_path} and its _final.png", flush=True)
    else:
        print(f"    ffmpeg failed (rc={rc}); frames in {png_dir}", flush=True)


if __name__ == "__main__":
    main()
