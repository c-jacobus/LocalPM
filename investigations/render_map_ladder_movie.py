"""SAMPLING_RESULTS 9.117: six-panel movie of the phase-MAP ladder (HALO_SURROGATE_RESULTS sec 53.5 format; renderer = the code cells of
anneal_six_panel_format.ipynb, executed unchanged). Rows TARGET / FIT; columns IC delta_L, dark matter rho/rhobar (real space, z = 0.2), galaxies
delta_g (redshift space) filtered by each frame's own likelihood kernel; a 10 Mpc/h slab across y, so the (x, z_LOS) plane contains the line of sight.
The FIT row is each snapshot forwarded with ITS OWN model (particle grid, steps, mesh: heft_map_ladder.py LD_MODE=frames); coarse-grid slabs are
pixel-repeated to the 512^3/Gpc display grid, so their resolution shows. TARGET row: the true phases (IC; DM under the target model) and the Abacus
galaxies under the frame's kernel. Overrides of the notebook's FORMAT: headline on (stage, grid, mesh, steps, band, iteration), DM column at z = 0.2.
    python render_map_ladder_movie.py RUN_DIR   (RUN_DIR holds frames_g{64,128,256}.npz/.json)  -> /pscratch/sd/c/cjacobus/hyppm_movies/, figures/"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
RUN = Path(sys.argv[1]); HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; OUTM = Path("/pscratch/sd/c/cjacobus/hyppm_movies")
NFINE = 256; BOX = 500.0; SH_E = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6]

# ---- assemble frames in the renderer's format, ordered as the MAP ran (grid, then stage, sub-stage, iteration) ----
Z, META = {}, []
for g in (64, 128, 256):
    f = RUN / f"frames_g{g}.npz"
    if not f.exists():
        continue
    z = np.load(f); meta = json.loads(f.with_suffix(".json").read_text())
    if "truth_ic" in z:
        Z["six_truth_ic"], Z["six_truth_dm"] = z["truth_ic"], z["truth_dm"]
    for m in meta:
        rep = NFINE // m["N"]; up = (lambda a: np.kron(a, np.ones((rep, rep), np.float32))) if rep > 1 else (lambda a: a)
        META.append(dict(m, grid=g, slabs={k: up(z[f"{k}{m['index']}"]) for k in ("ic", "dm", "gsm", "dsm")}))
META.sort(key=lambda m: ({64: 0, 128: 1, 256: 2}[m["grid"]], m["stage"], m["sub"], m["it"]))
glob_it = 0; prev = None; frames_meta = []
for i, m in enumerate(META):
    key = (m["grid"], m["stage"], m["sub"])
    if prev is not None and key != prev[0]:
        glob_it += prev[1]
    prev = (key, m["it"])
    for k, v in m["slabs"].items():
        Z[f"six_{k}{i}"] = v
    Z[f"six_tsm{i}"] = m["slabs"]["dsm"]
    per_gpc = 2 * m["N"]; mesh = "2x" if m["mf"] == 2 else "1x"; it_total = glob_it + m["it"]
    full = m["w"] >= 0 and m["w"] <= 1 and m["kv"] > 3.0          # hard mask beyond every mode = no band limit, no blur
    head = (f"MAP ladder  |  {per_gpc}$^3$/Gpc, {mesh} mesh, {m['np']} steps, " + ("all $k$ (no blur)" if full else f"$k\\leq{m['kv']:.2f}$") + (f", $\\beta$ = {m['beta']:g}" if m["beta"] != 1 else "")
            + f"  |  iteration {it_total} (stage it {m['it']})")
    kt = "cos$\\Delta\\phi$ vs truth: " + "  ".join(f"[{a:g},{b:g}] {c:+.3f}" for a, b, c in zip(SH_E[:-1], SH_E[1:], m["cos"]) if c is not None)
    R_ = -m["w"] / m["kv"] if m["w"] < 0 else 0.0
    kt = ("likelihood: the full-resolution field, no band limit (no blur)" if full else f"likelihood band: real-space Gaussian of radius {R_:.1f} Mpc/h (weight exp(-(kR)^2), R = {-m['w']:g} / {m['kv']:.2f})" if m["w"] < 0 else
          f"likelihood kernel: $k\\leq{m['kv']:.2f}\\,h\\,$Mpc$^{{-1}}$ (hard mask)" if m["w"] <= 1 else f"likelihood kernel: smoothstep in ln k from {m['kv'] / m['w']:.3f} to {m['kv']:.2f} $h\\,$Mpc$^{{-1}}$")
    frames_meta.append(dict(it=it_total, s=m["np"], k_max=m["kv"], cos=[c if c is not None else 0.0 for c in m["cos"]], headline=head, kernel_text=kt))   # the renderer prints the cos line itself
if any(m.get("w", 1) < 0 for m in META) or True:      # unfiltered display: the TARGET galaxy panel = the raw Abacus field (no Nyquist-plane processing)
    raw = np.load("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/sbc_data_ph3001.npz")["data"] - 1.0; th_ = 5; y0 = NFINE // 2 - th_ // 2
    raw_slab = raw[:, y0:y0 + th_, :].mean(1).astype(np.float32)
    for i in range(len(META)):
        Z[f"six_dsm{i}"] = raw_slab; Z[f"six_tsm{i}"] = raw_slab
np.savez(RUN / "frames.npz", **Z)
(RUN / "meta.json").write_text(json.dumps(dict(boxsize=BOX, extent=[BOX, BOX], dx=BOX / NFINE, k_edges=SH_E, run_label="phase-MAP ladder", meta=frames_meta,
                                               ylabel=r"$z_{\rm LOS} \quad [h^{-1}\,\mathrm{Mpc}]$"), indent=1))
print(f"{len(frames_meta)} frames assembled -> {RUN}/frames.npz, meta.json")

# ---- the notebook's renderer, unchanged; then the overrides ----
nb = json.loads((HERE / "anneal_six_panel_format.ipynb").read_text()); g_ = {"__name__": "nbrender"}
sys.path.insert(0, str(HERE))
for ci in (2, 8, 10):                                  # imports, FORMAT, load_frame / draw_frame
    exec("".join(nb["cells"][ci]["source"]), g_)
g_["SHOW_HEADLINE"] = True; g_["SHOW_SUBLINE"] = True; g_["MARGIN_TOP"] = 1.05
g_["IC_SMOOTH_MPC"] = 0.0; g_["GAL_SMOOTH_MPC"] = 0.0          # user: ICs and galaxies shown with no blurring
g_["CBAR_LABELS"] = [r"$\delta_{\rm IC}/\sigma$ (unsmoothed)", g_["CBAR_LABELS"][1], r"$\delta_g$ (unfiltered)"]
g_["COLUMN_TITLES"] = [g_["COLUMN_TITLES"][0], r"Dark Matter  $\rho/\bar\rho$  ($z=0.2$)", r"Galaxies  $\delta_g$ (redshift space)"]
load_frame, draw_frame, DPI = g_["load_frame"], g_["draw_frame"], g_["DPI"]
from matplotlib import animation
matplotlib.rcParams["animation.ffmpeg_path"] = "/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/ffmpeg"
n = len(frames_meta); name = f"anneal_six_panel_map_ladder_{RUN.name}"
fig = draw_frame(load_frame(RUN, n - 1)); fig.savefig(ROOT / "figures" / f"{name}_last.png", dpi=DPI); plt.close(fig)
fig = draw_frame(load_frame(RUN, 0)); writer = animation.FFMpegWriter(fps=int(sys.argv[2]) if len(sys.argv) > 2 else 4, bitrate=4000)
with writer.saving(fig, str(OUTM / f"{name}.mp4"), dpi=DPI):
    for i in range(n):
        plt.close(fig); fig = draw_frame(load_frame(RUN, i)); writer.fig = fig; writer.grab_frame()
plt.close(fig)
print(f"-> {OUTM}/{name}.mp4 ({n} frames), figures/{name}_last.png")
