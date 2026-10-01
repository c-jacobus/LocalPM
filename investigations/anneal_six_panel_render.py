"""Render the six-panel anneal movie (or one frame) headlessly with the notebook's CURRENT format.

Runs the code cells of `anneal_six_panel_format.ipynb` -- imports, data, FORMAT, drawing, save,
movie -- with RUN_DIR / FRAME substituted, so edits made in the notebook's FORMAT cell are what
the rendered files use. The notebook's optional colormap-check cell and its interactive PREVIEW
display are skipped.

usage: python anneal_six_panel_render.py RUN_DIR [frame|movie] [FRAME]
       SIX_OUT_DIR=dir overrides the notebook's OUT_DIR (where the PNG / MP4 go).
"""
import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                    # as Jupyter does for the notebook's own dir
NB = HERE / "anneal_six_panel_format.ipynb"


def main():
    run_dir, what = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "frame")
    frame = sys.argv[3] if len(sys.argv) > 3 else "-1"
    cells = ["".join(c["source"]) for c in json.load(open(NB))["cells"]
             if c["cell_type"] == "code"]
    src = []
    for s in cells:
        if s.lstrip().startswith("RUN_DIR") or "\nRUN_DIR" in s:
            s = re.sub(r'^RUN_DIR\s*=.*$', f'RUN_DIR = Path("{run_dir}")', s, count=1, flags=re.M)
            s = re.sub(r'^FRAME\s*=.*$', f'FRAME = {frame}', s, count=1, flags=re.M)
        if os.environ.get("SIX_OUT_DIR"):                  # write the PNG/MP4 elsewhere (e.g. $SCRATCH)
            s = re.sub(r'^OUT_DIR\s*=.*$', f'OUT_DIR = Path("{os.environ["SIX_OUT_DIR"]}")', s, count=1,
                       flags=re.M)
        # SIX_SET="NAME=VALUE;NAME=VALUE" overrides FORMAT constants (e.g. SIX_SET='GAL_TARGET="truth"')
        for kv in filter(None, os.environ.get("SIX_SET", "").split(";")):
            k_, v_ = kv.split("=", 1)
            s = re.sub(rf'^{k_.strip()}\s*=.*$', f'{k_.strip()} = {v_.strip()}', s, count=1, flags=re.M)
        if "cspace_convert" in s:                     # the optional colormap-check cell
            continue
        if "plt.show()" in s and "draw_frame" in s:   # the PREVIEW cell: keep the load only
            s = "frame = load_frame(RUN_DIR, FRAME)"
        if "FFMpegWriter" in s and what != "movie":
            continue
        src.append(s)
    if os.environ.get("SIX_CONTOUR"):
        _outline_panels(os.environ["SIX_CONTOUR"])
    if os.environ.get("SIX_NOTRUTH") == "1":
        _blank_constant_panels()
    exec(compile("\n\n".join(src), "<notebook cells>", "exec"), {"__name__": "__nb__"})


def _blank_constant_panels():
    # SIX_NOTRUTH=1 (a fit to REAL data): the target IC / dark-matter panels are all zeros (there is no truth) --
    # draw them empty with a note instead of a flat colour. Pair with SIX_SET='IC_NORM = "none"' (the "sigma"
    # norm divides by the target's std).
    import numpy as np
    from matplotlib.axes import Axes
    prev = Axes.imshow

    def imshow(self, X, *a, **kw):
        im = prev(self, X, *a, **kw)
        A = np.asarray(X)
        if kw.get("extent") is not None and A.ndim == 2 and A.size > 1 and float(np.nanstd(A)) == 0.0:
            im.set_alpha(0.0)
            self.set_facecolor("0.92")
            self.text(0.5, 0.5, "no truth\n(real data)", transform=self.transAxes, ha="center", va="center",
                      fontsize=12, color="0.35")
        return im
    Axes.imshow = imshow


def _outline_panels(path):
    # SIX_CONTOUR=mask.npy: outline mask = 0.5 (e.g. a survey footprint) in a thin white line on every data panel.
    # mask[ix, iy] on a uniform grid spanning the panel's extent; the panels are imshow(a.T, origin="lower",
    # extent=[0, LX, 0, LZ]), so the outline is drawn in the same data coordinates on each one. Colorbars (no
    # extent) are untouched.
    import numpy as np
    from matplotlib.axes import Axes
    mask = np.load(path).astype(np.float32)
    lw = float(os.environ.get("SIX_CONTOUR_LW", 0.6))
    orig = Axes.imshow

    def imshow(self, X, *a, **kw):
        im = orig(self, X, *a, **kw)
        ext = kw.get("extent")
        if ext is not None and len(ext) == 4:
            nx, ny = mask.shape
            xc = ext[0] + (np.arange(nx) + 0.5) * (ext[1] - ext[0]) / nx
            yc = ext[2] + (np.arange(ny) + 0.5) * (ext[3] - ext[2]) / ny
            self.contour(xc, yc, mask.T, levels=[0.5], colors="white", linewidths=lw)
            self.set_xlim(ext[0], ext[1]); self.set_ylim(ext[2], ext[3])
        return im
    Axes.imshow = imshow


if __name__ == "__main__":
    main()
