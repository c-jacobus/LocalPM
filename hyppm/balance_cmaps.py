"""Sequential colormaps derived from the two halves of `cmocean:balance`.

`balance` is diverging and exactly lightness-linear in CAM02-UCS: J' runs 15.0 -> 94.7 -> 15.0
(dark navy -> off-white -> dark red) at a constant slope. Each half is therefore already a
perceptually linear sequential map from J' = 15 to the off-white centre; what it lacks is the last
15 units of lightness down to black. This module adds them and returns maps that are linear in
J' from black to balance's own centre colour:

    balance_blue()   black -> balance's blues -> off-white     (galaxy density)
    balance_red()    off-white -> balance's reds -> black      (reverse it for the DM density,
                                                                so darker = less dense)

Construction, in CAM02-UCS (the space `cmap`'s own `calc_lightness`/`report` use):
  * the half is sampled finely and kept as it is (its lightness is already linear);
  * below its dark end (J'_0 = 15) a segment runs to black at the dark end's own hue, with chroma
    C'(J') = C'_0 (J'/J'_0)^p and p chosen so dC'/dJ' matches the half's own slope at the join --
    so the colour's rate of change (the perceptual derivative) has no kink there;
  * the joined curve is resampled at N points EVENLY SPACED IN J', i.e. lightness exactly linear in
    the colormap coordinate, converted back to sRGB (checked in gamut) and handed to `cmap.Colormap`.

The light end is balance's centre colour (J' = 94.7, not pure white) so the three panels of the
six-panel figure share one white point with the balance-coloured initial-conditions panel.
"""
import numpy as np
from cmap import Colormap
from colorspacious import cspace_convert

_SPACE = "CAM02-UCS"


def _half_jab(side, n=2049):
    """The half of balance from its dark end to the centre, in J'a'b' (J' increasing)."""
    t = np.linspace(0.0, 0.5, n) if side == "blue" else np.linspace(1.0, 0.5, n)
    rgb = Colormap("cmocean:balance").to_mpl()(t)[:, :3]
    return cspace_convert(rgb, "sRGB1", _SPACE)


def _extended_rgb(side, n=256, j_black=0.0):
    jab = _half_jab(side)
    J0, a0, b0 = jab[0]
    C0, h0 = np.hypot(a0, b0), np.arctan2(b0, a0)
    # slope of chroma against lightness just above the join, from the half itself
    k = 40
    C = np.hypot(jab[:, 1], jab[:, 2])
    dCdJ = (C[k] - C[0]) / (jab[k, 0] - J0)
    p = max(dCdJ * J0 / C0, 0.05)
    Jx = np.linspace(j_black, J0, 400, endpoint=False)
    Cx = C0 * np.clip((Jx - j_black) / (J0 - j_black), 0, 1) ** p
    ext = np.stack([Jx, Cx * np.cos(h0), Cx * np.sin(h0)], axis=-1)
    curve = np.concatenate([ext, jab], axis=0)
    Jt = np.linspace(curve[0, 0], curve[-1, 0], n)
    out = np.stack([Jt, np.interp(Jt, curve[:, 0], curve[:, 1]),
                    np.interp(Jt, curve[:, 0], curve[:, 2])], axis=-1)
    rgb = cspace_convert(out, _SPACE, "sRGB1")
    clip = float(np.max(np.abs(rgb - np.clip(rgb, 0, 1))))
    return np.clip(rgb, 0, 1), dict(p=float(p), J_join=float(J0), max_gamut_clip=clip)


def balance_blue(n=256):
    """black -> balance's blues -> balance's off-white centre, linear in CAM02-UCS lightness."""
    rgb, _ = _extended_rgb("blue", n)
    return Colormap([tuple(c) for c in rgb], name="balance_blue", category="sequential")


def balance_red(n=256):
    """balance's off-white centre -> balance's reds -> black, linear in CAM02-UCS lightness.
    (`.reversed()` gives black -> red -> off-white, the orientation used for the DM density.)"""
    rgb, _ = _extended_rgb("red", n)
    return Colormap([tuple(c) for c in rgb[::-1]], name="balance_red", category="sequential")


def check(n=256):
    """Lightness linearity and perceptual-derivative uniformity of the two derived maps."""
    rows = {}
    for side, cm in (("blue", balance_blue(n)), ("red, reversed", balance_red(n).reversed())):
        rgb = cm.to_mpl()(np.linspace(0, 1, n))[:, :3]
        jab = cspace_convert(rgb, "sRGB1", _SPACE)
        dJ = np.diff(jab[:, 0])
        dE = np.linalg.norm(np.diff(jab, axis=0), axis=1)
        _, info = _extended_rgb(side.split(",")[0], n)
        rows[side] = dict(J_start=float(jab[0, 0]), J_end=float(jab[-1, 0]),
                          dJ_rel_spread=float(dJ.std() / dJ.mean()),
                          dE_rel_spread=float(dE.std() / dE.mean()), **info)
    return rows


if __name__ == "__main__":
    for k, v in check().items():
        print(f"{k:14s} " + "  ".join(f"{a}={b:.4g}" for a, b in v.items()))
