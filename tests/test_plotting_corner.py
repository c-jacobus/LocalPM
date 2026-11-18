"""Smoke test of `hyppm.plotting.corner`: the layout guarantees (every cell square, equal zero spacing, tick labels
never overlapping, at least two labels per labelled axis) at D = 1, 2, 3, 4 and with a non-zero gap. CPU only."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from hyppm.plotting.corner import corner


def _gauss(rng, n, D, shift):
    A = rng.normal(size=(D, D))
    return rng.multivariate_normal(np.full(D, shift), A @ A.T + 2 * np.eye(D), size=n)


@pytest.mark.parametrize("D,gap", [(1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0), (4, 0.15), (3, 0.3)])
def test_layout(D, gap):
    rng = np.random.default_rng(D * 10 + int(gap * 100))
    S = {"model A": _gauss(rng, 8000, D, 0.0), "model B": _gauss(rng, 8000, D, 0.5)}
    fig, axes = corner(S, [rf"$\theta_{k}$" for k in range(D)], truth=[0.0] * D, cell=1.6, gap=gap, title="t")
    r = fig.canvas.get_renderer()
    boxes = {}
    for i in range(D):
        for j in range(D):
            ax = axes[i, j]
            assert (ax is None) == (j > i)
            if ax is not None:
                b = ax.get_window_extent(r)
                assert abs(b.width - b.height) < 0.5, (b.width, b.height)
                boxes[i, j] = b
    # equal spacing: the horizontal gap between (i, j) and (i, j+1) equals the vertical gap between (i, j) and (i+1, j)
    px = gap * fig.dpi
    for (i, j), b in boxes.items():
        if (i, j + 1) in boxes:
            assert abs(boxes[i, j + 1].x0 - b.x1 - px) < 0.5
        if (i + 1, j) in boxes:
            assert abs(b.y0 - boxes[i + 1, j].y1 - px) < 0.5
    labels = [t.get_window_extent(r) for ax in (axes[k] for k in boxes)
              for t in ax.get_xticklabels() + ax.get_yticklabels() if t.get_visible() and t.get_text()]
    assert not any(labels[a].overlaps(labels[b]) for a in range(len(labels)) for b in range(a + 1, len(labels)))
    if D > 1:
        for j in range(D - 1):
            assert sum(1 for t in axes[D - 1, j].get_xticklabels() if t.get_visible() and t.get_text()) >= 2
        for i in range(1, D):
            assert sum(1 for t in axes[i, 0].get_yticklabels() if t.get_visible() and t.get_text()) >= 2
    plt.close(fig)


def test_shape_check():
    with pytest.raises(ValueError):
        corner({"a": np.zeros((10, 2))}, ["x", "y", "z"])


def test_reach_zero_snap_frames_caps():
    """Marginals reach zero by both borders (a hard-edged parameter gets its range extended past the edge),
    every border lies on the major tick step, 2-D frames draw above the diagonal, and the diagonal truth
    indicators end in a cap."""
    rng = np.random.default_rng(0)
    D = 3
    S = {"a": _gauss(rng, 8000, D, 0.0)}
    S["a"][:, 2] = np.clip(S["a"][:, 2], -1.0, 1.0)
    fig, axes = corner(S, ["x", "y", "z"], ranges=[(-3, 3), (-3, 3), (-1, 1)], truth=[0, 0, 0])
    for i in range(D):
        for ln in axes[i, i].get_lines():
            if ln.get_linestyle() == "-" and len(ln.get_xdata()) > 10:
                h = np.asarray(ln.get_ydata() if i < D - 1 else ln.get_xdata())
                assert h[0] < 0.01 * h.max() and h[-1] < 0.01 * h.max(), (i, h[0], h[-1], h.max())
    lo, hi = axes[2, 0].get_ylim()
    assert lo < -1.0 and hi > 1.0
    for ax, which in ((axes[2, 0], "x"), (axes[2, 0], "y"), (axes[2, 1], "x")):
        t = ax.get_xticks() if which == "x" else ax.get_yticks()
        step = np.min(np.diff(t))
        for v in (ax.get_xlim() if which == "x" else ax.get_ylim()):
            assert abs(v / step - round(v / step)) < 1e-6, (which, v, step)
    assert all(axes[i, j].get_zorder() > axes[i, i].get_zorder() for i in range(1, D) for j in range(i))
    assert any(ln.get_marker() == "_" for ln in axes[0, 0].get_lines())
    assert any(ln.get_marker() == "|" for ln in axes[2, 2].get_lines())
    assert any(ln.get_marker() == "+" for ln in axes[1, 0].get_lines())
    plt.close(fig)
