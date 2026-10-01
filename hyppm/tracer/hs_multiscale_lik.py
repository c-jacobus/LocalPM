"""MULTISCALE_LIKELIHOOD.md Route A: the Doeser et al. (2024) multiscale likelihood, ported then adapted.

As published (Doeser+24 sec 3.2, App. D; plan sec 4.1):

    K_l      : average pooling over sub-volumes of k_l = 2^{3l} voxels (2^l per side), l = 0..L-1
    sigma_l^2 = sigma^2 / k_l                                          (D5, white noise)
    -ln pi   = (1/2) sum_{i,l} w_l ([K_l d]_i - [K_l delta]_i)^2 / sigma_l^2     (eq. 12)
               sum_l w_l = 1                                           (D10-D11: geometric mixture)

Two offset treatments (plan sec 4.3), both deterministic so HMC's detailed balance holds:

* `fix`: one fixed pooling offset for the whole run (the pooled field lives on the coarse grid).
* `avg`: the chi^2 averaged over all 2^{3l} offsets analytically. Averaging `sum_i ([K_l^o r]_i)^2`
  over offsets `o` counts every fine position once as a coarse-cell corner, so it equals
  `(1/k_l) sum_x ([B_l * r](x))^2` with `B_l` the (undecimated) box filter -- in Fourier
  `(1/k_l)(1/N) sum_k |W_l(k)|^2 |r_hat(k)|^2`, `|W_l|^2` the transform of the box's
  autocorrelation, i.e. the triangle (Bartlett) filter of twice the support. With
  `sigma_l^2 = sigma^2/k_l` the `k_l` cancels: **each A-avg level term is the full-resolution chi^2
  of the residual tapered by `|W_l(k)|^2`, at the ORIGINAL noise**, and the mixture is the single
  taper `sum_l w_l |W_l(k)|^2 <= 1`. A-avg is therefore exactly a rung of the sec-55 scale ladder
  (a mode-dependent noise inflation) -- the fact Route B rests on. `gate_avg_is_taper` checks it.

Adaptation (plan sec 4.2): `sigma_l^2 = integral P_n |W_l|^2` for a non-white noise spectrum;
`sigma_l_from_Pn` computes it and `gate_white_limit` (G1) checks the white limit to 1e-10.

The plan asks to "check L = 6 against k_l = 2^{3l}": Doeser sec 3.2's "smoothed at most to 4^3
voxels" would be `l = 2` under this definition, not `l = 5`. Table D1 has six columns, so this port
keeps L = 6 levels with 2^l cells per side (l = 5 pools 32^3 voxels = 62.5 Mpc/h at dx = 1.95);
recorded in MULTISCALE_RESULTS.md as the reading used, not resolved against the paper's App. D1.
"""
import numpy as onp
import jax
import jax.numpy as jnp

L_LEVELS = 6
# Doeser+24 Table D1 (plan sec 4.1), rows indexed by accepted samples; l = 0 voxel, l = 5 coarsest
TABLE_D1_N = onp.array([0, 300, 700, 1200, 1800, 2500], dtype=float)
TABLE_D1_W = onp.array([
    [0.0001, 0.0002, 0.001, 0.01, 0.1, 0.8887],
    [0.0001, 0.0002, 0.001, 0.1, 0.8887, 0.01],
    [0.0001, 0.0002, 0.1, 0.8797, 0.01, 0.01],
    [0.0001, 0.1, 0.8699, 0.01, 0.01, 0.01],
    [0.1, 0.86, 0.01, 0.01, 0.01, 0.01],
    [0.957, 0.01, 0.009, 0.009, 0.008, 0.007]])


class WeightSchedule:
    """Table D1 with linear interpolation in N_accept, optionally rescaled to a shorter warm-up
    (`n_scale`: the N column is multiplied by it). Held at the last row after warm-up."""

    def __init__(self, n_scale=1.0):
        self.n = TABLE_D1_N * n_scale
        self.w = TABLE_D1_W / TABLE_D1_W.sum(axis=1, keepdims=True)   # rows sum to 1 exactly

    def __call__(self, n_accept):
        w = onp.array([onp.interp(n_accept, self.n, self.w[:, l]) for l in range(L_LEVELS)])
        return w / w.sum()


def box_window(l, kvecs, dx):
    """Analytic DFT of the 2^l-per-side discrete box average: prod_i D_{2^l}(k_i dx), with the
    Dirichlet kernel D_n(u) = sin(n u/2) / (n sin(u/2)), = 1 at u = 0. Returned as |W_l(k)|^2
    too, i.e. the triangle filter the offset average produces."""
    n = 2 ** l
    W = 1.0
    for k in kvecs:
        u = onp.asarray(k) * dx
        num = onp.sin(n * u / 2.0)
        den = n * onp.sin(u / 2.0)
        W = W * onp.where(onp.abs(den) > 1e-14, num / onp.where(den == 0, 1.0, den), 1.0)
    return W


def pool_kernel(l, mode="box"):
    """Real-space 1D stencil of the level-l pooling (separable). `box`: 2^l taps of 1/2^l.
    `triangle`: the box's autocorrelation, 2^{l+1}-1 taps -- the kernel whose transform is
    |W_box|^2, i.e. what the offset average applies."""
    n = 2 ** l
    box = onp.full(n, 1.0 / n)
    if mode == "box":
        return box
    if mode == "triangle":
        return onp.convolve(box, box)
    raise ValueError(mode)


def sigma_l_from_Pn(Pn_grid, W_grid, wH):
    """sigma_l^2 = (1/N) sum_k P_n(k) |W_l(k)|^2 over the FULL k grid (rfft half with hermitian
    weight). `Pn_grid` is the per-mode noise variance of the unnormalised DFT (white noise of per-
    cell variance sigma^2 has Pn = N sigma^2)."""
    N = float(onp.sum(wH))
    return float(onp.sum(wH * Pn_grid * onp.abs(W_grid) ** 2) / N ** 2)


def gate_white_limit(res, dx, kvecs_rfft, wH, sigma2=1.0):
    """G1: with a white P_n the integral must return sigma^2 / k_l to 1e-10 for every level."""
    N = float(res ** 3)
    worst = 0.0
    rows = []
    for l in range(L_LEVELS):
        W = box_window(l, kvecs_rfft, dx)
        s2 = sigma_l_from_Pn(onp.full(W.shape, N * sigma2), W, wH)
        target = sigma2 / 2 ** (3 * l)
        rel = abs(s2 / target - 1.0)
        rows.append((l, s2, target, rel))
        worst = max(worst, rel)
    return worst, rows


def check_weights(w):
    """G2, asserted at EVERY evaluation: the mixture's powers sum to one (plan sec 1)."""
    s = float(onp.sum(w))
    assert abs(s - 1.0) < 1e-12, f"multiscale weights sum to {s!r}, not 1 (plan sec 1: the trap)"
    return w


def make_msl(res, dx, kvecs_rfft, wH, sigma2, mode="avg", offset=(0, 0, 0)):
    """Return `neg_log_lik(delta, d, w)` for the multiscale likelihood (eq. 12, white noise).

    `delta`, `d` are real fields on the fine grid. `mode="avg"`: the offset-averaged form (a
    |W_l|^2-weighted Fourier chi^2). `mode="fix"`: literal pooling at one fixed `offset` onto the
    coarse grid, `sigma_l^2 = sigma2 / k_l`.
    """
    W2 = [jnp.asarray(onp.abs(box_window(l, kvecs_rfft, dx)) ** 2) for l in range(L_LEVELS)]
    wHj = jnp.asarray(wH)
    N = float(res ** 3)

    def pool(f, l):
        n = 2 ** l
        if n == 1:
            return f
        g = jnp.roll(f, shift=[-o for o in offset], axis=(0, 1, 2))
        return g.reshape(res // n, n, res // n, n, res // n, n).mean(axis=(1, 3, 5))

    def nll_avg(delta, d, w):
        rk = jnp.fft.rfftn(d - delta)
        a2 = wHj * jnp.abs(rk) ** 2 / N
        return 0.5 / sigma2 * sum(w[l] * jnp.sum(W2[l] * a2) for l in range(L_LEVELS))

    def nll_fix(delta, d, w):
        r = d - delta
        return 0.5 * sum(w[l] * jnp.sum(pool(r, l) ** 2) / (sigma2 / 2 ** (3 * l))
                         for l in range(L_LEVELS))

    base = nll_avg if mode == "avg" else nll_fix

    def neg_log_lik(delta, d, w):
        check_weights(onp.asarray(w))
        return base(delta, d, jnp.asarray(w))
    return neg_log_lik, W2


def gate_avg_is_taper(res=32, dx=1.953125, seed=0):
    """The A-avg level term must equal the offset-average of the A-fix term (brute force over all
    2^{3l} offsets) -- the identity the docstring derives. Small grid so the brute force is cheap."""
    kv = [2 * onp.pi * onp.fft.fftfreq(res, d=dx)[:, None, None],
          2 * onp.pi * onp.fft.fftfreq(res, d=dx)[None, :, None],
          2 * onp.pi * onp.fft.rfftfreq(res, d=dx)[None, None, :]]
    from hyppm.inference.heft_p3_1_map_improve import hermitian_weight
    wH = onp.asarray(hermitian_weight((res, res, res // 2 + 1)))
    rng = onp.random.default_rng(seed)
    r = jnp.asarray(rng.normal(size=(res,) * 3))
    zero = jnp.zeros_like(r)
    worst = 0.0
    for l in range(4):
        w = onp.zeros(L_LEVELS); w[l] = 1.0
        f_avg, _ = make_msl(res, dx, kv, wH, 1.0, mode="avg")
        a = float(f_avg(zero, r, w))
        n = 2 ** l
        acc = 0.0
        for ox in range(n):
            for oy in range(n):
                for oz in range(n):
                    f_fix, _ = make_msl(res, dx, kv, wH, 1.0, mode="fix", offset=(ox, oy, oz))
                    acc += float(f_fix(zero, r, w))
        b = acc / n ** 3
        worst = max(worst, abs(a / b - 1.0))
    return worst


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    from hyppm.inference.heft_p3_1_map_improve import hermitian_weight
    res, dx = 128, 250.0 / 128
    kv = [2 * onp.pi * onp.fft.fftfreq(res, d=dx)[:, None, None],
          2 * onp.pi * onp.fft.fftfreq(res, d=dx)[None, :, None],
          2 * onp.pi * onp.fft.rfftfreq(res, d=dx)[None, None, :]]
    wH = onp.asarray(hermitian_weight((res, res, res // 2 + 1)))
    worst, rows = gate_white_limit(res, dx, kv, wH)
    for l, s2, t, rel in rows:
        print(f"  G1 level {l}: sigma_l^2 = {s2:.12e}  sigma^2/k_l = {t:.12e}  rel {rel:.1e}")
    print(f"  G1 white-limit gate: worst rel {worst:.1e}  -> {'PASS' if worst < 1e-10 else 'FAIL'}")
    sch = WeightSchedule()
    for n in (0, 150, 300, 1000, 2500, 4000):
        w = check_weights(sch(n))
        print(f"  schedule N_accept={n:5d}: " + " ".join(f"{v:.4f}" for v in w) + f"  sum-1 = {w.sum()-1:.1e}")
    try:
        check_weights(onp.array([0.5, 0.5, 0.1, 0, 0, 0]))
        print("  G2 negative control: NOT raised -- FAIL")
    except AssertionError:
        print("  G2 negative control: a vector summing to 1.1 raises -- PASS")
    g = gate_avg_is_taper()
    print(f"  A-avg == offset-average of A-fix (brute force, levels 0-3): worst rel {g:.1e} "
          f"-> {'PASS' if g < 1e-10 else 'FAIL'}")
