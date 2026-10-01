"""B.2 -- streaming chain accumulator: memory `O(n_iters * res^3) -> O(res^3)`.

`sampler_premise_hmc.run_chain_full` returns the scan's stacked `xs` of shape
`(n_iters, res, res, res)`. At RES=128 with 3000 iterations that is `~50 GiB`, which is why an
earlier chain had to be cut to 1000 iterations -- and a coverage study (A.3) at 1000+ samples per
chain across 10 realizations cannot run at all. The fix is to accumulate the running sum and
sum-of-squares INSIDE the scan and emit only thinned snapshots for trajectory plots.

TWO-LEVEL ACCUMULATION, chosen for accuracy as well as for the thinning. The gate asks for the
streaming mean to reproduce `mean(xs, axis=0)` to `1e-14`, and a naive sequential accumulation over
`n_iters = 3000` float64 terms has a random-walk rounding error of `~sqrt(3000) * eps = 1.2e-14` --
right at the gate, which would make a PASS a coin flip rather than a statement. A NESTED scan
(outer over `n_iters/thin` blocks, inner over `thin` steps) accumulates a block sum in the inner
loop and sums blocks in the outer, i.e. a depth-2 tree reduction with error
`~(sqrt(thin) + sqrt(n_out)) * eps`. At `thin = 30` that is `~3.4e-15`, comfortably inside the
gate, and the nesting is required anyway to emit one snapshot per block (a `lax.scan` output must
have a static shape, so "emit every 30th" is expressible only as a nested scan).

The gate uses an ANALYTIC Gaussian target rather than the real forward model, deliberately: the
accumulator's arithmetic is independent of what the target is, so gating against a cheap target
isolates the thing under test and lets the comparison run at the specified RES=64/3000 in seconds
instead of hours. The forward-model chain is exercised separately by `heft_p3_1_hmc_realistic.py`.
"""
import os
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


def leapfrog(x, p, grad_U, eps, L):
    p = p - 0.5 * eps * grad_U(x)
    for i in range(L):
        x = x + eps * p
        p = p - (eps if i < L - 1 else 0.5 * eps) * grad_U(x)
    return x, p


def _step(key, x, U, grad_U, eps, L):
    kp, ku = jax.random.split(key)
    p0 = jax.random.normal(kp, x.shape, dtype=x.dtype)
    H0 = U(x) + 0.5 * jnp.sum(p0 ** 2)
    xn, pn = leapfrog(x, p0, grad_U, eps, L)
    Hn = U(xn) + 0.5 * jnp.sum(pn ** 2)
    acc = jax.random.uniform(ku) < jnp.exp(jnp.minimum(0.0, H0 - Hn))
    x_new = jnp.where(acc, xn, x)
    return x_new, acc.astype(jnp.float64), jnp.where(acc, Hn, H0)


def run_chain_stacked(key, x0, U, eps, L, n_iters):
    """The CURRENT behaviour: stack every sample. Reference for the gate, and the memory hog."""
    grad_U = jax.grad(U)

    def body(carry, key_i):
        x = carry
        x, acc, h = _step(key_i, x, U, grad_U, eps, L)
        return x, (x, acc, h)

    _, (xs, accs, hs) = jax.lax.scan(body, x0, jax.random.split(key, n_iters))
    return xs, accs, hs


def run_chain_streaming(key, x0, U, eps, L, n_iters, thin):
    """Running sum / sum-of-squares inside the scan; only `n_iters/thin` snapshots are emitted.

    Returns `(mean, var, snapshots, accs, hs)`. `n_iters` must be divisible by `thin`."""
    assert n_iters % thin == 0, "n_iters must be divisible by thin"
    n_out = n_iters // thin
    grad_U = jax.grad(U)

    def inner(carry, key_i):
        x, bs, bq = carry
        x, acc, h = _step(key_i, x, U, grad_U, eps, L)
        return (x, bs + x, bq + x * x), (acc, h)

    def outer(carry, keys_blk):
        x, tot, totq = carry
        z = jnp.zeros_like(x)
        (x, bs, bq), (accs, hs) = jax.lax.scan(inner, (x, z, z), keys_blk)
        return (x, tot + bs, totq + bq), (x, accs, hs)

    keys = jax.random.split(key, n_iters).reshape(n_out, thin, -1)
    (xf, tot, totq), (snaps, accs, hs) = jax.lax.scan(
        outer, (x0, jnp.zeros_like(x0), jnp.zeros_like(x0)), keys)
    mean = tot / n_iters
    var = totq / n_iters - mean * mean
    return mean, var, snaps, accs.reshape(-1), hs.reshape(-1)


def main():
    res = int(os.environ.get("CS_RES", "64"))
    n_iters = int(os.environ.get("CS_ITERS", "3000"))
    thin = int(os.environ.get("CS_THIN", "30"))
    L, eps = 4, 0.15
    print(f"=== B.2 streaming accumulator gate: RES={res}, n_iters={n_iters}, thin={thin} ===",
          flush=True)

    # analytic anisotropic Gaussian: U = 0.5 * sum(w * x^2), so the target is exactly known and the
    # accumulator is the only thing under test
    rng = onp.random.default_rng(0)
    w = jnp.asarray(onp.exp(rng.normal(scale=0.3, size=(res, res, res))))

    def U(x):
        return 0.5 * jnp.sum(w * x * x)

    x0 = jnp.asarray(rng.normal(size=(res, res, res)) / onp.sqrt(onp.asarray(w)))
    key = jax.random.PRNGKey(7)

    t0 = time.time()
    xs, accs_a, hs_a = jax.jit(run_chain_stacked, static_argnums=(2, 4, 5))(
        key, x0, U, eps, L, n_iters)
    mean_ref = jnp.mean(xs, axis=0)
    var_ref = jnp.var(xs, axis=0)
    t_stacked = time.time() - t0
    print(f"  stacked:   {t_stacked:.1f}s   xs shape {tuple(xs.shape)} = "
          f"{xs.size*8/2**30:.3f} GiB", flush=True)

    t0 = time.time()
    mean_s, var_s, snaps, accs_b, hs_b = jax.jit(
        run_chain_streaming, static_argnums=(2, 4, 5, 6))(key, x0, U, eps, L, n_iters, thin)
    t_stream = time.time() - t0
    print(f"  streaming: {t_stream:.1f}s   snapshots {tuple(snaps.shape)} = "
          f"{snaps.size*8/2**30:.3f} GiB", flush=True)

    dm = float(jnp.max(jnp.abs(mean_s - mean_ref)))
    rm = dm / float(jnp.max(jnp.abs(mean_ref)))
    dv = float(jnp.max(jnp.abs(var_s - var_ref)))
    rv = dv / float(jnp.max(jnp.abs(var_ref)))
    da = float(jnp.max(jnp.abs(accs_a - accs_b)))
    print(f"\n  mean:  max|diff| = {dm:.3e}   relative = {rm:.3e}", flush=True)
    print(f"  var:   max|diff| = {dv:.3e}   relative = {rv:.3e}", flush=True)
    print(f"  accept flags identical: {da == 0.0}   (same keys -> same trajectory)", flush=True)
    print(f"  acceptance = {float(jnp.mean(accs_b)):.4f}", flush=True)
    n_seq = onp.sqrt(n_iters) * 2.22e-16
    n_tree = (onp.sqrt(thin) + onp.sqrt(n_iters // thin)) * 2.22e-16
    print(f"\n  float64 summation floors: sequential ~{n_seq:.2e}, depth-2 tree ~{n_tree:.2e}",
          flush=True)
    ok = rm < 1e-14
    print(f"  >>> B2g {'PASS' if ok else 'FAIL'}: relative mean error {rm:.3e} vs gate 1e-14",
          flush=True)

    # memory, by this project's established compile-time technique
    print(f"\n=== compiled memory ===", flush=True)
    for nm, fn, args, static in (
            ("stacked", run_chain_stacked, (key, x0, U, eps, L, n_iters), (2, 4, 5)),
            ("streaming", run_chain_streaming, (key, x0, U, eps, L, n_iters, thin), (2, 4, 5, 6))):
        try:
            m = jax.jit(fn, static_argnums=static).lower(*args).compile().memory_analysis()
            print(f"  {nm:>10}: output {m.output_size_in_bytes/2**30:.3f} GiB   "
                  f"temp {m.temp_size_in_bytes/2**30:.3f} GiB", flush=True)
        except Exception as e:
            print(f"  {nm:>10}: memory_analysis unavailable ({type(e).__name__})", flush=True)
    print(f"\n  At the target RES=128/3000 the stacked output alone would be "
          f"{3000*128**3*8/2**30:.1f} GiB; streaming at thin={thin} emits "
          f"{3000//thin*128**3*8/2**30:.2f} GiB.", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
