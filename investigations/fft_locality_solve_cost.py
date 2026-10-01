"""Section B of `fft_locality_heft.py`, standalone: what does replacing the one remaining
inverse-Laplacian FFT with this project's own local hyperbolic relaxation cost, and buy?

Run alone because at RES=512 section A's ~20 mesh-sized arrays leave no room for it.
"""
import os, time
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from hyppm import driver, hyperbolic

RES = int(os.environ.get("LOC_RES", 512)); BOX = float(os.environ.get("LOC_BOX", 1000.0))
CS = 1.0


def main():
    dx = BOX / RES
    kx = 2 * onp.pi * onp.fft.fftfreq(RES, d=dx)
    kmag = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2
                    + (2 * onp.pi * onp.fft.rfftfreq(RES, d=dx))[None, None, :] ** 2)
    rng = onp.random.default_rng(3)
    src = jnp.asarray(rng.normal(scale=0.05, size=(RES,) * 3)); src = src - jnp.mean(src)
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX))
    deta = float(hyperbolic.max_stable_deta(dx, CS))
    exact = driver.fft_poisson_solve(src, BOX)
    Bk = onp.asarray(jnp.fft.rfftn(exact))

    def kb(A, kmax=0.3, nb=12):
        ke = onp.logspace(onp.log10(2 * onp.pi / BOX), onp.log10(kmax), nb + 1)
        r1 = p1 = 0.0
        for i in range(nb):
            m = (kmag >= ke[i]) & (kmag < ke[i + 1])
            if m.sum() < 6:
                continue
            pa = onp.sum(abs(A[m]) ** 2); pb = onp.sum(abs(Bk[m]) ** 2)
            cx = onp.sum((A[m] * onp.conj(Bk[m])).real)
            r1 = max(r1, abs(1 - cx / onp.sqrt(pa * pb))); p1 = max(p1, abs(pa / pb - 1))
        return r1, p1

    for _ in range(2):
        t0 = time.time(); r = driver.fft_poisson_solve(src, BOX); jax.block_until_ready(r)
    tf = time.time() - t0
    print(f"=== inverse Laplacian at RES={RES}, BOX={BOX:.0f}, dx={dx:.4f} ===")
    print(f"  fft_poisson_solve: {tf*1e3:8.1f} ms")
    jr = jax.jit(lambda m: driver.field_subcycle(jnp.zeros_like(src), jnp.zeros_like(src),
                                                 src, dx, deta, CS, tau, m)[0],
                 static_argnums=0)
    ms = [int(x) for x in os.environ.get("LOC_MS", "250,500,1000,2000").split(",")]
    for m in ms:
        phi = jr(m); jax.block_until_ready(phi)
        t0 = time.time(); phi = jr(m); jax.block_until_ready(phi); tr = time.time() - t0
        r1, p1 = kb(onp.asarray(jnp.fft.rfftn(phi)))
        print(f"  relax m={m:5d} ({CS*deta*m/BOX:5.2f} box crossings): "
              f"max(1-r)={r1:.2e}  max|P_ratio-1|={p1:.4f}  {tr*1e3:8.1f} ms "
              f"({tr/tf:6.1f}x the FFT)")
        del phi


if __name__ == "__main__":
    main()
