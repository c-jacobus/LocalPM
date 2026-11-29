"""Nested tier boxes as ONE model (DIFFPM_DESIGN.md 14.2; user 2026-11-22: "Continue with the nested boxes").

A list of tiers, coarse to fine. Tier 0 is a periodic box at its own spacing. Every further tier is a box of HALF its parent's spacing
that lies inside its parent's box; it is the existing engine on a periodic frame ("periodic only as bookkeeping"), made right in its
interior by three things that come from its parent:

  * its NOISE:  eps_child = wavelet.synthesize(c = the parent's noise on the child's box, [d = the child's own detail coefficients])
                so restrict(eps_child) IS the parent's noise there: one universe, and a unit Gaussian prior on every parameter;
  * its LONG BAND (irlevel, HYPPM_IC_IR_EXT): delta / phi from the parent's noise restricted to the child's IR lattice, phi_2 from the
                parent's own coarse 2LPT source (x 2^(3/2) per level of spacing difference), cropped to the child's box and TAPERED
                to zero at its faces (irlevel.taper_box);
  * no box-mean removal (the engine does that under HYPPM_IC_IR_EXT).

Parameters: P[0] = tier 0's white noise (its whole box); P[i] = tier i's detail coefficients (7, n_i / 2, n_i / 2, n_i / 2).
forward(P) -> per tier (tracer field, matter field); vjp(cts) -> per tier parameter gradients of sum_i <ct_i, field_i>. The gradient
is EXACT for this forward: the glue between tiers is plain JAX (its VJP is autodiff), the engines' adjoints are their own, and the
two cross-tier cotangents enter through fftfree_ic_chunked.IR_EXT (out of the child) and EXTRA["g2_ct"] (into the parent).

What a tier's output is good for: its box minus an APRON at its faces (~250-300 Mpc/h at the 512 tier, DIFFPM_DESIGN.md 14.1); the
caller masks the apron and the part of a parent's box covered by a child's science region.

All tiers live in this process (hyppm.settings scopes: each tier has its own instances of the engine's modules). The engines run one
after another; for several GPUs / nodes each tier's own mosaic is what is distributed (LH_TRANSPORT=mpi), not this glue.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as onp

TAPER_CELLS = 12                    # coarse cells (4 dx of the child) over which the external IR fields fall to zero at the child's faces


@dataclass
class TierSpec:
    n_per_gpc: int                  # 512 | 256 | 128
    core: int                       # tile core (cells)
    tiles: int = 1                  # tiles per side (the box is tiles * core cells, cubic)
    buffer: int = 16
    ghost: int = 16
    offset: tuple = (0, 0, 0)       # the box's origin in its PARENT's cells (multiples of 16)
    env: dict = field(default_factory=dict)        # extra engine settings of this tier


class Nested:
    def __init__(self, specs, tracer="none", ir=2, ks=0.05, ir_lev=1, taper=TAPER_CELLS, devices=1, grid=None, verbose=True, park=None, warm=True, crop_ir=0, snapshot=None):
        # snapshot = a_end: every tier is the flat-sky SNAPSHOT forward at that epoch (hyppm/lightcone/snapshot_overrides.py: no light-shell
        #   crossing, every particle at the final state), in the run's OWN cosmology (the override's Abacus switch is set to a no-op).
        # warm=False: no warm-up pass at build (a forward + gradient of the whole box: not affordable for very large tiers; the
        #   caller then makes each tier's first call itself, see investigations/onion_forward.py). crop_ir = m > 0: the long band of a
        #   child is prolonged from its IR lattice on the child's box + m IR cells only (not on the parent's whole box: 3 x 8 GiB on
        #   the device for a 512-tier child in a 2560^3 parent); same values inside (gated).
        self.crop_ir = int(crop_ir)
        self.demean_phi = os.environ.get("NESTED_DEMEAN_PHI", "1") == "1"
        self.chain = os.environ.get("NESTED_CHAIN", "1") == "1"       # 0 = the pre-2026-11-23 glue (a child sees its parent's noise only)
        # park: None = each tier's memory planner decides (it sizes the tier as if ALONE on the device: fine on an 80 GiB card at the
        # tested layouts, but two tiers of 8 C = 256 tiles each chose "resident" on a 40 GiB card and the gradient ran out of memory);
        # True = every tier parks its lightcone caches in pinned host memory (LH_LCCACHE_PARK=1, exact); False = never.
        import jax
        self.taper = int(taper)
        from hyppm import settings
        self.x64 = bool(jax.config.jax_enable_x64)
        self.tiers = []
        for i, sp in enumerate(specs):
            if i:
                assert specs[i - 1].n_per_gpc * 2 == sp.n_per_gpc, "each tier halves its parent's spacing"
                assert all(o % 16 == 0 for o in sp.offset), sp.offset
            env = dict(HYPPM_PHYSICS="diffpm", CH_DX=repr(1000.0 / sp.n_per_gpc), LH_LR="lptbc", LH_IC="fftfree", LH_NCH=str(sp.tiles),
                       LH_NZ=str(sp.tiles), LH_NDEV=str(devices), LH_TRACER=tracer, CH_GHOST=str(sp.ghost),
                       HYPPM_IC_IR_EXT="1" if i else "0")
            if i:                                              # a nested tier: the IR level, fed from outside
                env.update(HYPPM_IC_IR=str(ir), HYPPM_IC_IR_KS=repr(ks), HYPPM_IC_IR_LEV=str(ir_lev))
            if park is not None:
                env["LH_LCCACHE_PARK"] = "1" if park else "0"
            env.update(sp.env)
            if self.tiers or "hyppm.lightcone.lightcone_hmc_mosaic" in sys.modules:
                assert self.tiers, "the engine was imported before Nested configured it"
                settings.new_scope()
            settings.activate(env, f"nested.tier{i}")
            import jax.numpy as jnp
            if self.x64:                                      # float64 gates: the engine's working dtypes are module constants
                from hyppm.lightcone import chunk_hmc_mosaic as _CM
                _CM.DT = jnp.float64
            from hyppm.ic import fftfree_ic_chunked as FIC
            if self.x64:
                FIC.DT = jnp.float64
            from hyppm.lightcone import dist as DI
            DI.init()                                          # LH_DIST=1 LH_TRANSPORT=mpi in the environment: MPI ranks, one GPU each
            from hyppm.lightcone import lightcone_hmc_mosaic as LH
            if snapshot is not None:
                from hyppm.lightcone import snapshot_overrides as SO
                from hyppm.inference import heft_common as hc
                SO.ABACUS_C000 = {k_: hc.QUIJOTE_COSMO_KWARGS[k_] for k_ in SO.ABACUS_C000}     # this run's cosmology: amplitude scale 1
                SO.A_SNAP = float(snapshot)
                _ap = SO.apply()
                assert abs(_ap["s_amp"] - 1.0) < 1e-12, _ap
            frame = None
            nglob = sp.tiles * sp.core
            if DI.NPROC > 1:
                # several processes: every rank builds EVERY tier, each tier's mosaic sharded over all ranks by the same process grid
                # (shard.BlockFrame). With concentric boxes and an even grid a rank's block of a child lies inside its own block of the
                # parent, so the cross-tier glue stays rank-local; the long band needs only arrays every rank already holds whole.
                from hyppm.lightcone import shard as SH
                g_ = tuple(grid) if grid is not None else SH.block_grid((sp.tiles,) * 3, DI.NPROC)
                assert g_ is not None and int(onp.prod(g_)) == DI.NPROC, (g_, DI.NPROC)
                coord = (DI.RANK // (g_[1] * g_[2]), (DI.RANK // g_[2]) % g_[1], DI.RANK % g_[2])
                frame = SH.BlockFrame((nglob,) * 3, g_, coord, FIC.e1_for(sp.buffer, LH.M.GHOST) + FIC.HF)
            M = LH.build(sp.core, sp.buffer, 0, frame=frame)
            shape = tuple(int(v) for v in M["shape"])
            assert shape[0] == shape[1] == shape[2] == nglob, shape
            t = dict(spec=sp, env=env, LH=LH, FIC=FIC, M=M, n=shape[0], dx=float(LH.DX), DT=LH.DT, frame=frame, DI=DI,
                     own_o=(0, 0, 0) if frame is None else (frame.x0, frame.y0, frame.z0),
                     own_n=shape if frame is None else tuple(frame.oshape))
            self.mp = frame is not None
            if i:
                assert FIC.IR_EXT["on"]
                t["irrec"] = FIC.load_fits(t["dx"])["ir"]
                assert t["irrec"].get("c2_band"), "the nested tier's fits need the psi_2 IR split (built after 2026-11-21)"
            # run this tier once NOW, in its own scope: the engine imports some modules lazily at call time
            if warm:
                self._warm(t, i)
            t["scope"] = settings.capture()
            self.tiers.append(t)
            if verbose:
                print(f"[nested] tier {i}: {sp.n_per_gpc} per Gpc/h, box {shape[0]}^3 cells = {shape[0] * t['dx']:.0f} Mpc/h, "
                      f"{sp.tiles}^3 tiles of {sp.core} + {sp.buffer} + {sp.ghost}" + (f", at {sp.offset} of its parent" if i else ""), flush=True)
        self._glue = {}
        self.last = None

    # ---- shapes
    def param_shapes(self):
        """the shapes of the parameters THIS process holds (its owned blocks; the whole boxes with one process)."""
        return [tuple(t["own_n"]) if i == 0 else (7,) + tuple(v // 2 for v in t["own_n"]) for i, t in enumerate(self.tiers)]

    def param_origins(self):
        """where this process's blocks sit in the global parameter arrays (tier 0: fine cells; children: detail-lattice cells)."""
        return [tuple(t["own_o"]) if i == 0 else tuple(v // 2 for v in t["own_o"]) for i, t in enumerate(self.tiers)]

    def _warm(self, t, i):
        import jax
        import jax.numpy as jnp
        if i:
            c = t["n"] // 4
            t["FIC"].IR_EXT["fields"] = (onp.zeros((c,) * 3, onp.float32), onp.zeros((c,) * 3, onp.float32))
            t["FIC"].IR_EXT["fields2"] = onp.zeros((c,) * 3, onp.float32)
        e = jax.random.normal(jax.random.PRNGKey(0), tuple(t["own_n"]), t["DT"])
        if t["frame"] is not None:
            e = onp.asarray(e)                                 # sharded frames: the engine takes the owned block from the host
        ic = t["M"]["ic_stage"](e)
        t["lw"] = int(round(onp.log2(t["n"] / ic[1]["glo"].shape[0])))     # coif3 levels from the fine grid to the IC's W grid
        g, m, cache = t["M"]["forward"](e, keep=True, ic=ic)
        t["M"]["grad_through"](e, jnp.zeros_like(g), cache)
        del ic, g, m, cache

    def _enter(self, i):
        from hyppm import settings
        settings.restore(self.tiers[i]["scope"])

    # ---- the glue between a parent p and its child i (pure JAX; its VJP is autodiff)
    def _glue_fns(self, i):
        if i in self._glue:
            return self._glue[i]
        import jax
        import jax.numpy as jnp
        from hyppm.ic import wavelet as wv, restriction as rs, irlevel as il
        p, c = self.tiers[i - 1], self.tiers[i]
        ir = c["irrec"]
        off = tuple(int(v) for v in c["spec"].offset)
        nc, np_ = c["n"], p["n"]
        DT = c["DT"]
        assert nc % 2 == 0 and all(o + nc // 2 <= np_ for o in off), "the child's box must lie inside its parent's"
        # the child's IR lattice is 16 dx_child = 8 dx_parent: 3 levels below the parent's fine grid, 1 below its coarse grid
        lir = int(ir["levels_ir"])                             # the child's IR lattice: 4 * 2^lir dx_child = 2^(1 + lir) dx_parent
        fir = 2 ** (1 + lir)
        shape_ir = (np_ // fir,) * 3
        assert np_ % fir == 0
        assert "lw" in p, "the parent tier has not run yet (warm=False: set tier['lw'] from its first IC stage)"
        lev_glo = 1 + lir - p["lw"]                            # from the parent's W grid (2^lw dx_parent; 512: 4, 256: 2, 128: 1 dx)
        lev_g2 = lir - 1                                       # from the parent's F = 4 grid (4 dx_parent = 8 dx_child)
        assert lev_glo >= 0 and lev_g2 >= 0, ("the child's IR lattice must not be finer than the parent's coarse grids", lir, p["lw"])
        sd, sp_ = il.symbols_box(shape_ir, ir)
        s2 = il.symbol2_box(shape_ir, ir)
        # A parent that is itself nested (2026-11-23, DIFFPM_DESIGN.md sec 20: found on the 4-tier onion as a uniform density offset of
        # a grandchild = the mean overdensity of the parent's box). The parent's NOISE holds only the modes of its own periodic box; the
        # modes longer than that box reach the parent through ITS external long band L_p = S_p T * noise. So the child's long band is
        #     L_c = S_c T * noise = L_p (the parent's external fields, interpolated to the child's coarse grid)
        #                         + (S_c - S_p) T * (the parent's noise on its periodic box)        [k_s,c >= k_s,p]
        # -- the second term has no k -> 0 part, so the parent box's periodicity only reaches ~1 / k_s,p from the parent's faces.
        ir_p = p.get("irrec") if (i - 1) > 0 and self.chain else None
        if ir_p is not None:
            assert ir["k_s"] >= ir_p["k_s"] * (1 - 1e-9), ("a child's split scale must not be longer than its parent's", ir["k_s"], ir_p["k_s"])
            irq = dict(ir, k_s=ir_p["k_s"], order=ir_p.get("order", 1))
            sdq, spq = il.symbols_box(shape_ir, irq)
            sd, sp_, s2 = sd - sdq, sp_ - spq, s2 - il.symbol2_box(shape_ir, irq)
        # the parent's external fields live on its coarse grid (4 dx_parent) over its box; the child's coarse grid is 2 dx_parent
        pc0 = [off[a_] // 4 - 8 for a_ in range(3)]
        pcn = (nc // 4) // 2 + 16
        pidx = [jnp.asarray((pc0[a_] + onp.arange(pcn)) % (np_ // 4)) for a_ in range(3)]
        assert all(o % 4 == 0 for o in off)

        def from_parent_ext(x):
            xc = x[pidx[0][:, None, None], pidx[1][None, :, None], pidx[2][None, None, :]]
            return rs.prolong_dual(xc, ir["filt"], 1, (2 * pcn,) * 3)[16:16 + cn, 16:16 + cn, 16:16 + cn]
        cdt = jnp.complex128 if self.x64 else jnp.complex64
        sd, sp_, s2 = (jnp.asarray(v, DT) for v in (sd, sp_, s2))
        csh_parentbox = (2 * np_ // 4,) * 3                    # the child's coarse grid (4 dx_child) over the PARENT's box
        co = tuple(2 * o // 4 for o in off)
        cn = nc // 4
        w1 = onp.ones(cn)
        NT = self.taper
        tt = (onp.arange(NT) + 0.5) / NT
        w1[:NT] = tt * tt * (3 - 2 * tt)
        w1[-NT:] = w1[:NT][::-1]
        taper = jnp.asarray(w1[:, None, None] * w1[None, :, None] * w1[None, None, :], DT)
        assert cn >= 2 * NT, "the child's box is too small for the taper"

        def noise(eps_p, d):
            cpar = eps_p[off[0]:off[0] + nc // 2, off[1]:off[1] + nc // 2, off[2]:off[2] + nc // 2]
            return wv.synthesize(cpar, [d])

        def root(glo_p, g2_p, sd_, sp__, s2_, tap, ext=None):
            # glo_p: the parent's noise on ITS W grid (its IC's own restricted noise, `glo`): restricted the rest of the way to the
            # child's IR lattice (8 dx_parent); g2_p: the parent's 2LPT source on its F = 4 grid, one level above that lattice
            e_ir = rs.restrict(glo_p, ir["filt"], lev_glo).astype(DT) if lev_glo else glo_p.astype(DT)
            e2_ir = (2.0 ** 1.5 * (rs.restrict(g2_p, ir["filt"], lev_g2) if lev_g2 else g2_p)).astype(DT)
            fe, f2 = jnp.fft.rfftn(e_ir).astype(cdt), jnp.fft.rfftn(e2_ir).astype(cdt)
            inv = lambda f_: jnp.fft.irfftn(f_, s=shape_ir)
            if self.crop_ir:
                # the IR-lattice fields on the child's box + a margin (periodic take), prolonged as their own periodic box: exact in
                # the child's box as long as the margin exceeds the prolongation's reach (its wrap error stays in the margin)
                fc = 2 ** lir                                  # child coarse cells (4 dx_child) per IR cell
                mg = self.crop_ir
                a0 = [co[a_] // fc - mg for a_ in range(3)]
                na = -(-(cn // fc + 2 * mg + (1 if any(co[a_] % fc for a_ in range(3)) else 0)) // 2) * 2
                idx = [jnp.asarray((a0[a_] + onp.arange(na)) % shape_ir[a_]) for a_ in range(3)]
                crop = lambda x: x[idx[0][:, None, None], idx[1][None, :, None], idx[2][None, None, :]]
                o_ = [co[a_] - a0[a_] * fc for a_ in range(3)]
                up = lambda o: rs.prolong_dual(crop(o).astype(DT), ir["filt"], ir["levels_ir"], (na * fc,) * 3)
                cut = lambda a: a[o_[0]:o_[0] + cn, o_[1]:o_[1] + cn, o_[2]:o_[2] + cn]
            else:
                up = lambda o: rs.prolong_dual(o.astype(DT), ir["filt"], ir["levels_ir"], csh_parentbox)
                cut = lambda a: a[co[0]:co[0] + cn, co[1]:co[1] + cn, co[2]:co[2] + cn]
            own = (cut(up(inv(fe * sd_))), cut(up(inv(fe * sp__))), cut(up(inv(f2 * s2_))))
            if ext is not None:
                own = tuple(o_ + from_parent_ext(e_.astype(DT)) for o_, e_ in zip(own, ext))
            # The taper multiplies the fields themselves, and a POTENTIAL's constant over the child's box is arbitrary: with modes longer
            # than the box (the chain) that constant is large (-1300 (Mpc/h)^2 on the onion's 2048 tier) and phi grad(taper) became a
            # ~58 Mpc/h displacement spike in the taper zone -- the outer two tile layers of that tier were wrong (2026-11-23). The two
            # potentials' box means are removed before the taper (linear: the VJP follows); the density field keeps its mean.
            if self.demean_phi:
                own = (own[0], own[1] - jnp.mean(own[1]), own[2] - jnp.mean(own[2]))
            return tuple(o_ * tap for o_ in own)

        if self.mp:
            # several processes: the child's owned noise block from this rank's blocks (wavelet_params on the child's frame: coefficient
            # halos by the run's transport). The parent's noise under it is this rank's own block of the parent.
            from hyppm.ic import wavelet_params as WPm
            wp = WPm.WaveletParams(c["frame"], 1, dtype=DT)
            lo = tuple(off[a_] + c["own_o"][a_] // 2 - p["own_o"][a_] for a_ in range(3))
            m_ = tuple(v // 2 for v in c["own_n"])
            assert all(l_ >= 0 and l_ + mm <= po for l_, mm, po in zip(lo, m_, p["own_n"])), (
                "a rank's block of the child must lie inside its own block of the parent (concentric boxes, even process grid)", lo, m_, p["own_n"])
            sl = tuple(slice(l_, l_ + mm) for l_, mm in zip(lo, m_))

            def nz(eps_p, d):
                return wp.to_eps(onp.asarray(eps_p)[sl], [onp.asarray(d)])

            def nz_T(eps_p, d, g):
                gc, gd = wp.to_coef_grad(onp.asarray(g))
                gp = onp.zeros(tuple(p["own_n"]), onp.asarray(gc).dtype)
                gp[sl] = onp.asarray(gc)
                return gp, onp.asarray(gd[0])
            rt, rt_T = self._rt_pair(root, sd, sp_, s2, taper, ir_p is not None)
            self._glue[i] = (nz, nz_T, rt, rt_T)
            return self._glue[i]
        nz = jax.jit(noise)
        nz_T = jax.jit(lambda eps_p, d, g: jax.vjp(noise, eps_p, d)[1](g))
        rt, rt_T = self._rt_pair(root, sd, sp_, s2, taper, ir_p is not None)
        self._glue[i] = (nz, nz_T, rt, rt_T)
        return self._glue[i]

    @staticmethod
    def _rt_pair(root, sd, sp_, s2, taper, chained):
        """(rt, rt_T): the long band of a child from its parent's (coarse noise, coarse 2LPT source[, external fields]) and its VJP.
        chained: the parent is itself nested -- a third argument, the parent's three external fields; rt_T then returns their
        cotangents as a third output."""
        import jax
        if not chained:
            rt = jax.jit(lambda a, b, e=None: root(a, b, sd, sp_, s2, taper))
            rt_T = jax.jit(lambda a, b, cts, e=None: jax.vjp(lambda x, y: root(x, y, sd, sp_, s2, taper), a, b)[1](cts) + (None,))
            return rt, rt_T
        rt = jax.jit(lambda a, b, e: root(a, b, sd, sp_, s2, taper, e))
        rt_T = jax.jit(lambda a, b, cts, e: jax.vjp(lambda x, y, z: root(x, y, sd, sp_, s2, taper, z), a, b, e)[1](cts))
        return rt, rt_T

    def _parent_ext(self, i, st=None):
        """the external long-band fields of tier i's PARENT (None for a root parent / NESTED_CHAIN=0): what it was given, as device arrays."""
        if i - 1 <= 0 or not self.chain:
            return None
        import jax.numpy as jnp
        pt = self.tiers[i - 1]
        fe = st[i - 1]["ext"] if st is not None else tuple(pt["FIC"].IR_EXT["fields"]) + (pt["FIC"].IR_EXT["fields2"],)
        return tuple(jnp.asarray(onp.asarray(v), pt["DT"]) for v in fe)

    # ---- forward / gradient
    def forward(self, P, keep=True):
        """P: per tier parameters (see the module docstring). -> [(tracer field, matter field)] per tier; keeps what vjp needs."""
        import jax.numpy as jnp
        st = []
        eps = None
        for i, t in enumerate(self.tiers):
            self._enter(i)
            DT = t["DT"]
            if i == 0:
                eps = onp.asarray(P[0], onp.float32 if not self.x64 else onp.float64) if self.mp else jnp.asarray(P[0], DT)
                rec = dict(eps=eps)
            else:
                nz, _, rt, _ = self._glue_fns(i)
                par = st[i - 1]
                e_par = par["eps"]
                glo_par, g2_par = jnp.asarray(par["icc"]["glo"], DT), jnp.asarray(par["icc"]["g2"], DT)
                d = onp.asarray(P[i]) if self.mp else jnp.asarray(P[i], DT)
                eps = nz(e_par, d)
                ext_par = self._parent_ext(i)
                f = rt(glo_par, g2_par, ext_par)
                t["FIC"].IR_EXT["fields"] = (onp.asarray(f[0]), onp.asarray(f[1]))
                t["FIC"].IR_EXT["fields2"] = onp.asarray(f[2])
                rec = dict(eps=eps, d=d, g2_par=g2_par, glo_par=glo_par, ext_par=ext_par, ext=tuple(onp.asarray(v) for v in f))
            ic = t["M"]["ic_stage"](eps)
            rec["icc"] = ic[1]
            g, m, cache = t["M"]["forward"](eps, keep=True, ic=ic)
            rec.update(g=g, m=m, cache=cache if keep else None)
            st.append(rec)
        self.last = st if keep else None
        return [(r["g"], r["m"]) for r in st]

    def vjp(self, cts):
        """cts: per tier cotangent of its tracer field (None = zero). -> per tier parameter gradients, for the LAST forward."""
        import jax.numpy as jnp
        st = self.last
        assert st is not None, "call forward(P) first"
        n = len(self.tiers)
        add_eps = [None] * n                                   # cotangents the children send to a tier's noise (wavelet synthesis),
        add_glo = [None] * n                                   # ... its coarse noise and its coarse 2LPT source (the long band)
        add_g2 = [None] * n
        add_ext = [None] * n                                   # ... and its external long-band fields (a nested parent: the chain)
        grads = [None] * n
        for i in reversed(range(n)):
            t, r = self.tiers[i], st[i]
            self._enter(i)
            DT = t["DT"]
            ct = jnp.zeros_like(r["g"]) if cts[i] is None else (onp.asarray(cts[i]) if self.mp else jnp.asarray(cts[i], DT))
            t["FIC"].EXTRA["g2_ct"] = None if add_g2[i] is None else onp.asarray(add_g2[i])
            t["FIC"].EXTRA["glo_ct"] = None if add_glo[i] is None else onp.asarray(add_glo[i])
            if i:
                f = r["ext"]                                              # the same fields as the forward (the IC adjoint may re-read them)
                t["FIC"].IR_EXT["fields"] = (onp.asarray(f[0]), onp.asarray(f[1]))
                t["FIC"].IR_EXT["fields2"] = onp.asarray(f[2])
                t["FIC"].IR_EXT["ct"] = t["FIC"].IR_EXT["ct2"] = None
            ge = t["M"]["grad_through"](r["eps"], ct, r["cache"])
            ge = onp.asarray(ge) if self.mp else jnp.asarray(ge, DT)
            t["FIC"].EXTRA["g2_ct"] = t["FIC"].EXTRA["glo_ct"] = None
            if add_eps[i] is not None:
                ge = ge + add_eps[i]
            if i == 0:
                grads[0] = ge
            else:
                _, nz_T, _, rt_T = self._glue_fns(i)
                e_par = st[i - 1]["eps"]
                g_par, grads[i] = nz_T(e_par, r["d"], ge)
                ca, cb = t["FIC"].IR_EXT["ct"]
                c2 = t["FIC"].IR_EXT["ct2"]
                z = jnp.zeros((t["n"] // 4,) * 3, DT)
                cts_ = [jnp.asarray(onp.asarray(ca), DT), jnp.asarray(onp.asarray(cb), DT), z if c2 is None else jnp.asarray(onp.asarray(c2), DT)]
                if add_ext[i] is not None:                 # this tier's external fields also fed its children's long bands
                    cts_ = [a_ + b_ for a_, b_ in zip(cts_, add_ext[i])]
                g_glo, g_g2, g_ext = rt_T(r["glo_par"], r["g2_par"], tuple(cts_), r["ext_par"])
                acc = lambda old, new: new if old is None else old + new
                if g_ext is not None:
                    add_ext[i - 1] = g_ext if add_ext[i - 1] is None else tuple(a_ + b_ for a_, b_ in zip(add_ext[i - 1], g_ext))
                add_eps[i - 1], add_glo[i - 1], add_g2[i - 1] = acc(add_eps[i - 1], g_par), acc(add_glo[i - 1], g_glo), acc(add_g2[i - 1], g_g2)
        return grads

    # ---- what each tier's output is used for
    def masks(self, apron_mpc=300.0, ramp_mpc=0.0):
        """per tier: the weight (0 .. 1) of each output cell in a likelihood -- 1 on the tier's SCIENCE region. A nested tier's science
        region is its box minus the apron at its faces; a parent gives up the part its child's science region covers. ramp_mpc > 0
        replaces the hard edges by a smoothstep of that width (inside the science region), for windowed k-space diagnostics."""
        def prof(n, dx, lo_mpc, ramp):
            i = (onp.arange(n) + 0.5) * dx
            d = onp.minimum(i, n * dx - i) - lo_mpc              # distance inside the science region along one axis
            if ramp <= 0:
                return (d >= 0).astype(onp.float32)
            t = onp.clip(d / ramp, 0.0, 1.0)
            return (t * t * (3 - 2 * t)).astype(onp.float32)
        ap = list(apron_mpc) if isinstance(apron_mpc, (list, tuple)) else [apron_mpc] * len(self.tiers)   # per tier, or one for all
        out = []
        for i, t in enumerate(self.tiers):
            n, dx = t["n"], t["dx"]
            w1 = prof(n, dx, ap[i] if i else 0.0, ramp_mpc if i else 0.0)
            out.append(w1[:, None, None] * w1[None, :, None] * w1[None, None, :])
        for i in range(1, len(self.tiers)):                      # the parent's cells under the child's science region
            c, p = self.tiers[i], self.tiers[i - 1]
            off, m = c["spec"].offset, c["n"] // 2
            cw = prof(c["n"], c["dx"], ap[i], ramp_mpc)
            cw = cw.reshape(m, 2).mean(1)                        # on the parent's cells
            sub = cw[:, None, None] * cw[None, :, None] * cw[None, None, :]
            sl = tuple(slice(o, o + m) for o in off)
            out[i - 1][sl] = out[i - 1][sl] * (1.0 - sub)
        return out

    def loss_and_grad(self, P, data, sigma, weights=None):
        """Gaussian data term over every tier's science region: L = sum_i 0.5 sum w_i ((field_i - data_i) / sigma_i)^2 and dL/dP.
        data / sigma / weights: per tier (sigma a scalar or an array; weights default to masks()). The prior on P is the caller's
        (unit Gaussian per coefficient; for a MAP use LIGHTCONE_MAP_RUNBOOK.md's draw-centred form)."""
        import jax.numpy as jnp
        w = self.masks() if weights is None else weights
        out = self.forward(P)
        L, cts = 0.0, []
        for i, o in enumerate(out):
            r = (o[0] - jnp.asarray(data[i], o[0].dtype)) / jnp.asarray(sigma[i], o[0].dtype)
            wi = jnp.asarray(w[i], o[0].dtype)
            L = L + 0.5 * float(jnp.sum(wi * r * r, dtype=jnp.float64 if self.x64 else jnp.float32))
            cts.append(wi * r / jnp.asarray(sigma[i], o[0].dtype))
        return L, self.vjp(cts)
