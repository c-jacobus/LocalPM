# Speed and accuracy audit of the production model vs LNCA (KALEIDO), FastPM, pmwd, COLA, COCA, map2map (2026-11-02)

**Question (user):** how does the current production forward model compare, in speed and accuracy, with LNCA (`~/KALEIDO`),
FastPM, pmwd, COLA, COCA and map2map -- from the literature, and run here on matched hardware wherever possible.

**Method.** One matched-IC benchmark, the 2026-10-14 harness extended (`investigations/bench_codes_matched_ic.py`, new `pos` /
`import` modes; `bench_map2map_matched_ic.py`; `bench_import_production_delta.py`; `slurm/bench_fastpm_cola{,_lcdm}.sbatch`;
figure `plot_bench_codes_audit.py` -> `figures/bench_codes_audit_pk_r.png`; record `results/bench_codes_matched_ic.json`):

* **Same linear field for every code**: Quijote fiducial #0's own phases (`delta_L = i k . psi_1`, spectral, unit growth; the
  emulators take the same `psi_1` directly), 1 Gpc/h, 512^3, z = 0. Absolute check of the field (CLAUDE.md READ FIRST): sigma_8
  0.8336 vs the band-limited 0.8340 (ratio 0.9995).
* **Same truth and the same analysis**: Quijote's z = 0 Gadget-III snapshot and every code's final particles go through the same CIC
  deposit + CIC-window deconvolution on the 512^3 mesh; `P/P_Q - 1` and `1 - r` aggregated per k-band over the WHOLE box
  (power and cross-power summed first, then the ratio). The production field was produced by the same analysis in
  `quijote_hr_matched_forward.py` (float32 on the GPU rather than float64: ~1e-6 per mode).
* **Same hardware class, warm timings**: one A100-80GB on the jupyter node (nid200277) for every GPU code, measured today
  (pmwd re-timed today: 4.8 / 16.6 s vs 4.7 / 15.7 s on 2026-10-14; the 10-14 record is kept); FastPM and its COLA mode on one
  Perlmutter CPU node (2 x 64-core Milan, 128 MPI ranks, `srun` wall including IC read and snapshot write). The emulators' and
  pmwd's gradients are with respect to their input field; ours is the full model's reversible adjoint.
* **Absolute check of every evolved field** (sigma, skewness, max of delta at dx = 1.95 Mpc/h) is in the second table: every row is a
  strongly non-Gaussian z = 0 field, none is the 37.8x-class failure.

**What "ours" is here.** Accuracy row: the production chunk dynamics (`quijote_hr_matched_forward.py` fid512 record
`b24_g8_convf_c512_lp2`: one C = 512 + 24 chunk with an 8-cell 2LPT ghost layer, `convf` force on the 1x mesh with the CIC long-range
source, 12 BullFrog steps uniform in D from 2LPT at a = 0.1, CIC). Speed row: the FULL production forward model on that chunk
(`bench_lc_chunk512_full.py`, `BENCH_TAG=_audit_2026-11-02{,_noprof}`): FFT-free IC synthesis from white noise + 2LPT + N-body +
lightcone crossing + HEFT painting, and its gradient, warm; peak 68.7 GiB. Forward 8.8 s today vs 7.4 s on the 2026-10-23 record at
identical settings (gradient 12.3 s both); not chased (profiling on or off makes no difference: 8.8 / 12.3 either way). Where the
forward's 8.8 s go (`LH_PROF=1` sections): lightcone chunk (dynamics + crossing + painting) 6.1 s, long-range windows 0.9 s, IC
synthesis 1.4 s; the gradient's 12.3 s: reverse N-body scan 8.0 s, IC adjoint 3.0 s, long-range adjoint 0.9 s.

## Measured on matched hardware (P / P_Quijote - 1, 1 - r per band; whole box)

| run | hardware | forward | gradient | k <= 0.1 | 0.1-0.3 | 0.3-0.5 | 0.5-1.0 | 1.0-1.61 |
|---|---|---|---|---|---|---|---|---|
| **HYP-PM, production** (2LPT z=9, 12 BullFrog, 1x, convf, CIC) | 1 A100-80GB | 8.8 s | 12.3 s | +0.1%, 3.7e-05 | -2.0%, 5.8e-04 | -6.7%, 2.3e-03 | -19.2%, 1.3e-02 | -41.5%, 6.0e-02 |
| pmwd, 16 steps, 1x | 1 A100-80GB | 4.9 s | 15.3 s | -1.0%, 6.3e-05 | -5.0%, 1.2e-03 | -11.7%, 5.6e-03 | -26.3%, 2.6e-02 | -49.2%, 9.7e-02 |
| pmwd, 63 steps (default), 1x | 1 A100-80GB | 9.9 s | 35.6 s | -0.8%, 5.5e-05 | -4.2%, 1.3e-03 | -10.4%, 5.9e-03 | -25.1%, 2.7e-02 | -48.8%, 1.0e-01 |
| JaxPM, 16 leapfrog steps, 1x | 1 A100-80GB | 4.3 s | -- | -6.4%, 1.7e-04 | -9.8%, 2.4e-03 | -16.4%, 9.4e-03 | -30.5%, 4.3e-02 | -51.6%, 1.4e-01 |
| JaxPM, 64 steps, 1x | 1 A100-80GB | 15.9 s | -- | -0.5%, 4.2e-05 | -2.5%, 6.6e-04 | -7.4%, 2.9e-03 | -21.6%, 1.8e-02 | -46.1%, 7.9e-02 |
| FastPM, 16 steps, 1x | 1 CPU node, 128 ranks | 46.5 s | -- | -0.0%, 3.5e-05 | -2.1%, 5.8e-04 | -7.2%, 2.6e-03 | -21.5%, 1.7e-02 | -46.0%, 7.6e-02 |
| FastPM, 10 steps, 2x (paper standard) | 1 CPU node | 77.0 s | -- | +0.1%, 4.3e-05 | -0.8%, 7.3e-04 | -3.2%, 2.8e-03 | -10.8%, 1.3e-02 | -26.5%, 5.4e-02 |
| FastPM, 40 steps, 2x | 1 CPU node | 236.7 s | -- | +0.3%, 4.0e-05 | +0.0%, 6.5e-04 | -1.4%, 2.4e-03 | -7.6%, 1.1e-02 | -23.0%, 4.8e-02 |
| FastPM `force_mode=cola`, 16 steps, 1x | 1 CPU node | 38.3 s | -- | +2.6%, 3.3e-03 | +13.8%, 1.3e-02 | +15.2%, 2.6e-02 | -14.8%, 8.3e-02 | -62.6%, 2.7e-01 |
| FastPM `force_mode=cola`, 10 steps, 2x | 1 CPU node | 78.8 s | -- | +3.4%, 3.7e-03 | +18.4%, 1.5e-02 | +26.8%, 2.9e-02 | +12.1%, 9.2e-02 | -26.2%, 2.6e-01 |
| FastPM `force_mode=cola`, growth LCDM, 16 steps, 1x | 1 CPU node | 41.7 s | -- | +0.1%, 3.6e-05 | -1.5%, 5.6e-04 | -6.1%, 2.5e-03 | -20.0%, 1.7e-02 | -44.5%, 7.5e-02 |
| FastPM `force_mode=cola`, growth LCDM, 10 steps, 2x | 1 CPU node | 72.4 s | -- | +0.6%, 4.0e-05 | +1.1%, 6.2e-04 | +0.1%, 2.3e-03 | -6.5%, 1.1e-02 | -22.6%, 4.9e-02 |
| map2map zdep emulator (Jamieson+ 2024), 64 crops fp16 | 1 A100-80GB | 18.5 s | 31.3 s | -0.1%, 5.0e-06 | +0.1%, 3.8e-05 | +0.6%, 2.0e-04 | +1.1%, 1.8e-03 | +0.9%, 9.4e-03 |
| LNCA / KALEIDO, apex 2026-08-06, 32 substeps | 1 A100-80GB | 639.9 s | 2079.2 s | +6.8%, 9.1e-05 | +3.7%, 1.5e-03 | -2.7%, 7.6e-03 | -17.0%, 4.2e-02 | -34.4%, 1.4e-01 |
| LNCA / KALEIDO, apex 2026-08-04 (control) | 1 A100-80GB | 675.0 s | -- | +4.4%, 1.4e-04 | +0.9%, 2.1e-03 | -5.0%, 8.9e-03 | -17.7%, 4.5e-02 | -32.7%, 1.5e-01 |

**Absolute check of every evolved field** (the standing rule: never a ratio alone):

| run | sigma(delta) | skewness | max delta |
|---|---|---|---|
| **Quijote truth** | 6.90 | +42.6 | 2130 |
| HYP-PM, production (2LPT z=9, 12 BullFrog, 1x, convf, CIC) | 5.19 | +33.4 | 1476 |
| pmwd, 16 steps, 1x | 4.86 | +35.5 | 1234 |
| pmwd, 63 steps (default), 1x | 4.88 | +36.4 | 1222 |
| JaxPM, 16 leapfrog steps, 1x | 4.76 | +31.4 | 1088 |
| JaxPM, 64 steps, 1x | 5.01 | +33.0 | 1359 |
| FastPM, 16 steps, 1x | 5.02 | +32.9 | 1348 |
| FastPM, 10 steps, 2x (paper standard) | 5.80 | +31.6 | 1247 |
| FastPM, 40 steps, 2x | 5.93 | +34.7 | 1563 |
| FastPM `force_mode=cola`, 16 steps, 1x | 4.46 | +29.1 | 1093 |
| FastPM `force_mode=cola`, 10 steps, 2x | 5.83 | +32.7 | 1211 |
| FastPM `force_mode=cola`, growth LCDM, 16 steps, 1x | 5.08 | +33.2 | 1291 |
| FastPM `force_mode=cola`, growth LCDM, 10 steps, 2x | 5.95 | +31.5 | 1156 |
| map2map zdep emulator (Jamieson+ 2024), 64 crops fp16 | 6.90 | +40.7 | 1853 |
| LNCA / KALEIDO, apex 2026-08-06, 32 substeps | 5.58 | +30.0 | 987 |
| LNCA / KALEIDO, apex 2026-08-04 (control) | 5.64 | +32.5 | 1248 |

**Shell-resolved, selected k (P / P_Q - 1, 1 - r):**

| run | k = 0.06 | k = 0.11 | k = 0.19 | k = 0.33 | k = 0.58 | k = 1.01 |
|---|---|---|---|---|---|---|
| ours_prod_convf_c512 | +0.1%, 3e-05 | -0.3%, 1e-04 | -1.5%, 4e-04 | -4.8%, 1e-03 | -12.2%, 6e-03 | -28.5%, 3e-02 |
| fastpm_b1_n16 | -0.0%, 2e-05 | -0.4%, 1e-04 | -1.6%, 4e-04 | -5.0%, 2e-03 | -13.4%, 7e-03 | -32.0%, 3e-02 |
| fastpm_b2_n10 | +0.1%, 3e-05 | -0.1%, 1e-04 | -0.5%, 6e-04 | -2.2%, 2e-03 | -6.4%, 6e-03 | -16.9%, 3e-02 |
| pmwd_m1_n63 | -0.6%, 3e-05 | -1.5%, 2e-04 | -3.6%, 9e-04 | -7.9%, 4e-03 | -17.1%, 1e-02 | -35.5%, 5e-02 |
| map2map_zdep | -0.1%, 4e-06 | -0.0%, 9e-06 | +0.0%, 3e-05 | +0.4%, 1e-04 | +0.9%, 6e-04 | +1.2%, 4e-03 |
| lnca_apex_20260806 | +7.0%, 6e-05 | +5.8%, 3e-04 | +4.1%, 1e-03 | +0.1%, 4e-03 | -9.9%, 2e-02 | -25.3%, 8e-02 |
| lnca_apex_20260804 | +4.6%, 9e-05 | +3.3%, 4e-04 | +1.3%, 1e-03 | -2.5%, 5e-03 | -11.4%, 2e-02 | -24.9%, 8e-02 |

Figure: `figures/bench_codes_audit_pk_r.png` (shell-resolved P ratio and 1 - r, every row above).

### Reading the table

1. **Among the particle-mesh codes at the 1x mesh, the production model is the most accurate per step and per second.** With 12 steps
   it matches FastPM's 16-step 1x run in power (+0.1 / -2.0 / -6.7 / -19.2% vs -0.0 / -2.1 / -7.2 / -21.5% at k <= 0.1 / 0.1-0.3 /
   0.3-0.5 / 0.5-1) and has the best phases of any PM run (1 - r 3.7e-5 / 5.8e-4 / 2.3e-3 / 1.3e-2); pmwd needs 63 steps to reach
   -0.8 / -4.2 / -10.4 / -25.1% (its FastPM kick/drift under JAX, 1x), JaxPM 64 leapfrog steps for -0.5 / -2.5 / -7.4 / -21.6%. The
   deficit every 1x-mesh code shares above k ~ 0.2 is the force mesh (GRAVITY_SPLIT_RESULTS "The production spacing": 2x mesh + 24
   steps in our harness gives -0.24 / -0.76 / -2.0% at 0.1-0.2 / 0.2-0.3 / 0.3-0.5 at ~3x the dynamics cost; not the production
   default). FastPM at its paper standard (2x mesh, 10 steps) is -0.8 / -3.2 / -10.8% at 0.1-0.3 / 0.3-0.5 / 0.5-1 with the same
   1 - r class as ours.
2. **Cost.** Our full forward model (ICs + dynamics + painting) is 8.8 s and its gradient 12.3 s on one A100; pmwd's N-body alone is
   4.8 s / 16.6 s at 16 steps (less accurate) and 9.9 / 35.6 s at its 63-step default (still less accurate). Per gradient at
   matched-or-better accuracy ours is 1.3-2.9x cheaper than pmwd and the only one of the three JAX codes whose 512^3 gradient fits
   one GPU with a lightcone and a tracer attached (JaxPM's 512^3 gradient does not fit: 1.16 kB/particle). FastPM on a 128-core CPU
   node: 46.5 s (1x/16) / 77 s (2x/10) per box, forward only, i.e. 5-9x our wall on a single GPU (a GPU node runs four such chunks at
   once).
3. **map2map's redshift-dependent emulator is the accuracy leader by a wide margin on this box: percent-level power to k = 1.6
   (-0.1 / +0.1 / +0.6 / +1.1 / +0.9%) with 1 - r 5e-6 / 4e-5 / 2e-4 / 1.8e-3 / 9e-3, and its evolved field has the truth's own
   one-point statistics (sigma 6.90 = 6.90, skewness 41 vs 43).** It is an emulator of Gadget at exactly this configuration: trained on
   ~1900 Quijote latin-hypercube boxes of 1 Gpc/h / 512^3 (the fiducial cosmology sits mid-range; the fiducial run was a held-out
   test sim in the paper), it reproduces the sub-mesh force resolution no 1x-mesh PM has. Cost: 18.5 s forward (64 crops of 128^3 +
   48 pad, float16; 0.26 s per crop on the model alone), 7.7 GiB; gradient wrt its input ~31 s (float16, 16 GiB per crop) or ~128 s
   (float32, 31 GiB per crop). **Scope limits for inference use**: fixed to the training resolution (dx = 1.95 Mpc/h, 512^3 crops with
   periodic padding), one output epoch per call (D(z) is a style input, so a lightcone needs one call per shell), no RSD / tracer /
   open boundaries, and no guarantee outside the Quijote cosmology range; a 2 Gpc/h box at dx = 3.9 is out of distribution.
4. **LNCA (KALEIDO, newest apex checkpoint 2026-08-06, Quijote fiducial #0 = out of its training set)**: +6.8% in power at k <= 0.1
   (+7 to +8% per shell from k = 0.01 to 0.06, with 1 - r of 3e-5 to 1e-4, i.e. the phases are right and the amplitude is 3.5% high),
   +3.7% at 0.1-0.3, -2.7% at 0.3-0.5, -17% at 0.5-1; 1 - r 9e-5 / 1.5e-3 / 7.6e-3 / 4.2e-2. The user's own stats of the 2026-08-04
   checkpoint on fiducial #1 / #3 and LH 542 (`/pscratch/sd/c/cjacobus/KALEIDO/stats/`) show the same shape with a smaller low-k
   excess (+2.0 to +2.5% at k = 0.01-0.04, -1.7% at 0.26, -11.4% at 0.57, -25% at k = 1), so the low-k excess is a property of the
   model state: the 2026-08-04 checkpoint run here as a control gives +4.4 / +0.9 / -5.0 / -17.7% (1 - r 1.4e-4 / 2.1e-3 / 8.9e-3 /
   4.5e-2), i.e. less excess at low k and less power at k > 0.3 than 08-06; neither matches the user's +2% on fiducial #1 / #3 exactly
   (different realisations and the user's own P(k) pipeline). The paper's fiducial z = 0 claim (|dT/T| < 1% to k ~ 0.5,
   1 - r < 0.01 to 0.7) is not reproduced by these checkpoints at k < 0.1 and at k = 0.5-0.7 (-10 to -12% in power). Cost on one
   A100: 10.0 s per 176^3 input chunk (128^3 core, 32 substeps) = 640 s per 512^3 box warm (673 s as run, 11 min); its JAX VJP is
   32.5 s per chunk at 53.7 GiB peak, i.e. ~35 min per box-gradient -- 70x / 170x our forward / gradient at lower accuracy, as the
   paper itself states ("we claim no advantage in wall-clock time").
5. **COLA (FastPM's `force_mode = "cola"`, i.e. Tassev's kick/drift in the 2LPT comoving frame, nLPT = -2.5) is measured, but ONLY with
   `growth_mode = "LCDM"`**, the setting its source advises (`factors.c`: "We advise using LCDM mode for forcemode = FASTPM_FORCE_COLA").
   With FastPM's default ODE growth the same runs give +14-27% EXCESS power at k = 0.1-0.5 and 1 - r ~ 1e-2 from k = 0.1 (rows kept
   above as the caveat; the COLA frame terms `q2 = D1^2 (1 - D1^2 / D2)` take the ODE-mode D2 with a convention the compat-mode does
   not expect). With LCDM growth: **COLA 1x / 16 steps = +0.1 / -1.5 / -6.1 / -20.0% with 1 - r 3.6e-5 / 5.6e-4 / 2.5e-3 / 1.7e-2 --
   the same numbers as FastPM's own PM at 1x/16 and as our production run; COLA at the paper's "ten easy steps" on the 2x mesh =
   +0.6 / +1.1 / +0.1 / -6.5% (1 - r 4.0e-5 / 6.2e-4 / 2.3e-3 / 1.1e-2), i.e. within ~1% to k = 0.5 at 72 s on a CPU node**, 3 points
   better in power than FastPM's PM 2x/10 at k = 0.3-1 with the same phases (Feng+ 2016's "COLA gives a larger matter transfer
   function than PM at 10 steps"). The gain of the LPT frame is in the power, not in r: at 1 - r COLA, FastPM-PM and ours are the same
   at every band. No GPU COLA exists here (pmwd, JaxPM and DISCO-DJ ship none; the LNCA is itself a COLA-frame integrator).

## From the literature (not run here)

| code | setup in the paper | accuracy claim | speed claim | status here |
|---|---|---|---|---|
| **COLA** (Tassev, Zaldarriaga, Eisenstein 2013, arXiv:1301.0322) | 100 Mpc/h, 256^3, PM mesh 768^3 (3x), 2LPTic at z = 9, 10 steps; Gadget-2 reference | r > 0.95 to k > 2 h/Mpc; halo mass function ~10% at the high-mass end after a 4% mass rescaling; PM without COLA needs ~30 steps for the same halos | ~3x a 2LPT IC run (3 force evaluations); "orders of magnitude" below a full N-body | measured here through FastPM's compat-mode with `growth_mode = "LCDM"` (rows above): 2x/10 within ~1% to k = 0.5; its ODE-growth default is unusable |
| **sCOLA lightcone** (Aubin, Leclercq, Lavaux 2026, arXiv:2610.26639) | 64 Mpc/h tiles + 16 buffer + 8 LPT buffer, 2x mesh, 10 KDK steps from a = 0.05, dx = 1 Mpc/h; Gadget-4 from the same IC | P within 1% to k = 0.4, 1 - r < 1e-3 to k = 0.6 | 650-1340 CPU node-s per Gpc^3 (128 cores), forward only, no gradient | our matched-IC comparison at the same spacing: GRAVITY_SPLIT_RESULTS "Matched-IC forward vs Gadget-III" .. "The spec that exceeds sCOLA's marks" (1024^3 / 2x / local source / 24 steps / a = 0.05: 1% to k = 0.29-0.34, r > 0.999 to 0.63-0.73, 228 s dynamics per Gpc^3 on 4 GPUs) |
| **FastPM** (Feng, Chu, Seljak, McDonald 2016, arXiv:1603.00476) | 1380 Mpc/h, 2048^3 TreePM reference; N_s = 5-40, B = 1-3 | transfer ~98% at k = 1 for 40 steps (B = 3); r = 93% (5 steps) to 99% (40) at k = 1; HMF within ~10% for > 10 steps; B >= 2 needed for 90% of the HMF above 1e12 | N_s = 10, B = 2 costs ~7x a 2LPT run, ~10% of N_s = 40, B = 3 (~1300 CPU-h at 2048^3) | measured here (rows above): 1x/16, 2x/10, 2x/40 |
| **pmwd** (Li et al. 2022, arXiv:2211.09958) | JAX PM with a hand-written reversible adjoint; no resolution, timing or accuracy table in the paper (it argues memory: AD codes "integrate for only tens of time steps") | -- | "highly performant on GPUs"; the LNCA paper quotes 10-20 s per 512^3 box to z = 0 on an A100-40GB for FastPM/pmwd | measured here: 4.8 / 16.6 s (16 steps), 9.9 / 35.6 s (63 steps), forward / gradient |
| **map2map / field-level emulator** (Jamieson et al. 2022, arXiv:2206.04594; 2024 redshift-dependent, arXiv:2408.07699) | Quijote LH, 2000 boxes of 1 Gpc/h / 512^3; U-Net, 64 channels, 128^3 crops + 48 pad; 2024: styles (Omega_m, D(z)), 5 redshifts | percent-level transfer to k ~ 1 at z = 0, stochasticity < 2% at k = 1; "considerably more accurate than COLA" (L-PICOLA, 10 steps); low-mass halo abundance biased high 10-20% (2022) | < 0.5 s per 128^3 box on one GPU (2024); training 16 V100s | measured here: 18.5 s per 512^3 box, percent-level to k = 1.6 |
| **COCA** (Bartlett, Chiarenza, Doeser, Leclercq 2024, arXiv:2409.02154) | 128 Mpc/h, 64^3 particles, 64^3 mesh, 2LPT at a = 0.05, 20 steps; V-net emulator (2.4e6 parameters, 100 training sims) predicts the frame, PM corrects it with n_f force evaluations | n_f = 0: P within 1% to k = 0.3, r^2 > 0.99 to 0.6; n_f = 8: 1% to k = 0.5; n_f = 10: 1% to k = 1; "COCA with n_f = 0 ~ COLA with n_f = 12" | 4-18x faster than COLA at n_f = 0, 1.5-2.3x at n_f = 8 (COLA ~61 CPU-s at this size); I/O dominated | no public release of the modified Simbelmynë or the emulator (checked 2026-11-02); 64^3 / 128 Mpc/h is far from the 512^3 / 1 Gpc/h problem |
| **LNCA** (Jacobus, Tucci, Philcox 2026, arXiv:2607.27320) | Quijote LH, 1 Gpc/h / 512^3, 200 Mpc/h crops, 32 substeps from a = 1/128; ~4e3 learned parameters (KAN cellular automaton in the Lagrangian frame) | fiducial z = 0: dT/T < 1% to k ~ 0.5, < 5% to k ~ 1; 1 - r < 0.01 to k ~ 0.7; momentum within 5% to k ~ 0.5 | none claimed ("no advantage in wall-clock time"; quotes FastPM / pmwd at 10-20 s per box) | measured here with the 2026-08-04 / 08-06 apex checkpoints (rows above) |

## Verdict

* **Against the differentiable PM codes it competes with for field-level inference (pmwd, JaxPM, FastPM), the production model is at
  least as accurate at the 1x mesh and cheaper per gradient, while carrying the pieces the others lack** (open tiles, lightcone,
  tracer, 512^3 gradient on one GPU). Its known deficit, -2% at k = 0.1-0.3 and -7% at 0.3-0.5, is the force mesh and is shared by
  every 1x-mesh PM run here; the record's 2x-mesh / 24-step configuration is the rung above (3x the dynamics cost).
* **The learned emulators split.** map2map's zdep U-Net is far more accurate than any PM code on this box at 2x our forward cost and
  2.5x our gradient cost, but only at its training resolution, periodic, one epoch per call, no RSD / tracer / open boundaries; it is
  the number to beat for the matter field at dx = 1.95, and a candidate ingredient (a learned sub-mesh correction) rather than a
  replacement. The LNCA, at its current checkpoints, has worse phases than every PM run at every k (1 - r 3-4x ours) and worse power
  everywhere except the 0.3-0.5 band (where its -2.7 / -5.0% beats the 1x-mesh PM codes' -6 to -7%), is 4-7% high at k < 0.1,
  and costs 70x our forward and 170x our gradient.
* **COLA at the paper's setting (2x mesh, 10 steps) is the most accurate classical run on this box in power** (within ~1% to
  k = 0.5, -6.5% at 0.5-1) at FastPM-PM's phases; at the 1x mesh with 16 steps it is indistinguishable from FastPM-PM and from our
  production run. Our record's 2x-mesh / 24-step harness configuration (-0.24 / -0.76 / -2.0% at 0.1-0.2 / 0.2-0.3 / 0.3-0.5) is
  the matching rung on our side, at ~3x the production dynamics cost; a COLA-frame (LPT-comoving) step in our integrator would be the
  cheaper way to the same power at 1x and is the one idea in this audit worth a test (BullFrog already carries the 2LPT reference;
  convf's B_k is a per-epoch 2LPT field). COCA could not be measured (unreleased; 64^3 test problem).

## Files

* `results/bench_codes_matched_ic.json` (every row's bands and shells; the 2026-10-14 rows retained), `results/bench_meta_*.json`,
  `results/bench_lc_chunk512_full_audit_2026-11-02{,_noprof}.json`, `results/bench-fastpm-cola{,-lcdm}-*.out`;
  fields and metas in `/global/cfs/cdirs/nyx/cjacobus_bench_codes/` (+ the 10-14 ones in `/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes/`);
  LNCA snapshots `/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes/lnca{,_0804}/` (the user's `KALEIDO/test_snapshots` untouched);
  `figures/bench_codes_audit_pk_r.png`.
* Harness traps hit today: `sbatch` arrays of 30-min CPU tasks exceed the user's nyx CPU balance (1 node-hour) -- one sequential
  15-min job fits; FastPM's `force_mode = "cola"` needs `growth_mode = "LCDM"` (its ODE default gives +14-27% spurious power, above); the LNCA inference script hard-codes its output
  directories (run a patched copy with `PYTHONPATH=~/KALEIDO`); map2map's `Subbox` accumulates on the host and JAX must not
  preallocate when it shares the GPU with torch (`XLA_PYTHON_CLIENT_PREALLOCATE=false`).

## Galaxies with HEFT (2026-11-03, user: "the comparison vs other forwards in DM and Galaxies with HEFT")

`investigations/bench_codes_galaxies.py` (launchers `slurm/bench_codes_positions_{gpu,fastpm}.sbatch`, `slurm/bench_codes_galaxies.sbatch`;
the audit's codes rerun with their final particles kept in lattice order, `BENCH_POS_DIR`, outputs in `/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes_gal`,
the audit's records untouched; FastPM / COLA particles re-ordered by ID, checked against the lattice) -> `results/bench_codes_galaxies_n{1e-4,3e-4}.json`,
`plot_bench_codes_galaxies.py` -> `figures/bench_codes_galaxies_n{1e-4,3e-4}_pk_r.{png,pdf}` (DM-only: `figures/bench_codes_audit_pk_r.png`).
Truth: Zheng+07 HOD (the abacus_tracer_validation shapes, sat-rich / central-dominated) on Quijote fiducial #0's own FoF haloes (b = 0.2, >= 20
particles, 4.1e5 haloes), real space, n = 1e-4 (log M_min 13.8 / 13.7) and 3e-4 (13.4 / 13.3). Model: the 5 HEFT operators of the shared IC carried by
each code's particles, fit in-box at k <= 0.4. Control: the ORACLE -- Gadget's own z = 0 particles with the same operators.

| n = 3e-4 | matter P - 1 / 1 - r at 0.3-0.4 | sat: band P_err/P_shot, r_g 0.3-0.4 | bgs: band, r_g 0.3-0.4 |
|---|---|---|---|
| Gadget oracle (ceiling) | 0 / 0 | 0.656, 0.898 | 0.660, 0.796 |
| ours (production) | -5.2% / 1.6e-3 | 0.663, 0.897 | 0.659, 0.795 |
| FastPM 1x/16 / 2x/10 | -5.5% / -2.4% | 0.663 / 0.661, 0.897 | 0.654 / 0.660, 0.797 / 0.795 |
| COLA 2x/10 (LCDM) | +0.6% / 1.6e-3 | 0.660, 0.897 | 0.663, 0.794 |
| pmwd 16 / 63 steps | -9.7% / -8.4%, 4e-3 | 0.666 / 0.667, 0.896 | 0.674 / 0.675, 0.791 / 0.790 |
| map2map | +0.4% / 1.3e-4 | 0.657, 0.898 | 0.660, 0.795 |
| LNCA (08-06) | -0.5% / 5e-3 | 0.670, 0.895 | 0.654, 0.798 |

(n = 1e-4: every code within 0.007 of the oracle's 0.617 / 0.846 (sat) and 0.589 / 0.752 (bgs).) **At the galaxy level the forwards are
indistinguishable: every code sits within ~0.01 of shot noise and ~0.003 in r_g of Gadget's own particles**, against a 30x spread in matter 1 - r.
At 2 Mpc/h with HEFT the galaxy residual is the model + HOD stochasticity, not the forward -- a null test for the forward choice on this
statistic (pmwd is the only one measurably worse, +0.01-0.015 on bgs). This is the HEFT/lattice ceiling on a resolved-halo sample; the
Abacus 7.57 e result (2x mesh better by 0.02 at n = 3e-4 on smaller haloes, 2.1e9 m_p truth) is where forward resolution does show.

## Addendum 2026-11-04: the 2x force mesh at matched resolution (user: "benchmark against the other competing codes, pmwd, JaxPM in time and memory on Gpc box at matched resolution")

Quijote fiducial #0, 1 Gpc/h, 512^3 particles, a 2x (1024^3-equivalent, dx 0.98) force mesh, z = 0, the same analysis; one
A100-80GB per code. New rows are in `results/bench_codes_matched_ic.json` (`ours_pyr_mf2_np24`, `ours_pyr_mf2_np12_c512`,
`pmwd_m2_n{16,24}_nojit`). Jobs: `slurm/bench_codes_2x_gpu.sbatch` (60819054), `slurm/bench_pmwd_2x_mem.sbatch` (60822198),
`slurm/pyr_fid512_c512_debug.sbatch` (60822165).

| code, 2x mesh | forward | gradient | GPU peak | P - 1, 1 - r: k 0-0.1 / 0.1-0.3 / 0.3-0.5 / 0.5-1 |
|---|---|---|---|---|
| **ours, pyramid, 24 steps from a = 0.05** (full lightcone model: ICs + N-body + crossing + HEFT) | **39.2 GPU-s** (8 C = 256 chunks x 4.89 s) | **65.5 GPU-s** (8 x 8.19) | **23.0 GiB per chunk** | +0.2% 4.5e-5 / -0.0% 8.3e-4 / -1.1% 2.9e-3 / -5.6% 1.2e-2 |
| ours, pyramid, 12 steps from a = 0.1 (field: one C = 512 chunk) | 24.2 GPU-s | 37.5 GPU-s | 23.0 GiB per chunk | +0.1% 3.9e-5 / -0.5% 6.6e-4 / -2.4% 2.4e-3 / -8.1% 1.1e-2 |
| pmwd, 16 steps (platform allocator) | 16.3 s | 74.4 s | 76.5 GB (nvidia-smi) | **invalid**: +13.7% 4.1e-2 / +20% 0.14 / ... (its own 2x path, documented) |
| pmwd, 24 steps (platform allocator) | 24.0 s | 81.5 s | 76.5 GB (nvidia-smi) | invalid, as above |
| pmwd, 16 / 24 steps, BFC pool | 4.7 / 6.8 s | **OOM** (asks 40.5 GiB on top of a 36 GiB forward) | 35.8 GiB forward | -- |
| JaxPM 0.1.6, 2x | **not possible**: `cic_read` reshapes the particles to the mesh shape (one particle per cell only) | -- | -- | -- |
| JaxPM, 1x, 64 steps (2026-11-02) | 15.9 s | does not fit (1.16 kB / particle) | -- | -0.5% / -2.5% / -7.4% / -21.6% |
| FastPM, 2x, 10 / 40 steps (2026-11-02, CPU node) | 77 / 237 s | -- | -- | +0.1 / -0.8 / -3.2 / -10.8%; +0.3 / 0.0 / -1.4 / -7.6% |
| FastPM COLA LCDM, 2x, 10 steps (2026-11-02) | 72 s | -- | -- | +0.6 / +1.1 / +0.1 / -6.5% |

Reading: at matched resolution the pyramid 2x / 24 forward is the most accurate PM run in power at k > 0.1. It beats FastPM 2x/40
at every band (FastPM's phases are ~20% better: 1 - r 6.5e-4 vs 8.3e-4 at 0.1-0.3), and COLA 2x/10 is better only at 0.5-1. Its
gradient is 1.2x cheaper in GPU-seconds than pmwd's at 24 steps and uses 3.3x less memory per device. The field is a mosaic of
open chunks, so the volume is not capped by one GPU; pmwd's 2x gradient needs ~75 GB on one device and its 2x field is wrong here.
pmwd's periodic FFT forward is faster (6.8 s at 24 steps on the BFC pool, against our 39 GPU-s), but ours includes the IC synthesis,
the lightcone and the tracer. The reference is the fid512 Gadget run, about 0.2% low at k < 0.3 against Quijote HR
(PM_CONVOLUTION_DESIGN.md), and all rows share it.

**N-body only (2026-11-04, user: "time at just the N-body, for fair comparison")**: `investigations/bench_lc_nbody_only.py`
(`slurm/bench_lc_nbody_only.sbatch`, job 60824646). It captures one chunk's real inputs from a production forward, then times on that
chunk: `dynamics_lc` (2LPT start + B_k precompute + steps + lightcone crossing), and forward + `back_lc` + the precompute / 2LPT VJPs.
IC synthesis and HEFT painting are excluded. Per Gpc^3 = 8 C = 256 + 32 chunks; each chunk evolves 1.95x its core's particles
(buffer + ghosts). Figure `figures/ours_vs_pmwd_pk_r_time.{png,pdf}` (`plot_ours_vs_pmwd.py`).

| N-body only, per Gpc^3, one A100-80GB | forward | gradient (incl. forward) | peak |
|---|---|---|---|
| ours 1x, 12 steps | 6.2 s | 17.5 s | 16.5 GiB / chunk |
| ours 2x pyramid, 12 steps | 13.8 s | 39.9 s | 23.3 GiB / chunk |
| ours 2x pyramid, 24 steps from a = 0.05 | 26.8 s | 78.9 s | 23.7 GiB / chunk |
| pmwd 1x, 16 / 63 steps | 4.9 / 9.9 s | 15.3 / 35.6 s | n/m |
| pmwd 2x, 24 steps (field invalid) | 24.0 s (6.8 s on BFC) | 81.5 s (BFC: OOM) | 76.5 GB (nvidia-smi) |

At equal steps the N-body costs about the same as pmwd's on the 2x mesh: 26.8 / 78.9 s against 24.0 / 81.5 s (pmwd's BFC forward
is faster, 6.8 s, but its gradient does not fit that pool). Ours runs at 0.31x the memory per device, and its field is correct;
pmwd's 2x field is not. At 1x ours (12 steps) is 6.2 / 17.5 s against pmwd 1x/16 at 4.9 / 15.3 s and is more accurate (P -6.7 vs
-10.4% at k 0.3-0.5). The C = 256 tiling evolves 1.95x the box's particles. Per particle evolved, ours is 1.75x / 2.0x cheaper than pmwd
at 2x / 24 (forward 13.7 vs 24.0 s, gradient 40.5 vs 81.5 s, pmwd on the platform allocator); at 1x, per particle-step, ~1.15x
(0.27 vs 0.31 s per Gpc^3-step forward). The C = 512 1x capture OOMs in this script (it holds the production forward and the standalone
chunk at once); the production C = 512 full-model numbers are in the table above.

## Addendum 2026-11-09: GPU PM codes alone, and the extrapolation to an R = 5 Gpc/h lightcone

User: "how do we stand against other GPU codes like pmwd, JaxPM, FlowPM? Show these alone on T(k) r(k) plot with times forward/grad",
then "extrapolate each of these to its mosaic performance on a R=5 Gpc lightcone. What does our aperiodic diffusion and LPT long-range
communication buy us?". Figure `figures/codes_gpu_T_r_time.{png,pdf}` (`investigations/plot_codes_gpu_tr.py`): T(k) = sqrt(P / P_Quijote)
and r(k) for ours (1x / 12, 2x / 24), pmwd (1x 16 / 63), JaxPM (1x 16 / 64), FlowPM (1x 16 / 64; `investigations/bench_flowpm_matched_ic.py`,
`slurm/bench_flowpm.sbatch`, NERSC tensorflow/2.15.0 + tfp 0.23 in /pscratch/sd/c/cjacobus/bench_codes/site_flowpm; FlowPM's kick / drift /
lpt_init read a module-GLOBAL Planck-2015 dict whatever `cosmology=` is passed -- the Quijote values are written into it), with N-body-only
warm times per Gpc^3 (no IC synthesis, no painting). FlowPM's host graph exceeds the 57 GB jupyter allocation: it runs as a full-node job.

**Extrapolation** (`investigations/lightcone_mosaic_cost_model.py`, `results/lightcone_mosaic_cost_model.json`): full-sky cone to R = 5 Gpc/h
(z = 4.15) at dx = 1.95 Mpc/h. Ours = open C = 512 tiles (1 Gpc/h core + 24 buffer + 8 ghost) intersecting the cone, per tile the MEASURED
C = 512 full production model (7.4 / 12.3 s fwd / grad incl. ICs and HEFT painting -- an upper bound for the N-body); the periodic codes need
one box enclosing the cone (side 2R = 10 Gpc/h, 5120^3 = 134 G particles), compute = their measured per-Gpc^3 time x volume (perfect
scaling), memory = bytes / particle (JaxPM gradient 1.16 kB measured; pmwd <= 600 B: its 512^3 gradient fits 80 GB), communication = the
distributed FFTs (4 per force, 2 all-to-all transposes each, x 2 in the reverse pass: 12.9 TB per gradient step at 5120^3) at 40% of
Slingshot-11 injection (100 GB/s per node) -- an ASSUMED efficiency, not a measurement.

| | ours (open-tile mosaic) | pmwd 1x / 16 | JaxPM 1x / 16 |
|---|---|---|---|
| volume evolved | 720 tiles = 720 Gpc^3 of cores, 1025 Gpc^3-equivalent with buffers | 1000 Gpc^3 box | 1000 Gpc^3 box |
| minimum GPUs | 1 (68.7 GiB per tile; tiles run in any order, on any number of GPUs) | 252-1007 A100s co-scheduled (150-600 B / particle) | ~1950 (gradient) |
| per-step global traffic | none after the ICs (L0 coarse grid: 17 GB once per forward / adjoint) | 12.9 TB per gradient step: 1.3-5.1 s per step at 252-63 nodes | the same |
| GPU-s, forward | 5,330 | ~11,800 | ~11,200 |
| GPU-s, gradient | 8,860 (3,620 with per-tile early stop, not implemented) | ~35,900 (15,300 compute + communication) | does not fit below ~1950 GPUs |
| partial sky (14,000 deg^2) | 312 tiles: 3,840 GPU-s gradient | bounding box 500 Gpc^3 | -- |
| lightcone output | built in (crossing per particle) | not provided (pmwd has no lightcone) | not provided |
| multi-GPU at all | yes (pmap / ranks) | no (single-GPU code) | yes (jaxdecomp) |

**Reading -- what the aperiodic tiling and the LPT-boundary long range buy, and what they do not:**
1. **Not particles, at full sky.** The cone (524 Gpc^3) needs 720 one-Gpc^3 tiles, and the buffers + ghosts (1.42x at C = 512) bring the evolved
   particles back to the box's ~1000 Gpc^3. Volume savings appear only for partial-sky footprints (0.43x the tiles at f_sky = 0.34 while the
   periodic box can only halve) and from per-tile EARLY STOP: a tile is needed only until its nearest point crosses, which at 12 steps uniform in
   D from a = 0.1 is 41% of the steps on average over the R = 5 cone (not implemented: the scan runs all 12 steps in every chunk).
2. **No all-to-all per step, which is most of a periodic code's cost at this size.** A 5120^3 distributed FFT force moves ~6.5 TB per evaluation;
   at the GPU counts needed just to hold the state, that is 1.3-5 s per step -- comparable to or larger than the compute (pmwd's gradient
   ~15,300 GPU-s of compute becomes ~35,900 with communication). The lptbc long range (Dirichlet windows with LPT boundary values) makes every
   tile independent after the ICs: perfect weak scaling, no co-scheduling, failure isolation, and the cost is linear in the tiles.
3. **Bounded memory per device.** 68.7 GiB per tile on one A100 regardless of R; the periodic gradient needs the whole 134 G-particle state (and,
   for JaxPM, its 1.16 kB/particle tape) resident at once: hundreds to thousands of GPUs co-scheduled, 14-55% of Perlmutter's GPU nodes.
4. **The price** is accuracy at the largest scales and the buffer overhead: the 2LPT-sourced long range costs -0.48 -> -0.07% in power at
   k = 0.05-0.1 at this spacing (the force mesh, not the long range, sets everything above k 0.2), and 30-42% more particles evolved than cores.
Per GPU-second the codes are comparable on one GPU (ours 1x/12 is 6.2 / 17.5 s per Gpc^3 N-body-only vs pmwd 1x/16 4.9 / 15.3 s), so the
lightcone advantage is architectural: ~4x fewer GPU-s for the gradient than pmwd's periodic box (8,900 vs 35,900; ~10x with early stop),
1 GPU vs >= 250 to start, and no lightcone code to write. Caveats: the communication efficiency is assumed (0.4 of injection), pmwd has no
distributed mode at all (the row is what it WOULD cost), and the periodic rows assume perfect compute scaling.

**Forward cost at 10^3 Gpc^3 vs COLA codes** (user: "Also compare forward times vs COLA/Picola at 10^3 Gpc"; `investigations/cola_forward_cost_1000gpc3.py`,
`results/cola_forward_cost_1000gpc3.json`): the box enclosing the R = 5 Gpc/h cone at dx = 1.953 (134 G particles), every code at its
MEASURED cost per particle-step scaled linearly (perfect scaling for all; the periodic codes' all-to-all is NOT included here -- see the
extrapolation above). CPU node = 128 cores, GPU node = 4 A100-80GB; the two node-hours are different currencies (NERSC CPU vs GPU allocations).

| code | cost per M particle-step | steps | node-hours, forward, 10^3 Gpc^3 | P - 1 at k 0.1-0.3 / 0.3-0.5 (Quijote fid. #0) |
|---|---|---|---|---|
| FastPM COLA (LCDM growth), 1x | 2.49 CPU-s | 16 | 11.6 CPU | -1.5% / -6.1% |
| FastPM COLA (LCDM growth), 2x | 6.91 CPU-s | 10 | 20.1 CPU | +1.1% / +0.1% |
| FastPM PM, 2x (its paper standard) | 7.34 CPU-s | 10 | 21.4 CPU | -0.8% / -3.2% |
| L-PICOLA, 1x (Howlett+15: 2048^3 on 1024 Ivy Bridge procs, 348 s each; 10 steps assumed) | 4.15 CPU-s | 10 | 12.1 CPU | (paper: 2% at z = 0) |
| L-PICOLA, 1x (Ishikawa+23 HSC mocks: 2560^3, 100 steps, 1080 cores, ~3 h) | 6.95 CPU-s | 10 | 20.2 CPU | -- |
| sCOLA lightcone tiles, 2x (Aubin+26: 4.6 CPU-s / M evolved / step, 1.59x oversimulation) | 4.6 CPU-s | 10 | 21.3 CPU (~10 with its lightcone early stop) | 1% to k = 0.4 (their claim, 1 Mpc/h) |
| **ours, mosaic 1x / 12, full model** (ICs + N-body + crossing + HEFT) | 0.0046 GPU-s | 12 | **0.51 GPU** | -2.0% / -6.7% |
| ours, mosaic 1x / 12, N-body only | 0.0039 GPU-s | 12 | 0.43 GPU | same |
| ours, mosaic 2x / 24 from a = 0.05, N-body only | 0.0083 GPU-s | 24 | 1.86 GPU | -0.0% / -1.1% |
| pmwd 1x / 16 (periodic, all-to-all excluded) | 0.0023 GPU-s | 16 | 0.34 GPU | -5.0% / -11.7% |
| JaxPM 1x / 16 (periodic, all-to-all excluded) | 0.0020 GPU-s | 16 | 0.30 GPU | -9.8% / -16.4% |

Reading: per node-hour the COLA codes on CPU are 23-42x ours at the same mesh class (FastPM COLA 1x / 16: 11.6 CPU node-h vs 0.51 GPU
node-h at the same accuracy, -1.5 / -6.1% vs -2.0 / -6.7%); at the accurate end, COLA 2x / 10 (+1.1 / +0.1%) costs 20.1 CPU node-h against
our 2x / 24 at 1.86 GPU node-h (-0.0 / -1.1%) -- ~11x, before counting that a GPU node-hour is not a CPU node-hour (even at a 4:1 price
ratio the mosaic stays 3-6x cheaper) and that none of the COLA rows has a gradient. L-PICOLA's two published points (4.2 and 7.0 CPU-s per
M particle-step, 2015 Ivy Bridge and 2023 Cray XC50) bracket FastPM's own, so the CPU COLA cost class is consistent across codes.
Caveats: L-PICOLA's step count for its scaling run is not stated (10 = its default); the HSC "~3 h" comes from a garbled HTML rendering
(verify in the PDF); perfect weak scaling is assumed for every row.

**Figure rows added 2026-11-09** (user: "Also show ours with the in-loop PGD and 2x with 12 steps"): `figures/codes_gpu_T_r_time.{png,pdf}` now has
ours 1x / 12 + in-loop PGD (the LH_PGD_KIND=loop default: g 0.6 on steps >= 6; fid512 harness field `delta_model_b24_g8_convf_c512_lp2_pgdlfa0.6k6`,
row `ours_pgdloop_f06`) and ours 2x / 12. Matched-IC results (P - 1, 1 - r; k 0.1-0.3 / 0.3-0.5 / 0.5-1): in-loop PGD -1.3% 6.2e-4 / -1.1% 2.4e-3 /
-8.5% 1.2e-2, vs no PGD -2.0% 5.8e-4 / -6.7% 2.3e-3 / -19.2% 1.3e-2: power at k 0.3-1 to the 2x-mesh class, phases unchanged.
**N-body-only cost of the in-loop PGD** (C = 256 + 32, 1x, 12 steps, per Gpc^3, one A100-80GB; `results/bench_lc_nbody_only_c256_convf_mf1_pgd{off,loop,bank}.json`):
off 6.2 / 19.7 s, single-band loop 11.8 / 37.7 s, reduced gain bank 11.5 / 36.8 s (fwd / grad): **the in-loop force nearly doubles the
dynamics** (it is a Gaussian-sum synthesis on the chunk mesh at every step >= 6, forward and adjoint) -- about the cost of the 2x mesh at 12
steps (13.8 / 39.9 s), which gains more at k 0.3-1 (-0.5 / -2.4 / -8.1%) with better phases. Both lightcone extrapolations above use the no-PGD
production numbers.

**Benchmark trap found and fixed (2026-11-09):** `bench_lc_nbody_only.py` passed the forward's (1, 3) / (1,) lattice PLACEHOLDERS (LH_QGRAPH=1,
default since the 2026-11-04 memory audit: q and own are rebuilt in-graph) straight to `dynamics_lc`, i.e. it timed a broadcast, wrong
simulation 2.6x slower (2.0 vs 0.78 s per C = 256 chunk). Production is NOT affected; the script now rebuilds q / own exactly as chunk_fwd does.
Every bench_lc_nbody_only JSON written between 2026-11-04 ~17:00 and the fix is invalid; the three 2026-11-04 rows used here predate it.

**FlowPM** (0.1.1, TF 2.15, one A100-80GB, full node): cannot run the 512^3 matched box as shipped. Three local patches (copy in
/pscratch/sd/c/cjacobus/bench_codes/site_flowpm; each verified equal to the original on small boxes) were needed just to build it: the
Lagrangian lattice in-graph (the numpy constant made a 26 GB graph > TF's 2 GB protobuf limit), the 3D Laplace kernel cached as one device
variable (21 GB of per-step constants), and batched CIC paint / readout (one int32 scatter_nd of 4.3e9 index elements). After them the
16-step forward still OOMs on the GPU in the force's CIC paint and the 64-step job is OOM-killed on the host: its graph keeps several
full-size copies of the 512^3 state and the CIC neighbour arrays alive. FlowPM's large-box path is Mesh-TensorFlow (distributed); it is not
in the figure.

## Addendum 2026-11-10: R = 5 Gpc/h full-sky lightcone, our mosaic vs sCOLA lightcone tiles

User: "Return to estimating times in GPU-h for R=5 Gpc lightcones for our vs COLA using sCOLA". `investigations/lightcone_r5_vs_scola.py` ->
`results/lightcone_r5_vs_scola.json`. sCOLA inputs (Aubin, Leclercq, Lavaux 2026, arXiv:2610.26639; abstract + sec I verbatim, the rest from a
summary of secs III-IV / Table 2 / App. D -- the PDF exceeded the fetch limit, re-check those): 3.84 Gpc/h box, 3840^3 particles (d_p = 1 Mpc/h),
2x PM mesh, 10 KDK steps from a = 0.05, 216,000 tiles of 64 Mpc/h + 16 buffer + 8 LPT buffer; all tiles to a = 1: 2,690 CPU-h; lightcone run
(tiles stopped once the cone has left them): **1,300 CPU-h** (abstract); oversimulation 3.38 (64/16) vs 1.59 (192/16); ICs (monofonIC) not
counted; forward only, no gradient. Cross-check: 15.6 CPU-s / M kept particles / step x 56.6 G x 10 steps = 2,450 CPU-h ~ the 2,690.
Scaling: the cone volume 523.6 Gpc^3 at their full-run cost density, x their lightcone / full ratio 0.483 (geometry-dependent), and / 7.45 in
particles for d_p = 1.953. Ours: the measured C = 512 production chunk x 720 tiles intersecting the cone, no per-tile early stop (41% of the steps
would suffice on average).

| | particle spacing | config | cost, R = 5 Gpc/h full sky | accuracy class (vs N-body, matched IC) |
|---|---|---|---|---|
| sCOLA, 64/16 tiles (as run) | 1 Mpc/h | 2x / 10 steps, lightcone stop | **12,000 CPU-h** (94 CPU node-h) | P 1% to k 0.4, r > 0.999 to 0.6 (vs Gadget-4) |
| sCOLA, 192/16 tiles | 1 Mpc/h | same | 5,700 CPU-h (44 node-h) | same (tile-size study vs tCOLA) |
| **ours, sCOLA-class spec, N-body only** | 0.977 Mpc/h | 2x / 24 from a = 0.05, chunk-local evolved source | **58-70 GPU-h** (15-17 GPU node-h) | P -0.23 / -0.34 / -0.72% at 0.1-0.2 / 0.2-0.3 / 0.3-0.5, r > 0.999 to 0.63-0.73 (Quijote HR) |
| sCOLA scaled, 64/16 / 192/16 | 1.953 Mpc/h | 2x / 10 | 1,600 / 760 CPU-h (12.6 / 5.9 node-h) | not measured at this spacing |
| **ours, production default, FULL model** (ICs + N-body + crossing + potential-FoG HEFT) | 1.953 Mpc/h | 1x / 8 + fused in-loop PGD | **1.8 GPU-h forward; 4.3 GPU-h forward + gradient** | P -1.4 / -1.3 / -8.4% at 0.1-0.3 / 0.3-0.5 / 0.5-1 (Quijote 512^3) |
| ours, N-body only | 1.953 Mpc/h | 1x / 8 + in-loop PGD | 0.94 GPU-h fwd, 3.0 GPU-h grad | same |
| ours, N-body only | 1.953 Mpc/h | 2x / 16 | 3.9 GPU-h fwd, 12.1 GPU-h grad | -0.4 / -2.0 / -7.1% |

Reading: at the paper's spacing and accuracy class, the full-sky R = 5 cone costs ~12,000 CPU-h with sCOLA as run (5,700 with its larger tiles)
against ~60-70 A100-hours for our dynamics -- 170-200 CPU-h per GPU-h (82-97 with 192/16 tiles), before our per-tile early stop (~2x more for us)
and without counting that ours includes a gradient path and sCOLA's figure excludes its global-FFT ICs. NERSC CPU and GPU node-hours are separate
allocations, so the ratio is not a price ratio; even at a generous 4 CPU node-h = 1 GPU node-h exchange, ours is ~20-25x cheaper at matched
accuracy. Caveats: sCOLA's lightcone/full ratio is from THEIR geometry (corner observer, z <= 10.9); their accuracy numbers are on that run, ours
on z = 0 boxes; our dx = 0.98 rate is from the periodic harness (C = 256 chunks, 4 A100s), not the lightcone mosaic, and excludes ICs / painting
(at dx = 1.95 those add ~2x to the N-body forward); sCOLA per-particle cost assumed constant with spacing.

## Addendum 2026-11-13: pmwd and JaxPM as real MOSAICS, timed for a 5 Gpc/h cube

User: "Set up actual lightcone mosaics with pmwd and JaxPM to run at the same resolution vs ours ... time how long it takes to do a 5 Gpc cube using
each method, using sufficient stitching mosaics". `investigations/bench_mosaic_codes.py` (`run`: stitched mosaic of the 1 Gpc/h Quijote fiducial #0
box from the shared matched-IC linear field; `time`: warm per-tile timing), `investigations/mosaic_5gpc_cost.py` -> `results/mosaic_5gpc_cost.json`;
`slurm/bench_mosaic_5gpc.sbatch` (queued, cancelled after 30 min in the debug queue; the same runs were done on the jupyter A100-80GB).

**The periodic-code mosaic and what "sufficient stitching" required.** Neither code has open boundaries: a tile = core C^3 + buffer B, cut from the
global linear field, evolved as its OWN periodic box (2LPT + 1x PM), core lattice particles kept (Lagrangian ownership), stitched. Naive tiles
fail in the PHASES: the tile's 2LPT comes from its own periodic FFT and misses every mode longer than the tile, the tile's bulk flow included --
pmwd C 256 / B 32 stitched vs pmwd's own full box: 1 - r 1.7e-2 at k 0.1-0.2, 9.7e-2 at 0.3-0.5 (power fine). The fix (`MOSAIC_LS=1`): add at
every core particle the missing linear displacement psi_1(global) - psi_1(tile) at a = 1 (one global FFT at the IC stage + one tile FFT, ~0.02-
0.3 s per tile on the GPU). With it, stitching vs the code's own full box at B = 64: pmwd 1 - r 5e-5 / 5e-4 at k 0.1-0.2 / 0.3-0.5 (+0.2/+0.4% P),
JaxPM 1e-5 / 1e-4 -- under 10% of each code's own error vs Quijote: B = 64 + large-scale correction is the sufficient mosaic. Third-party bug
worked around: JaxPM 0.1.6 crashes when the particle count is not a multiple of 2^24 (the remainder chunk gets a Python-int offset); patched at
runtime in the harness (`enmesh` offset coerced), values unchanged.

**Accuracy of the stitched mosaics vs Quijote (whole box, dx 1.953, z = 0; P - 1 and 1 - r):**

| mosaic | k 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 |
|---|---|---|---|---|
| **ours, 8 open C = 256 tiles, 1x / 8 + in-loop PGD** | -1.2% 2.9e-4 | -1.6% 9.1e-4 | -1.3% 2.6e-3 | -4.3% 7.2e-3 |
| pmwd 1x / 16, C 256 + B 64 + LS | -3.0% 5.5e-4 | -6.0% 1.8e-3 | -11.3% 6.0e-3 | -19.9% 1.6e-2 |
| JaxPM 1x / 16, same | -7.8% 1.1e-3 | -10.8% 3.2e-3 | -16.1% 9.2e-3 | -24.6% 2.5e-2 |
| JaxPM 1x / 64, same | -1.1% 3.0e-4 | -3.0% 8.7e-4 | -7.1% 2.8e-3 | -15.1% 9.5e-3 |

**The 5 Gpc/h cube (2560^3 = 16.8 G particles), one A100-80GB per tile, warm, tiles independent (wall = GPU-h / GPUs):** each code at its largest
tile that fits -- ours C = 512 + 24 + 8 (125 tiles of 1 Gpc/h); pmwd / JaxPM 512^3 periodic tiles = core 384 + 2 x 64 (343 tiles, 2.37x particle
overhead); JaxPM's gradient needs 348 GiB at 512^3 and 137 GiB at 384^3, so its gradient mosaic is 256^3 tiles = core 128 + 2 x 64 (8,000 tiles,
8x overhead). Gradient = forward + backward for every code.

| method | tiles | s / tile fwd | s / tile grad | GPU-h fwd | GPU-h grad |
|---|---|---|---|---|---|
| **ours, FULL model (FFT-free ICs + N-body + crossing + HEFT painting)** | 125 | 7.25 | 23.4 | **0.25** | **0.81** |
| pmwd 1x / 16 (+ LS) | 343 | 4.39 | 20.1 | 0.42 | 1.92 |
| JaxPM 1x / 16 (+ LS) | 343 (grad 8,000 x 256^3) | 4.37 | 1.85 | 0.42 | 4.10 |
| JaxPM 1x / 64 (+ LS) | 343 (grad 8,000 x 256^3) | 16.0 | 7.37 | 1.53 | 16.4 |

Reading: ours is both the cheapest and the most accurate mosaic -- 1.7x fewer GPU-h than pmwd / 16 for the forward and 2.4x for the gradient
while ~5 points better in P at k 0.3-0.5 and 2x better in 1 - r; 6x / 20x fewer than JaxPM / 64, the only periodic configuration near our phases.
The periodic codes pay twice for having no open boundary: the buffer overhead (2.37x particles at 512^3 tiles; 8x for JaxPM's gradient) and a
GLOBAL IC stage they cannot avoid -- the 2560^3 linear field and its global psi_1 for the large-scale correction need a distributed FFT, NOT
counted in their rows; ours includes its FFT-free ICs per tile. Not done: ours N-body-only at C = 512 (bench_lc_nbody_only OOMs at C = 512: it has
no memory planner; at C = 256 it reads 4.7 / 14.8 s per Gpc^3 fwd / grad); a lightcone version (ours has the crossing and the chunk-wise stop
built in, ~-30% at R = 5; the periodic mosaics would need both added). Timings on the jupyter A100-80GB, one code at a time.

**PM-only timings (same day; user: "run the PM-only timings for a more fair comparison").** Ours = the dynamics alone on the production C = 512 + 24
+ 8 tile (`bench_lc_nbody_only.py`: 2LPT start + B_k precompute + 8 BullFrog steps with the fused in-loop PGD + the lightcone crossing; no ICs,
no painting; the script now frees the production model's caches after capturing the chunk's inputs -- it OOMed at C = 512 before; peak 68 GiB);
pmwd / JaxPM = their LPT + PM per tile, without the large-scale correction. `results/bench_lc_nbody_only_c512_5gpc.json`, `mosaic_5gpc_cost.json`
(`pm_only`). Gradient = forward + backward. Particles evolved = tiles x evolved particles per tile / 2560^3.

| PM only, 5 Gpc/h cube | tiles | s / tile fwd / grad | GPU-h fwd / grad | ns per particle-step (fwd) | particles evolved |
|---|---|---|---|---|---|
| **ours 1x / 8 + in-loop PGD** | 125 | 3.39 / 13.6 | **0.12 / 0.47** | 2.41 | 1.31x |
| pmwd 1x / 16 | 343 | 4.12 / 20.1 | 0.39 / 1.92 | 1.92 | 2.74x |
| JaxPM 1x / 16 | 343 (grad 8,000 x 256^3) | 4.35 / 1.85 | 0.42 / 4.10 | 2.03 | 2.74x (grad 8x) |
| JaxPM 1x / 64 | 343 (grad 8,000 x 256^3) | 16.0 / 7.37 | 1.52 / 16.4 | 1.86 | 2.74x (grad 8x) |

Reading: per particle-step the three PM engines are within ~25% of each other (FFT PM codes 1.9-2.0 ns, ours 2.4 ns incl. the fused PGD force and
the crossing); the 3.3x (pmwd / 16) to 13x (JaxPM / 64) gap in the cube comes from the mosaic, not the PM: 2.1x fewer particles evolved (open
tiles with a 24-cell buffer vs periodic tiles that need 64 + the large-scale correction), 2-8x fewer steps for the same or better accuracy (8 +
in-loop PGD vs 16-64), and a gradient that fits the big tile (JaxPM's gradient is forced onto 8x-overhead 256^3 tiles). The comparison at matched steps would be ours 1x / 16 without PGD (7.8 / 25.8 s per Gpc^3 at C = 256, sweep) -- still
fewer particles evolved, and worse accuracy than our 8-step + PGD default.

**In-loop PGD removed from the default (same day; user: "Take out the in-loop PGD, remove that as default").** `LH_PGD=auto` is now OFF for new runs
at every mesh (`LH_PGD=on` still builds it; runs stamped with PGD on keep it). The 5 Gpc/h rows above recomputed with the PGD-free default
(`mosaic_5gpc_cost.json`; with-PGD rows kept):

| ours, 5 Gpc/h cube (125 C = 512 tiles) | s / tile fwd / grad | GPU-h fwd / grad | stitched mosaic vs Quijote, k 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75 |
|---|---|---|---|
| **N-body only, 1x / 8, no PGD (default)** | 2.91 / 12.4 | **0.10 / 0.43** | -0.9 / -2.8 / -6.7 / -13.7%; 1 - r 2.8e-4 / 8.2e-4 / 2.4e-3 / 7.4e-3 |
| full model, 1x / 8, no PGD (default) | 6.94 / 23.1 | 0.24 / 0.80 | same field |
| N-body only, 1x / 8 + in-loop PGD (opt-in) | 3.39 / 13.6 | 0.12 / 0.47 | -1.2 / -1.6 / -1.3 / -4.3%; 1 - r 2.9e-4 / 9.1e-4 / 2.6e-3 / 7.2e-3 |

PM only, the engines are now equal per particle-step (ours 2.07 ns, pmwd 1.92, JaxPM 1.86-2.03); against pmwd / 16 (0.39 / 1.92 GPU-h; -3.0 / -6.0 /
-11.3 / -19.9%, 1 - r 5.5e-4 .. 1.6e-2) the PGD-free mosaic is 3.9x / 4.5x cheaper and still better in both P and r at every band; against JaxPM / 64
(1.52 / 16.4 GPU-h; -1.1 / -3.0 / -7.1 / -15.1%, 1 - r 3.0e-4 .. 9.5e-3) 15x / 38x cheaper at equal-or-better accuracy. Observed once: the first (cold)
full-model gradient at C = 512 without PGD logged a 39.8 GiB BFC allocation failure and took 211 s (83 s with PGD); XLA recovered, warm passes normal
(16.1 s backward) -- the memory plan sits close to the device without the PGD terms; worth a look before a production launch on the BFC pool.

**Oversimulation, buffers, and the periodic 1 Gpc/h box (same day; user: "How are we accounting for the oversimulation of these FFT-based codes? How
does their buffer compare to ours? How do these numbers differ for periodic 1 Gpc boxes?").**
* Accounting: every GPU-h above counts every particle a code EVOLVES, buffers included: ours (512 + 2 x 24)^3 per 512^3 core = 1.31x (the 8-cell
  ghost shell is 2LPT-only lattice points, deposited but not stepped; mesh 576^3 = 1.42x); pmwd / JaxPM 512^3 per 384^3 core = 2.37x, x 1.16 for
  the 7 x 384 = 2688 > 2560 over-coverage = 2.74x; JaxPM's gradient 256^3 per 128^3 = 8x. Not counted for them: the global IC stage (the 2560^3
  linear field and its global psi_1 for the large-scale correction).
* Buffers: ours 24 evolved cells (47 Mpc/h) + 8 ghost cells (16 Mpc/h); theirs 64 cells (125 Mpc/h) + the large-scale displacement correction.
  Ours can be thin because the tile is not alone: the long range comes from outside every step (per-epoch B_k from the global 2LPT source and
  LPT boundary values), so the buffer only absorbs the short-range reach and the in/out flow. A periodic tile has no external force at all; its
  buffer must hide a wrapped, discontinuous boundary, and the missing long modes are patched only linearly after the fact. Stitching error: ours
  8 x C = 256 tiles vs one C = 512 tile of the same box: identical to every printed digit (-0.9 / -2.8 / -6.7 / -13.7%, 1 - r 2.8e-4 / 8.2e-4 /
  2.4e-3 / 7.4e-3); theirs at B = 64: +0.2..+0.6% in P, 1 - r 5e-5 .. 1e-3 vs their own full box. At B = 32 (1.84x particles, ~0.26 GPU-h forward
  for pmwd, estimated by volume) their stitching error is ~20% of pmwd's own error at k 0.3-0.5 -- still ~2.5x our forward cost.
* Periodic 1 Gpc/h box (no mosaic, no buffer, no correction for the FFT codes; one A100-80GB, warm; P - 1 and 1 - r vs Quijote at k 0.1-0.2 / 0.2-0.3
  / 0.3-0.5 / 0.5-0.75, recomputed on common bands):

| | steps | fwd | grad | k 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 |
|---|---|---|---|---|---|---|---|
| ours, periodic box (split force, record meta_ours_cic_a0.1_n8_2lpt) | 8 | 2.79 s | -- | | | | |
| ours, the box as one C = 512 open tile (convf; 1.31x redundant buffer) | 8 | 2.91 s | 12.4 s | -0.9% 2.8e-4 | -2.8% 8.2e-4 | -6.7% 2.4e-3 | -13.7% 7.4e-3 |
| pmwd 1x / 16 | 16 | 4.12 s | 15.3-20.1 s | -3.2% 5.1e-4 | -6.3% 1.7e-3 | -11.7% 5.6e-3 | -20.4% 1.6e-2 |
| JaxPM 1x / 16 | 16 | 4.35 s | does not fit (348 GiB) | -8.0% 1.1e-3 | -11.0% 3.3e-3 | -16.4% 9.4e-3 | -24.9% 2.6e-2 |
| JaxPM 1x / 64 | 64 | 16.0 s | does not fit | -1.3% 3.0e-4 | -3.2% 8.9e-4 | -7.4% 2.9e-3 | -15.5% 9.6e-3 |

  For a periodic 1 Gpc/h box the advantage shrinks from ~4x to ~1.4x vs pmwd (fewer steps for better accuracy; the engines are equal per particle-
  step) and ~5.5x vs JaxPM / 64 at equal accuracy. The rest of the 5 Gpc/h gap is the mosaic itself: ~2.1x fewer particles evolved, and no
  global IC stage.

**How thin can our evolved buffer be? (same day; user: "How much can we shrink our evolved buffer when using lagrangian seams for stitching mosaics?
How much time does this save?").** The mosaic already stitches on Lagrangian seams (a tile owns the particles whose lattice point is in its core).
Stitching error of the 8-tile C = 256 mosaic (1x / 8, no PGD, 8-cell 2LPT ghost layer kept) vs the SAME box as one seamless tile, per buffer B
(`results/mosaic_buffer_scan_stitching.json`; harness `quijote_hr_matched_forward.py run fid512 B`):

| B (cells) | P - 1, k 0.05-0.1 / 0.3-0.5 / 1-1.5 | 1 - r, k 0.1-0.2 / 0.3-0.5 / 1-1.5 | P - 1 vs Quijote at 0.3-0.5 |
|---|---|---|---|
| 24 (production) | 0 / 0 / 0 | 9e-9 / 6e-8 / 6e-7 (float noise) | -6.69% |
| 16 | +0.004 / +0.005 / +0.010% | 4e-8 / 2e-7 / 2e-6 | -6.68% |
| **8** | -0.02 / +0.03 / +0.20% | 1.4e-6 / 1.0e-5 / 1.2e-4 | -6.66% |
| 4 | -0.19 / -0.10 / +0.08% | 2.2e-5 / 1.1e-4 / 1.2e-3 | -6.78% |
| 0 | -1.65 / -1.11 / -1.43% | 3.1e-3 / 1.8e-2 / 1.5e-1 | -7.72% |

B = 8 (16 Mpc/h evolved + 16 Mpc/h of 2LPT ghosts) keeps the seams 200x below the model's own 1 - r at k 0.3-0.5; B = 4 starts to move the low-k
power; B = 0 fails. Times on the production C = 512 tile (no PGD, one A100-80GB, warm):

| B | evolved particles | N-body only fwd / bwd | full model, BFC pool: fwd / bwd | full model, platform allocator: fwd / bwd |
|---|---|---|---|---|
| 24 | 1.31x | 2.91 / 9.45 s | 6.94 / 16.14 s (one 39.8 GiB BFC failure, recovered) | 8.36 / 17.33 s |
| 16 | 1.18x | 2.66 / 4.72 s | OOM (39.8 / 47.0 GiB BFC failures, fatal) | 7.47 / 12.71 s |
| **8** | **1.10x** | **2.49 / 4.27 s** | **6.11 / 9.16 s** | 7.13 / 10.99 s |

B = 24 -> 8: forward -12..-15%, backward -37..-55%, forward + gradient -29% (platform) / -34% (BFC); the backward gains far more than the 16% fewer
particles -- at B = 24 the tile sits next to the device (resident plan 70.7 of 75.3 GiB) and the backward pays for it (2x slower N-body backward
at 24 than at 16 for 8% more particles; XLA rematerialisation is the likely mechanism, not verified). 5 Gpc/h cube (125 tiles), full model
fwd + grad: 0.80 -> 0.53 GPU-h; N-body only 0.10 / 0.43 -> 0.086 / 0.23 GPU-h. Caveats before making B = 8 the production default: this stitching
test used the harness's global long range; the production lptbc Dirichlet window should be re-gated at B = 8 (`gate_lc_speed_equivalence.py`),
and HEFT painting near the seams checked. SEPARATE PRODUCTION RISK found here: without the in-loop PGD (now the default) the planner picks the
resident layout at B = 16 / 24 and the BFC pool fails on a ~40 GiB block (fatal at 16, a slow recovery at 24); the planner's 8 GiB fragmentation
allowance is too small for single blocks of that size -- use LH_ALLOC=platform or force the lean layout until fixed.

## Addendum 2026-11-14: matched DISCO-DJ, and the four reference analyses

User: "compare against each of these directly as best able. In particular: how do we compare in runtime to matched DISCO-DJ?" (arXiv 2602.06463,
2606.10020, 2304.09193, 2510.05206).

**DISCO-DJ at our configuration** (`investigations/bench_discodj_matched.py`, `results/bench_discodj_matched_mf*_n*.json`): the local DISCO-DJ
checkout (a687972) evolves the SAME matched linear field (Quijote fid. #0, injected as its linear potential `_ics["fphi"]`) with its native
pipeline: 2LPT (exact growth) at a = 0.1, BullFrog, FFT PM with CIC and 4th-order gradient, 512^3 particles in a periodic 1 Gpc/h box, one
A100-80GB, warm. Gradient = forward + DISCO-DJ's adjoint (w.r.t. the linear potential). Absolute check: evolved sigma 5.10-5.23, skew 33-36,
max 1440-1670.

| 1 Gpc/h, 512^3 | fwd | grad | ns / particle-step (fwd) | P - 1, k 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75 | 1 - r same bands |
|---|---|---|---|---|---|
| DISCO-DJ 1x / 6 | 0.96 s | 7.26 s | 1.19 | -0.90 / -2.74 / -6.63 / -13.75% | 3.0e-4 / 8.9e-4 / 2.7e-3 / 8.7e-3 |
| **DISCO-DJ 1x / 8** | **1.15 s** | **8.74 s** | 1.07 | -0.86 / -2.66 / -6.51 / -13.77% | 2.9e-4 / 8.4e-4 / 2.6e-3 / 8.2e-3 |
| DISCO-DJ 1x / 16 | 1.92 s | 14.7 s | 0.89 | -0.84 / -2.64 / -6.57 / -14.15% | 2.7e-4 / 7.9e-4 / 2.4e-3 / 7.9e-3 |
| DISCO-DJ 2x / 16 | 6.51 s | process dies after the forward (memory, twice) | -- | -- | -- |
| ours, periodic box (split force record), 1x / 8 | 2.79 s | -- | | | |
| **ours, production open tile C = 512 + 24 (1.31x particles), N-body only, 1x / 8** | **2.91 s** | **12.4 s** | 2.07 | -0.93 / -2.77 / -6.69 / -13.68% | 2.8e-4 / 8.2e-4 / 2.4e-3 / 7.4e-3 |
| ours, same tile at B = 8 (1.10x particles; stitching gate pending) | 2.49 s | 6.76 s | 2.07 | | |

Reading: **on one periodic 1 Gpc/h box DISCO-DJ is ~2.5x faster than us in the forward at the same accuracy** (its FFT PM: ~1.1 ns per
particle-step vs our 2.1 ns for the FFT-free real-space Gaussian-sum force + per-step lightcone crossing + per-epoch B_k); in the GRADIENT we are
1.4x slower at the production buffer (12.4 vs 8.7 s) and 1.3x faster at B = 8 (6.8 s). Accuracy at matched steps is equal to the printed
digits (same integrator family, same 2LPT start, same mesh). Where the comparison turns is the large volume: DISCO-DJ is a single-device
periodic code (as pmwd), so a 5 Gpc/h cube is either a distributed FFT (not in this checkout) or a periodic-tile mosaic with the
buffer-64 + large-scale-correction stitching measured above (2.74x particles): 343 x (1.15 + ~0.27 s LS) = 0.135 GPU-h forward and 343 x
8.74 s = 0.83 GPU-h gradient, against ours 0.10 / 0.43 (B = 24) or ~0.086 / 0.23 (B = 8, if it passes the gate) -- ours 1.35-1.6x cheaper
forward and 2-3.6x cheaper gradient there, with no global IC stage. DISCO-DJ's own paper (abstract; body not readable in the fetch) claims
per-cent P at k ~ 0.2 with 6 steps for 512^3 "in a few seconds": consistent with 0.96 s here.

**The other three analyses (none reports a per-forward or per-gradient time; compared at the level they report):**

| paper | forward model / sampler | volume, resolution | reported cost | ours at the same volume / resolution |
|---|---|---|---|---|
| ELUCID-DESI I (Hong+ 2026, 2602.06463) | FastPM, 10 steps from z = 127; HMC on delta(k); CPU MPI | 1 Gpc/h, 256^3 .. 1024^3 (4096^3 planned) | ~71 core-h per HMC iteration at 1024^3 (1 forward + adjoint; Table 1, from summary); 11,312 core-h per 160-step run | 1024^3 in 1 Gpc/h is 8 C = 256 tiles at dx 0.98 (not our production spacing): our dx = 0.98 forward 87 s / Gpc^3 dynamics on 4 GPUs (harness, 2x / 24) = ~0.1 GPU-h forward, ~0.4 GPU-h forward + gradient (gradient ~3x, estimated) per HMC iteration; CPU-h and GPU-h are different currencies |
| Manticore II (McAlpine+ 2026, 2606.10020) | BORG COLA, HMC; 64 tiles of 1024 Mpc/h with 16-voxel (64 Mpc/h) buffers, inferred independently | (4 Gpc/h)^3 at 4 Mpc/h (1024^3 effective) | 0.5-1.5e6 CPU-h per tile, ~3e7 CPU-h total; 15 independent samples | the same volume at 2x finer spacing (dx 1.95) is 64 of our C = 512 tiles: 64 x 23 s fwd + grad ~ 0.4 GPU-h per HMC gradient over the whole volume; their tiles are NOT coupled (independent posteriors) while ours share one field via the LPT boundary / B_k |
| Stopyra+ 2023 (2304.09193) | BORG COLA20, HMC, 2M++ | 677.7 Mpc/h, 512^3 particles (dx 1.32), z = 0 | not stated (15,000 HMC steps) | 0.31 Gpc^3 at dx 1.32: ~1 C = 512-size tile at finer spacing, a few s per forward + gradient |

These three are CPU BORG / MPI pipelines; none is GPU, so the comparison is necessarily coarse (per-iteration CPU-h vs GPU-h). Their
reported step counts (COLA 10-20, FastPM 10 from z = 127) bracket ours (8 BullFrog steps from 2LPT at z = 9). Manticore's tiling is the
closest relative of our mosaic in structure (independent cubes + buffers), but its tiles are independent inferences, not one field.

**Buffer gates on the PRODUCTION path, and the planner fix (2026-11-13/14; user: "gate check remaining production issues at 8, ensure mosaics are
fine regardless of LPT input").** `gate_lc_speed_equivalence.py` (method of GRAVITY_SPLIT_RESULTS "Buffer width with the chunk-local long range"):
seamless reference = the 1 Gpc/h box as ONE C = 512 tile wrapping onto itself; mosaics = 2 x 2 x 2 C = 256 tiles; full production model (lptbc,
convf, Hermite crossing + chunk stop, FFT-free ICs, potential-FoG HEFT, no PGD), platform allocator; `results/gate_lc_speed_equivalence_bg*.json`.
Worst shell to k = 1.6, galaxy g / matter m / gradient ge (P - 1, 1 - r):

| condition | B = 24 | B = 16 | B = 8 |
|---|---|---|---|
| default (seed 0, a 0.1, 8 steps) | g 2e-4 / 1.5e-5; m 2e-4 / 8e-6; ge 6e-5 | g 1.9e-4 / 1.8e-5; m 2e-4 / 9e-6; ge 9e-5 | g 5.6e-3 / 8.7e-4; m 1.3e-3 / 1.3e-4; ge 1.3e-3 |
| seed 1 | g 1.7e-4 / 2.6e-5; ge 9e-5 | -- | g 3.8e-3 / 6.7e-4; m 1.6e-3 / 1.2e-4; ge 1.2e-3 |
| 2LPT start a = 0.05 | -- | -- | g 5.3e-3 / 9.6e-4; m 1.8e-3 / 1.7e-4; ge 1.5e-3 |
| 2LPT start a = 0.2 | -- | -- | g 5.8e-3 / 7.9e-4; m 7.7e-4 / 9.4e-5; ge 1.0e-3 |
| 16 steps | -- | -- | g 5.6e-3 / 8.8e-4; m 1.3e-3 / 1.3e-4; ge 1.3e-3 |
| mixture FoG (no potential depth) | -- | g 2.3e-4 / 1.7e-5; m 2e-4 / 9e-6; ge 5e-5 | g 5.4e-3 / 9.3e-4; m 1.3e-3 / 1.3e-4; ge 1.0e-3 |

Readings: (1) the outcome does not depend on the LPT input (realisation, start epoch 0.05-0.2, step count). (2) B = 8 FAILS on the production
path although the matter-only harness passed it: the galaxy field carries a BROADBAND seam error (1 - r 2e-4..9e-4 at every k incl. k = 0.01,
P -0.55% at the lowest k) -- the HEFT operators need more halo than 8 cells near a core edge; it is NOT the potential FoG (the mixture FoG gives
the same error). (3) B = 16 is as clean as B = 24 everywhere (the old split-force record's knee at 24 is gone under convf). **Production minimum:
B = 16.** Production C = 512 tile, BFC pool, after the planner fix below: B = 24 6.76 / 15.14 s, **B = 16 6.51 / 10.30 s fwd / bwd (-23% fwd +
grad)**. The driver takes B on its command line and B is NOT pinned per run: changing it mid-run changes the model -- set it only for new runs.

**Planner fix (`plan_mem`, `LH_MEM_BFC_BWD_FRAC`, default 0.72):** on the BFC pool the resident layout's fused backward needs ONE contiguous ~40-47
GiB temporary; without the in-loop PGD (now the default) that failed at C = 512 (B = 16 fatal, B = 24 a slow recovery) although the flat 8 GiB
allowance passed. The planner now takes the lean layout when the fused backward's plan exceeds 0.72 of the free pool (measured 0.68 at B = 8,
0.76 at B = 16, 0.82 at B = 24). Verified: B = 16 and 24 pick lean on BFC and run (6.51 / 10.30 and 6.76 / 15.14 s), no allocation failure.

## Addendum 2026-11-14 (b): BORG-style COLA vs ours at matched resolution and scale

User: "Run a more full comparison of BORG COLA vs ours, at matched resolution, scale, etc". **(Update, same day: BORG 2.1.2 WAS then built -- see addendum (c): the public release has no tCOLA and an unregistered PM, so the FastPM stand-in stays.)** **BORG itself was not run:** `aquila-borg` 2.1.2 (PyPI)
contains BORG's PM / tCOLA forward (`extra/borg`, `tCOLA` flag in `model_generator.cpp`) but ships source-only for Python 3.12; compiling it was
not authorised in this session. Stand-in: FastPM's `force_mode = "cola"` (the same temporal COLA, Tassev+ 2013, as BORG's tCOLA; `growth_mode =
"LCDM"`, which FastPM's own source requires for COLA) at BORG's PUBLISHED settings -- COLA20 / COLA10 / PM10 from z = 69, steps linear in a
(Stopyra+ 2023 COLA20; Jasche & Lavaux 2019 PM10; Manticore II), on the SAME matched Quijote field, 512^3 / 1 Gpc/h (dx 1.95), z = 0, one CPU node
(2 x 64-core Milan, 128 ranks), wall incl. IC read + snapshot (`slurm/bench_borglike_cola.sbatch`, `results/bench_borglike_cola_bands.json`).

| configuration | hardware | wall | P - 1, k 0.1-0.2 / 0.2-0.3 / 0.3-0.5 / 0.5-0.75 | 1 - r same bands |
|---|---|---|---|---|
| **ours, 1x / 8 from 2LPT a = 0.1 (production)** | 1 A100 | **2.9 s N-body, 6.9 s full model** | -0.93 / -2.77 / -6.69 / -13.68% | 2.8e-4 / 8.2e-4 / 2.4e-3 / 7.4e-3 |
| DISCO-DJ 1x / 8 (matched, addendum above) | 1 A100 | 1.15 s | -0.86 / -2.66 / -6.51 / -13.77% | 2.9e-4 / 8.4e-4 / 2.6e-3 / 8.2e-3 |
| COLA20 from z = 69, 1x (BORG COLA20 settings) | 1 CPU node | 47.4 s | -3.31 / -6.51 / -12.73 / -22.93% | 2.7e-3 / 9.3e-3 / 2.9e-2 / 7.4e-2 |
| COLA10 from z = 69, 1x | 1 CPU node | 28.1 s | -2.86 / -7.32 / -15.55 / -26.23% | 5.6e-3 / 2.2e-2 / 7.5e-2 / 2.0e-1 |
| PM10 from z = 69, 1x (BORG PM10 settings) | 1 CPU node | 28.3 s | -3.21 / -6.40 / -12.22 / -21.71% | 4.2e-4 / 1.5e-3 / 5.3e-3 / 1.6e-2 |
| COLA20 from z = 69, 2x mesh | 1 CPU node | 127.7 s | +1.55 / +1.99 / +1.76 / -0.53% | 3.9e-4 / 1.1e-3 / 2.9e-3 / 6.9e-3 |
| COLA16 from a = 0.1, 1x (2026-11-02) | 1 CPU node | 41.7 s | -0.52 / -2.16 / -6.06 / -13.95% | 2.6e-4 / 7.6e-4 / 2.5e-3 / 8.7e-3 |
| COLA10 from a = 0.1, 2x (2026-11-02) | 1 CPU node | 72.4 s | +1.03 / +1.07 / +0.12 / -3.24% | 3.0e-4 / 8.4e-4 / 2.3e-3 / 6.3e-3 |

Readings: (1) At BORG's 1x settings our production forward is 2x more accurate in power at k 0.3-0.75 and 10x better in 1 - r than COLA20, and
1.5-2x better in 1 - r than PM10, in 2.9 s on one GPU against 28-47 s on a 128-core CPU node. (2) COLA from z = 69 with steps LINEAR IN a loses
phases badly at the 1x mesh (COLA10 1 - r 7.5e-2 at k 0.3-0.5) while the same FastPM COLA from a = 0.1 is fine (2.5e-3): the big early steps,
not COLA as such -- whether BORG's own tCOLA shows this is NOT tested here. (3) With the 2x force mesh COLA20 reaches ~2% power to k 0.75 and our
1 - r at 0.3-0.5, at 128 s per CPU node; our 2x / 16 (19.4 s / Gpc^3 N-body at C = 256, GPU) is the like-for-like. (4) Matched SCALE: Manticore's
tiles are 1024 Mpc/h at 4 Mpc/h (256^3); our IC / tracer stack is pinned to dx = 1.953 (FFT-free IC asserts it), so ours was not run at 4 Mpc/h.

## Addendum 2026-11-14 (c): Manticore-style mosaic timings and accuracy, BORG-style COLA (FastPM stand-in) vs ours

User: "Use fastPM stand-in, get mosaic timings and confirm that we can outperform them on the BORG/MANTICORE style analyses". **Why the stand-in:**
`aquila-borg` 2.1.2 was built (native AVX, separate env `/pscratch/sd/c/cjacobus/bench_codes/borg_env`; matched ICs by exact response inversion,
`investigations/borg_make_ic.py`, round trip 2.4e-12), but the PUBLIC release contains no tCOLA (no COLA source anywhere) and its PM is deprecated,
uncompiled and unregistered (`PM_CIC` -> "Invalid model name"); only 2LPT / linear run. Real BORG tCOLA needs the Aquila-consortium code.

**Geometry (Manticore II, 2606.10020 sec 2.2):** (4096 Mpc/h)^3 = 4 x 4 x 4 = 64 PERIODIC tiles of 1024 Mpc/h on 256^3 (dx = 4 Mpc/h), a 64 Mpc/h
(16-voxel) buffer inside each face (outer 8 voxels prior-only, inner 8 shared galaxies), tiles inferred independently (one chain each), 224^3 cores
concatenated. Their COLA steps / mesh are not stated there; stand-in = BORG's published COLA20 (2LPT at z = 69, 20 steps linear in a) in FastPM
`force_mode = cola`, 1x and 2x force mesh. Runs: `slurm/bench_borglike_manticore.sbatch` (job 61295798, one CPU node), `investigations/borglike_manticore.py`
(matched Quijote field truncated to 256^3 exactly; absolute check: band-limited sigma_8 0.8329 vs 0.834); record `results/borglike_manticore.json`.

**Accuracy on the SAME 256^3 grid vs Quijote (exact Fourier truncation; each field at its own native mesh first). P - 1 / 1 - r:**

| forward | spacing | k 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 |
|---|---|---|---|---|---|---|
| COLA20 z 69, 1x (Manticore-res stand-in) | 4 Mpc/h | -7.3% / 6.6e-3 | -15.8% / 4.2e-2 | -27.0% / 0.12 | -42.9% / 0.29 | -56.3% / 0.55 |
| COLA20 z 69, 2x mesh | 4 Mpc/h | +1.4% / 1.9e-4 | +3.0% / 1.5e-3 | +4.0% / 4.8e-3 | +1.7% / 1.4e-2 | +0.3% / 7.4e-2 |
| COLA10 z 69, 1x | 4 Mpc/h | -10.6% / 1.7e-2 | -20.5% / 0.12 | -28.6% / 0.35 | -34.8% / 0.75 | -44.0% / 1.0 |
| PM10 z 69, 1x | 4 Mpc/h | -4.4% / 1.3e-3 | -11.3% / 8.2e-3 | -22.1% / 2.6e-2 | -38.6% / 7.6e-2 | -53.5% / 0.20 |
| COLA20 z 69, 1x | 1.95 | -1.3% / 3.7e-4 | -3.3% / 2.7e-3 | -6.5% / 9.3e-3 | -12.7% / 2.9e-2 | -22.9% / 7.4e-2 |
| COLA20 z 69, 2x | 1.95 | +0.9% / 6.4e-5 | +1.6% / 3.9e-4 | +2.0% / 1.1e-3 | +1.8% / 2.9e-3 | -0.5% / 6.9e-3 |
| **ours 1x / 8 (production, no PGD)** | 1.95 | +0.02% / 4.8e-5 | -0.9% / 2.8e-4 | -2.8% / 8.2e-4 | -6.7% / 2.4e-3 | -13.7% / 7.4e-3 |
| ours 2x / 16 | 1.95 | +0.2% / 4.8e-5 | -0.0% / 3.0e-4 | -0.7% / 8.8e-4 | -2.0% / 2.3e-3 | -4.8% / 6.1e-3 |

Absolute evolved check on the 256^3 grid: Quijote sigma 3.20 / skew 11.9; COLA20 1x at dx 4 sigma 2.27 / skew 28 (frac > 10: 0.49% vs 1.14%) -- the
coarse 1x run is visibly under-collapsed, not merely smoothed.

**Cost of one forward / gradient over the WHOLE Manticore volume (68.7 Gpc^3).** Stand-in wall per run incl. IC read + snapshot (64 ranks beat 128 at
256^3: 10.5 vs 16.4 s, identical field). FastPM has no adjoint: gradient = 2-3x forward ASSUMED (BORG's adjoint is analytic; its cost ratio is not measured here).

| forward model | particles | per tile | node-h fwd | node-h grad |
|---|---|---|---|---|
| COLA20 1x, 64 tiles x 256^3 (Manticore res) | 1.07e9 | 10.5 s, 1 CPU node | 0.19 CPU-node-h | 0.37-0.56 (assumed) |
| COLA20 2x, same | 1.07e9 | 20.9 s | 0.37 | 0.74-1.12 |
| COLA20 1x at dx 1.95 (512^3 / Gpc^3) | 9.0e9 | 47.4 s / Gpc^3 | 0.90 | 1.8-2.7 |
| COLA20 2x at dx 1.95 | 9.0e9 | 127.7 s / Gpc^3 | 2.44 | 4.9-7.3 |
| **ours, production C 512 + 16 tile, FULL model (FFT-free ICs + N-body + crossing + HEFT)** | 9.0e9 | 6.51 / 16.81 s, 1 A100 | **0.031 GPU-node-h** (0.12 GPU-h) | **0.080 GPU-node-h** (0.32 GPU-h) |

**Readings.** (1) At Manticore's own resolution and BORG's published 1x COLA20, the forward misses Quijote by -16% in P and 1 - r 4e-2 already at
k 0.1-0.2 (-27% / 0.12 at 0.2-0.3): ours at 2x finer spacing is 17x (1x) better in power and 150x better in 1 - r there. Even with a 2x force mesh
the 4 Mpc/h forward is 5x worse in 1 - r than ours at k 0.1-0.5 (sampling at dx 4 caps it). (2) Ours evaluates the whole (4.1 Gpc/h)^3 volume at
8x Manticore's particles for 0.031 / 0.080 GPU-node-h per forward / gradient, against 0.19 / ~0.4-0.6 CPU-node-h for the stand-in at their 8x
fewer particles: 6x / ~5-7x fewer node-hours at 8x the resolution; at matched dx 1.95 the stand-in needs 0.9 / ~2-3 CPU-node-h (29x / ~23-34x).
Node-hours on different node types are not the same currency (NERSC allocates GPU and CPU node-hours separately), but no plausible charge factor
closes 20-30x. (3) The stand-in is a FAST proxy for BORG: Manticore's reported 0.5-1.5e6 CPU-h per tile over its 3,250-10,500 MCMC steps implies
128-1,238 stand-in forwards per MCMC step -- more than an HMC trajectory of (fwd + adjoint) x leapfrog plausibly needs, so BORG itself costs at
least what the stand-in does; the claim above is conservative. (4) Stitching: Manticore's tiles are independent periodic boxes with a 64 Mpc/h buffer.
The same naive periodic tiling as a FORWARD model (pmwd, C 256 / B 32 = 62.5 Mpc/h buffer, addendum 2026-11-13) misses the super-tile modes and
bulk flows: vs its own full box -4.0% / +4.6% P at k < 0.05 and 1 - r 1.7e-2 / 4e-2 / 9.7e-2 at k 0.1-0.2 / 0.2-0.3 / 0.3-0.5; our open-tile
mosaic at B = 16 is 2e-4 / 9e-6 (matter P / 1 - r, worst shell) against its seamless reference, one field over the whole volume. Caveats: in an
inference each tile's ICs absorb part of that phase error against data (it matters most for velocities / kSZ and for modes longer than a tile);
Manticore's cores are 896 Mpc/h, larger than the 500 Mpc/h test cores, so its low-k stitching error is smaller than the pmwd figure; ours cannot run
at dx 4 (IC / tracer stack pinned to dx 1.953), so every "ours" row is at 2x finer spacing, i.e. MORE work than Manticore does.

## Addendum 2026-11-14 (d): the 5 Gpc/h cube actually run -- ours vs DISCO-DJ

User: "actually run timings on the 5 Gpc cube for ours and DISCO-DJ, see how much our mosaic helps us". Cube = 5 Gpc/h, 2560^3 particles, dx 1.953,
z = 0 / full-sky lightcone, both codes 1x mesh, 8 BullFrog steps from 2LPT at a = 0.1, CIC, float32. Record: `results/bench_5gpc_cube_ours_vs_discodj.json`.
All times WARM (each worker's first, compiling tile replaced by the median).

**What ran.** DISCO-DJ (no multi-GPU in the checkout) = its sufficient periodic-tile mosaic (B = 64 + large-scale correction, addendum 2026-11-13),
every tile evolved on 8 A100s (`investigations/bench_discodj_5gpc.py`, `slurm/bench_discodj_5gpc.sbatch`, BFC pool): forward on 125 tiles of 640^3
(core 512), gradient on 343 tiles of 512^3 (core 384; the 640^3 gradient asks 162 GiB -- DISCO-DJ has no checkpointing; MEM_FRACTION 0.95 needed at
512^3), plus its GLOBAL stage (2560^3 noise + FFT + psi_1, one CPU node, `bench_global_ic_2560.py`: 253 s, 69 s of it FFTs). Ours: the full 5^3
mosaic does NOT run as one job -- the sharded driver gives each rank whole x-columns of tiles (<= 5 ranks here), 25 Gpc^3 per rank exceeds a GPU
node's 256 GB host RAM even forward-only (host OOM at 210 GB), and 25 tiles on one GPU OOM the gradient's device accumulators. So: (a) the FORWARD as
real 5-node 5 x 5 x 1 layers (`bench_5gpc_mosaic.py`, GRAD=0; centre layer + 2 x the next + 2 x the outer = the cube; 1 GPU per rank since 25 tiles
do not group by 4), (b) forward + gradient per tile on the production single-tile path (C 512 + B 16 + 8 ghosts, full model, 1 tile / GPU,
`slurm/bench_5gpc_tileclass.sbatch`) for the cube's 10 distance classes, observer on the axis at the class's nearest distance (the stop is set by the
nearest particle), weighted 1/6/12/8/6/24/24/12/24/8.

| | forward | forward + gradient |
|---|---|---|
| ours, sum of production tiles (lightcone stop on; mean 5.86 of 8 steps) | 776 GPU-s = **0.215 GPU-h** | 1903 GPU-s = **0.53 GPU-h** |
| ours, stop off (125 x the observer tile) | 806 GPU-s | 2092 GPU-s |
| ours, real 5-node layer runs (1 GPU / rank) | 1995 GPU-s = 0.55 GPU-h (405 s wall on 5 nodes) | -- (not runnable, see above) |
| DISCO-DJ periodic-tile mosaic | 288 GPU-s = **0.080 GPU-h** (+ 253 s CPU-node global stage) | 2599 GPU-s = **0.72 GPU-h** (+ the same global stage) |

Readings: (1) forward: DISCO-DJ is 2.7x cheaper per tile sum (its FFT PM is ~2.5x faster per particle-step, addendum (a)), DESPITE evolving 1.95x
more particles; in our actual multi-node run the host-side slab pipeline (halo exchange, slab assembly, global coarse sums, one GPU per rank) costs
another 2.6x, so as run today the cube forward is ~7x DISCO-DJ's. (2) gradient: ours is 1.37x cheaper (DISCO-DJ's adjoint stores every step: its
gradient tile must shrink to 512^3 -> 343 tiles, 2.74x particles). (3) The lightcone stop saves only 4% / 9% (fwd / fwd + grad) at R = 2.5 Gpc/h: most
tiles are within ~3.5 Gpc/h and the stop does not touch the ICs or painting. (4) What the open-tile mosaic buys: 1.2x evolved particles vs 1.95x /
2.74x, no global stage, one coupled field -- worth the gradient win, not the forward. (5) What it costs today: the sharded driver's whole-column
decomposition caps ranks at the tile count per side, which makes a 5^3 cube unrunnable in one job and inflates its host time; a 2-D (x, y) column
decomposition with >= 1 tile per GPU is the fix (not built). Layer 0's forward (98 s vs 67 s per rank) is slower than the nearer layers -- unexplained,
reported as measured.

**Correction to (d), same day (user: "How is it possible that they beat us by this much on time? ... Is padding included here?").** The forward row
compared OUR FULL MODEL (FFT-free ICs + N-body + Hermite crossing + potential-FoG HEFT painting) with DISCO-DJ's 2LPT + N-body ONLY. Like for like,
ours N-body only (2LPT start + B_k precompute + 8 steps + crossing; `bench_lc_nbody_only.py`, C 512 + B 16 + 8 ghosts, results
`bench_lc_nbody_only_c512_b16_obsz*.json`): observer tile 2.66 / 7.38 s fwd / fwd + grad, far corner tile (stop at 4 steps) 1.78 / 4.47 s, against
DISCO-DJ's 2.27 s forward per 640^3 tile (core 512, i.e. the same 1 Gpc/h of core) and 7.56 s fwd + grad per 512^3 tile (core 384: 2.37 tiles per Gpc^3
of core -> 17.9 s per core Gpc^3). Padding IS included on both sides: DISCO-DJ's tiles evolve 1.95x (forward) / 2.74x (gradient) the core's particles,
ours 1.2x (B 16; the 8-cell ghost shell is deposited, not evolved). Per core Gpc^3 the forward is therefore at parity (ours 1.8-2.7 vs 2.3 s: our ~2x
slower particle-step -- real-space Gaussian-sum convf + per-step crossing / B_k, vs an FFT PM -- cancels their padding) and the gradient is ours by
2.4-4x. The 0.215 vs 0.080 GPU-h forward gap of (d) is our ICs + painting (~3.7 s of the 6.4 s tile) that DISCO-DJ's row does not do, and the 2.6x of
the real layer run is the host-side slab pipeline. Periodic 1 Gpc/h box (addendum (a) + this): DISCO-DJ 1.15 / 8.74 s, ours 2.66 / 7.38 s (B 16 tile on
the wrapped box) -- DISCO-DJ 2.3x faster forward, ours 1.18x faster gradient.

## Addendum 2026-11-15: "DiffPM" speed work -- what landed, what did not (all OPT-IN, no default changed)

User: "begin working on these [the 13 ideas]. report impacts on time and accuracy"; then "speed up the chunk backward", "the hand-written fused
deposit / gather kernel", "improve the IC and painting speeds and memory usage". One A100-80GB, 1x convf, HEFT + potential FoG, B = 16, G = 8,
8 steps from 2LPT at a = 0.1 unless stated. Equivalence = `gate_lc_speed_equivalence.py` (C = 256, 2 x 2 x 1 tiles, full production path) against
the saved reference `ideas_c256b16`; its run-to-run floor: fields 1 - r 1e-14..3e-12, IC gradient 1 - r 0.7e-7..4.9e-7. Logs
`/pscratch/sd/c/cjacobus/hyppm_runs/diffpm_ideas/`; records `results/*_ideas_*.json`, `results/gate_lc_speed_equivalence_ideas_c256b16_*.json`,
`results/prof_lc_{backward,paint}_*.json`, `results/bench_pm_pallas_*.json`, `results/gate_ic_cascade_*.json`.

**The switches and their measured effect (full model, forward / gradient, warm):**

| switch | what | C = 256 tile | C = 512 tile | equivalence |
|---|---|---|---|---|
| (baseline, `LH_DEVCACHE=full`) | | 0.91 / 2.05 s, 15.5 GiB | 6.2 / 10.3 s, 64.8 GiB | |
| `LH_BLC_BARRIER=1 LH_RPRIME=lut` | back_lc's per-step recompute of the crossing unit vector / dr/dD (LH_BLC_RECOMP) was DUPLICATED by XLA into each consumer: an optimization barrier + a lookup-table segment slope (no binary search; identical slope on 2e6 test points incl. every knot) | 0.91 / 1.68 | 6.2 / 10.0 | floor |
| + `LH_BWD_FCACHE=1` | the forward keeps each step's short-range potential u (Lp^3) and coarse potential w in B_k's cache slot; the reverse step rebuilds the force from them (no deposit / potential / far field): 72 -> 49 ms per reverse step at C = 256. + 5.6 GiB between forward and backward at C = 512 | 0.92 / 1.47, 16.3 GiB | 6.5 / 9.2 | floor |
| + `PG_PALLAS=1` | hand-written Triton kernels (`hyppm/pm_pallas.py`) for the CIC 3-channel gather, the 1-channel deposit and the deposit's VJP | 0.85 / 1.42 | 5.95 / 8.68 | floor |
| `IC_CASCADE=1` alone | fine IC synthesis restructured (`hyppm/ic/sepconv_cascade.py`): Gaussian cascade + the derivative factored out of the 5 widest kernels; tap-passes 2298 -> 1085 (main), 1424 -> 528 (psi_2) | 0.9 / 1.8, 9.9 GiB | 5.9 / 9.4, **44.7 GiB** | fields P within 1e-5, 1 - r < 1e-9; gradient 1 - r 2.4e-7..1.1e-6 |
| all of the above + `PG_PALLAS_PAINT=1 LH_INTERP=lut` | + TSC / 1-channel read kernels for the painting, lookup-table interpolation in the crossing root finder and the RSD shift | **0.73 / 1.17, 12.0 GiB** | **4.87 / 7.50, 62.9 GiB** | as the cascade's |
| + `SEPCONV_PALLAS=1 HYPPM_SR_PALLAS=1` (existing) | | 0.70 / 1.07, 11.2 GiB | 4.88 / 7.02, 57.9 GiB | |

Gate, 4 tiles of C = 256: 4.19 / 8.37 s -> 3.33 / 4.83 s with everything but the two existing Pallas convolution kernels. Per Gpc^3 forward +
gradient: C = 512 16.5 -> 12.4 s (11.9 with the convolution kernels); 8 x C = 256 23.7 -> 15.2 s (14.2). N-body only at C = 512: forward 2.66 ->
1.79 s (interp LUT + kernels), backward 4.72 -> 3.78 s (without the field cache). Painting at C = 512: forward 671 -> 618 ms, VJP 933 -> 678 ms.

**Findings worth keeping:**
* The model's PEAK MEMORY at C = 512 was the IC pass-2 VJP (live 21.6 GiB + its 39.8 GiB compiled temporary), not the N-body: the cascade takes the
  peak from 64.8 to 44.7 GiB. The field cache puts it back to ~60 GiB (the split backward's N-body call); choose per memory budget.
* C = 256 tiles had a disproportionately slow backward (per Gpc^3 gradient 1.54x the C = 512 tile's): 43% of their reverse scan was the duplicated
  crossing recompute (18% at C = 512).
* Atomic scatters do not get faster hand-written: 1-channel deposit 1.0-1.3x, a fused 3-channel atomic scatter + position term 1.2x-2.8x SLOWER
  than XLA's. Pure reads do: 3-channel gather 2.5-3.3x, deposit VJPs 3.7-4.6x. The gather VJP's atomic scatter (107 ms per reverse step at
  C = 512) is now the largest particle operation left.
* `LH_DEVCACHE=lite` (parked IC windows) costs 2.8 s per forward + gradient at C = 512 vs `full` (5 window re-uploads = 1.1 s, the rest in the
  forward's placement); `full` is what `auto` picks on 80 GB. The first timings of this session used `lite` and are ~2 s pessimistic in the forward.
* Painting adjoint at C = 512 = 0.93 s, half of it the FoG width (deposit + band potential + gather, re-run then transposed).
* 6 vs 8 BullFrog steps at z = 0 (whole 1 Gpc/h box vs Quijote): -0.05..-0.2 points of power, 1 - r 5-8% worse to k = 0.75; N-body -18% / -25%,
  full model -8% / -14%. Not re-checked at lightcone high-z crossings.
* `LH_ROOT=newton` (Newton crossing root, 2 iterations): fields at the floor; N-body forward 2.66 -> 2.23 s at C = 512. Superseded in effect by
  `LH_INTERP=lut`, which keeps the default Illinois rule.
* Periodic box (`bench_codes_matched_ic.py oursp`, testing only): wrap-exact short range 1.23 / 4.18 s fwd / fwd + bwd at 512^3 (DISCO-DJ 1.15 /
  8.74), 0.18 / 0.59 s at 256^3 (DISCO-DJ 0.14 / 0.80); accuracy equal to the open tile at 512^3; reversible adjoint FD-checked to 6e-5 / 6e-6.

**Negative / withdrawn:**
* Idea 7 (smaller buffer via the HEFT operator halo): the operators' reach is 2 cells; the B = 8 galaxy seam failure is not an operator-halo effect.
* One fused resident backward at C = 512: only fits under the platform allocator, where it is SLOWER (6.5 / 12.7 s vs lean-on-BFC 6.2 / 10.3);
  unparked lightcone cache under BFC: out of memory. The planner's lean layout is right at C = 512.
* Direct-transpose IC pass-2 adjoint: `LH_IC_PSIPARK` 2.51 vs 2.05 s; `LH_IC_PSIDEV` out of memory at C = 512, slower at C = 256.
* Coarse-block B_k deposit (idea 8): not built; expected ~3% for a ~1e-3 far-field error.

**Caveats before any of this becomes a default (user decision):** the cascade is a real ~1e-5 operator change and reproduces under re-chunking
to ~1e-6, not to summation order (its far tails read zeros beyond the window halo); the IC gate ledger (G6 / G7 / G8 / G11) was NOT re-run on it.
`LH_BWD_FCACHE` is 1x convf without in-loop PGD only, and `bench_lc_nbody_only.py` / `prof_lc_backward.py` do not understand its cache slot.
`PG_PALLAS*` are CIC / TSC float32 only and add Pallas compile time. Profiling marks `b.split_pn`, `ic.park`, `icw.up` are inert unless LH_PROF=1.

### Addendum 2026-11-15 (b): the IC cascade gated and PROMOTED to default (user: "run the gates on the IC cascade and promote to default if it passes")

The variant promoted is the EXACT one (`IC_CASCADE=1`): gate G7 demands a re-chunked synthesis identical to roundoff, which the zero-filled
cascade of the table above misses at ~1e-6. In the exact form every chain's total reach fits the window halo (valid convolutions only); the two
widest kernels are cut a little inside 5 sigma to fit (the cost: psi differs from the original passes by 4.8e-5 rms instead of 4.6e-6).
Tap-passes 2298 -> 1187 (main), 1424 -> 582 (psi_2). `IC_CASCADE=zf` keeps the zero-filled form (opt-in), `IC_CASCADE=0` the original passes.

| gate (ledger entry `*_cascade`; the originals are kept) | criterion | original | cascade |
|---|---|---|---|
| G6 f64 / f32 (chunked two-level vs global FFT reference, 512^3) | dP < 1e-3, 1 - r < 1e-4 | psi 4.58e-4 / 3.64e-5 | psi 4.56e-4 / 3.64e-5 |
| G7 (decomposition shifted by half a chunk) | rms difference < 1e-10 | 0.0 | 0.0 |
| G8 (adjoint: FD directional derivative, f32) | < 1e-5 | 3.7e-7 | 2.5e-7 |
| G10 (psi_2 vs dealiased FFT 2LPT, k <= 0.3) | dP < 1e-3, 1 - r < 1e-4 | 5.11e-4 / 4.56e-5 | 4.98e-4 / 4.56e-5 |
| G11 arm d vs arm a, density at z = 0.5, k <= 0.3 (`tests/gates/g11_d_variant.py`) | dP <= 5e-4, 1 - r <= 1e-6 | 4.8e-5 / 2.7e-7 (10 steps) | 1.08e-4 / 3.0e-7 |

G11 arm d at k < 0.7: 1.51e-4 -> 1.76e-4 in P (10 steps), 2.41e-4 -> 2.66e-4 (6 steps); 1 - r 7.7e-6 -> 7.8e-6: a small, real degradation inside
the gate's bound (G11's main table is a measurement, its only threshold is P10's). Production path: `gate_lc_speed_equivalence` vs the
pre-cascade reference: fields P within 2.8e-5, 1 - r < 3e-8, IC gradient 1 - r <= 5e-6; C = 512 chunk 6.2 / 10.3 -> 5.7 / 9.2 s, peak 64.8 ->
48.2 GiB (IC synthesis 0.87 -> 0.49 s, its adjoint 2.05 -> 1.11 s); C = 256 0.91 / 2.05 -> 0.8 / 1.8 s, 15.5 -> 10.0 GiB. After promotion the
default reproduces these numbers and `IC_CASCADE=0` reproduces the reference at the run-to-run floor. Pinned per run (`pm_order.json`
`ic_cascade`, `pin_run`): new run -> 1, a run made before -> 0 (stamped), a contradicting IC_CASCADE refused (tested on temporary stamps).

### Addendum 2026-11-15 (c): painting and N-body adjoint, and where the day ended

Profiles: `investigations/prof_lc_field.py` (the convf field and its transpose, piece by piece), `prof_lc_paint.py` (extended),
`prof_lc_backward.py`; records `results/prof_lc_{field,paint,backward}_*.json`. All switches below OPT-IN.

* **`LH_FOG_REMAT=0`**: under `jax.checkpoint` the potential-FoG width (TSC deposit + band potential + gather) was evaluated TWICE in the paint
  VJP's position path (the forward sweep and again under the linearisation; XLA does not merge them). Without the checkpoint: paint VJP at
  C = 512 643 -> 466 ms (933 at the start of the day); residuals kept ~2 GiB (estimated from array sizes).
* **Gather VJP split** (under `PG_PALLAS=1`; `PG_PALLAS_GBWD=0` restores): XLA's interleaved atomic scatter alone + the position term as a
  Pallas read kernel (`pm_pallas.gather_pos_vjp3`): 107 -> 97 ms per reverse step at C = 512; reverse scan 3346 -> 3106 ms (2840 with
  `HYPPM_SR_PALLAS=1`).
* Per reverse step at C = 512: transposed field 109 ms (short-range potential 54, the rest derivatives / restriction / far / Gaussian
  prolongation), gather VJP 99 (its 3-channel atomic scatter alone 59), field from the cache 15. The atomic scatter and the short-range
  potential are what is left; single-channel reformulations of the scatter need MORE atomic writes (32 vs 24 per particle).
* The benchmark's forward paints FIVE HEFT channels (5 TSC deposits: 606 ms at C = 512); a held-coefficient (combined) forward paints one (304 ms).

**Full model, forward / gradient (warm, one A100-80GB, B = 16, 8 steps, HEFT channels):**

| | C = 256 tile | C = 512 tile | gate, 4 x C = 256 |
|---|---|---|---|
| start of the day (original IC passes) | 0.91 / 2.05 s, 15.5 GiB | 6.2 / 10.3 s, 64.8 GiB | 4.19 / 8.37 s |
| the new DEFAULT (IC cascade), nothing else | 0.82 / 1.79 s, 10.0 GiB | 5.76 / 9.20 s, 48.2 GiB | 3.82 / 7.31 s |
| + all opt-in switches (`LH_BLC_BARRIER=1 LH_RPRIME=lut LH_BWD_FCACHE=1 PG_PALLAS=1 PG_PALLAS_PAINT=1 LH_INTERP=lut LH_FOG_REMAT=0`) | 0.70 / 1.11 s, 12.0 GiB | 4.68 / 6.98 s, 62.9 GiB | 3.20 / 4.60 s |
| + `SEPCONV_PALLAS=1 HYPPM_SR_PALLAS=1` | 0.68 / 1.02 s, 11.7 GiB | 5.06 / 6.57 s, 59.9 GiB | |

Equivalence of the opt-in switches with the ORIGINAL IC passes (`IC_CASCADE=0`): fields and gradient at the run-to-run floor (gradient
max 1 - r 4.3e-7, floor 4.9e-7; 4 tiles 3.58 / 5.56 s). Per Gpc^3 forward + gradient: C = 512 16.5 -> 11.7 s; 8 x C = 256 23.7 -> 14.5 s.
Remaining at C = 512 (all switches, 11.7 s): chunk backward 4.3, chunk forward 2.5, IC pass-2 adjoint 1.1, IC coarse stages 1.3, long-range
windows 0.9, forward fold 0.7, IC synthesis 0.5.

### Addendum 2026-11-16: six switches made default; what they cost in memory

User: "Make the 6 switches above default". `LH_BLC_BARRIER=1`, `LH_RPRIME=lut`, `LH_INTERP=lut`, `LH_FOG_REMAT=0`, `PG_PALLAS=auto`,
`PG_PALLAS_PAINT=auto` (auto = on when the default backend is a GPU; a CPU run keeps the XLA paths, checked). Not pinned (each is
equivalent to the previous path at the run-to-run floor). Verification (`gate_lc_speed_equivalence_ideas_c256b16_newdefault*.json`,
`bench_lc_chunk*_full_ideas_b16_np8_full_{newdefault,olddefault,nd_*}.json`): with `IC_CASCADE=0` fields 1 - r <= 2.6e-10, gradient worst-shell
1 - r 5.4e-7 (floor 4.9e-7); gate 4 x C = 256 4.19 / 8.37 -> 3.19 / 5.13 s; `tests/test_r_paint_fused.py` 13 passed.

**Memory, found only at this step.** The hand-written kernels are not free at C = 512: their inputs / outputs are planar and interleaved copies
that XLA cannot fuse or reuse.

| C = 512 tile (cascade default, no field cache) | fwd / grad | peak |
|---|---|---|
| kernels off (`PG_PALLAS=0 PG_PALLAS_PAINT=0`) | 5.14 / 8.58 s | 48.2 GiB |
| **the defaults as left (`PG_PALLAS_GBWD=0`)** | **4.67 / 7.75 s** | **52.8 GiB** |
| painting kernels off, gather-VJP split on | 4.70 / 7.72 s | 52.7 GiB |
| everything on (`PG_PALLAS_GBWD=1`) | 4.68 / 7.54 s | 62.9 GiB |

So `PG_PALLAS_GBWD` (added 2026-11-15 under `PG_PALLAS`) was moved to OPT-IN: 0.2 s of gradient is not worth 10 GiB. C = 256: 0.70 / 1.23 s,
11.2 GiB (old defaults 0.91 / 2.05 s, 15.5 GiB). CORRECTION to addenda 2026-11-15 (a) and (c): the ~63 GiB peak of every "all switches" run was
attributed there to the field cache (`LH_BWD_FCACHE`); it is at least partly the kernels (the same 62.9 GiB appears without the cache). The
field cache's own increment at the current defaults has not been re-measured.

### Addendum 2026-11-16 (b): physics switch, CAMB kernel refits, the IC's BAO level -- defaults

User: "perform the CAMB kernel refits and cosmology and bullfrog engine upgrades simultaneously", "build this [the BAO level] as outlined
and gate against FFT-based CAMB", "document these fixes and set as defaults". Full account, formats and the gate table:
`DIFFPM_DESIGN.md` secs 6-8. In one paragraph: `HYPPM_PHYSICS=diffpm` (DiffPM cosmology + BullFrog coefficients + CAMB table + refitted IC
kernels) and `HYPPM_IC_LEVELS=auto` (three levels at 512 / 256 per Gpc/h) are the defaults for new runs, pinned per run. The BAO level
(a compact radial kernel pair on a 7.8125 Mpc/h lattice, passband-compensated) takes the production IC's worst in-band power error
against an FFT + CAMB realisation from 8.7e-3 to 3.4e-4 at 256 per Gpc/h and reproduces 99% of the oscillation below k = 0.4; it costs
+2.7% / +5% of a forward + gradient at C = 512 / C = 256 and no memory. Engine timing at the new physics, C = 512 HEFT: 4.7 / 7.5 s
(unchanged); DM only (`LH_TRACER=none`, BFC): C = 512 3.49 / 7.12 s, 59.4 GiB; C = 256 at 256 per Gpc/h 0.54 / 1.01 s, 8.9 GiB.
NOT redone on the new physics: the Quijote matched-phase accuracy harness (its rerun failed on missing input links; requeued) and the
resolution x mesh matrix at production tile sizes (paused for the BAO work).

### Addendum 2026-11-16 (c): the new defaults re-gated on a fresh node

The physics / three-level-IC defaults of addendum (b) were set before their gates had run on the passband-compensated kernels. They have
now: production IC vs FFT + CAMB 3.1e-4 / 3.6e-4 worst in band at 256 / 512 per Gpc/h (pass), IC adjoint 9.9e-6 / 1.3e-6 (pass), smoke
matrix 16 / 16, pins correct on 15 test stamps (`tests/diffpm/test_pin_physics.py`), the model runs with DISCO-DJ poisoned
(`tests/diffpm/smoke_no_discodj.py`: DM only, HEFT, S3), Quijote accuracy unchanged by the cosmology / BullFrog swap (<= 1.3e-5 in P).
Evolved-field impact of the two-level IC's BAO error at z < 0.35: ~0.2% in matter power (nonlinear damping). Details and records:
DIFFPM_DESIGN.md sections 6-7.

### Addendum 2026-11-16 (d): 256 per Gpc/h -- buffer / gradient gates, tracer transfer, snapshot mode repaired

Float64 end-to-end gradient checks on the CPU pass at 1e-7 .. 3e-6 (both tiers, DM only / HEFT / snapshot mode). Buffer gate at 256: B = 8
cells is the knee (B = 4 fails), with a ~1e-3 coherent power offset below k = 0.06 that no buffer removes (long range / ghost, not isolated).
HEFT coefficients are per tier (512 values at 256: -15 .. -50% in power); refitted, the 256 tier reproduces the 512-tier galaxy field to ~0.5%
/ 1 - r 1e-3 at k <= 0.2 with the potential FoG at D0 ~10, alpha ~2.2 (not defaulted). S3 does not transfer (ladder levels are in cells).
`snapshot_overrides.py` had silently stopped applying (5 of 8 source replacements); repaired and gradient-gated. DIFFPM_DESIGN.md 7.1-7.2.

**Update, same day (user: "set new default HEFT values"; "rederive its ladder ... make general"):** the HEFT potential-FoG (D0, alpha) default
is per spacing (256 per Gpc/h: 10 / 2.2; pinned `heft_fog_pot`). The S3 statement above is corrected: the ladder's scales are physical; the
level set, a factor 8^n_dec in each level's normalisation and the unresolved variance were tied to dx = 1.95 and are now derived from the
spacing (`hs_collapse_anneal.collapse_config`). With that the same level gives the same field at 256 and 512 to 1-4% in power (r > 0.999,
k < 0.1) with no refit; but the 256 grid resolves only levels 9-13 (M >= 4e14), so an LRG-like sample there is matter + clusters. DIFFPM_DESIGN 7.2.

## Addendum 2026-11-18: T(k) / r(k) of the upgraded forward vs the competing codes, matched resolution, and their run times

User: "generate a similar figure 2x1 panels showing T(k) and r(k) vs the competing models at matched resolution ... use cached data" and
"Make sure to gather times for all of these and record them". Quijote fiducial #0, 512^3 particles in 1 Gpc/h, z = 0, every code from the
box's own linear field with a 1x (512^3) force mesh; truth = the Gadget-III snapshot, CIC on 512^3, window divided out, every field the same
analysis. Figure `figures/codes_Tk_rk_matched.{pdf,png}` (`investigations/plot_codes_tk_rk.py`; bands `results/codes_tk_rk_matched.npz`,
absolute checks `.json`; times `results/codes_times_matched.json`). Ours = the UPGRADED forward (DiffPM physics, convf, open tiles, 1x / 8
steps from 2LPT at a = 0.1) run on this box for the figure (`quijote_hr_matched_forward.py run fid512 16`, QH_PHYS=diffpm,
QH_DIR=.../fiducial_harness); DISCO-DJ 1x / 8 re-run saving its field (`bench_discodj_matched.py 1 8`, DJ_SAVE_DELTA=1); the others cached.

**Times on one basis: forward = one forward of the 1 Gpc/h box; gradient = forward + adjoint (one gradient evaluation from scratch).** Ours =
the production C = 512 open tile (the whole box) with the FFT-free IC stage and its gradient INCLUDED (the others' forwards start from a given
linear field). ΔT/T and 1 - r at k = 0.1 / 0.3 / 0.5:

| code (steps) | forward | forward + gradient | hardware | k 0.1 | k 0.3 | k 0.5 |
|---|---|---|---|---|---|---|
| Ours (8 steps) | 3.83 s | 13.2 s | 1 A100-80GB | -0.1% / 9.5e-05 | -2.0% / 1.2e-03 | -4.8% / 3.9e-03 |
| DISCO-DJ (8) | 1.19 s | 8.84 s | 1 A100-80GB | -0.1% / 9.5e-05 | -1.9% / 1.2e-03 | -4.8% / 4.2e-03 |
| pmwd (16) | 4.82 s | 16.6 s | 1 A100-80GB | -0.8% / 1.5e-04 | -4.1% / 2.7e-03 | -8.0% / 9.0e-03 |
| FastPM (16) | 46.5 s | -- | CPU node (128 cores) | -0.2% / 8.7e-05 | -2.1% / 1.2e-03 | -5.3% / 4.5e-03 |
| JaxPM (64) | 15.9 s | -- | 1 A100-80GB | -0.4% / 1.0e-04 | -2.3% / 1.3e-03 | -5.4% / 4.9e-03 |
| COLA (20, BORG-like) | 47.4 s | -- | CPU node (128 cores) | -0.8% / 7.6e-04 | -4.3% / 1.4e-02 | -8.9% / 4.5e-02 |
| map2map | 18.5 s | 31.3 s | 1 A100-80GB | -0.0% / 7.8e-06 | +0.1% / 8.2e-05 | +0.4% / 3.7e-04 |
| LNCA | 640 s | 2.08e+03 s | 1 A100-80GB | +3.0% / 1.9e-04 | +0.6% / 3.4e-03 | -3.3% / 1.3e-02 |

Notes. JaxPM's 512^3 gradient does not fit one A100-80GB (addendum 2026-11-13). FastPM (PM and the BORG-like COLA 20 from z = 69) runs on a
CPU node and has no adjoint; its wall includes IC read and snapshot write. LNCA's and map2map's times are 64 crops x one crop (their records'
notes). Our time includes the ICs and lightcone crossing the others do not do; per particle-step the PM engines are within ~2x of each other
(addendum (a) and (d)). DISCO-DJ remains the fastest forward; ours and DISCO-DJ are the two cheapest gradients.

**Addendum (same day): the 2x force mesh, 512^3 and 256^3 particles** (user: "Run a similar plot for a 2x mesh and on 256 2x"). Same box and
truth (256^3: the shared field exactly truncated for every code, truth truncated to 256^3); figures `figures/codes_Tk_rk_matched_{512_2x,256_2x}`, bands
`results/codes_tk_rk_matched_*.npz`, times `results/codes_times_matched_*.json`. Ours 2x / 16 (production tile records, per Gpc^3); DISCO-DJ 2x / 16;
JaxPM 2x / 64. ΔT/T and 1 - r at k = 0.1 / 0.3 / 0.5:

| config | code | forward | forward + gradient | k 0.1 | k 0.3 | k 0.5 |
|---|---|---|---|---|---|---|
| 512_2x | Ours (16) | 16.38 s | 49.04 | -0.0% / 9.9e-05 | -0.6% / 1.3e-03 | -1.6% / 3.7e-03 |
| 512_2x | DISCO-DJ (16) | 6.53 s | OOM | +0.1% / 9.9e-05 | -0.5% / 1.3e-03 | -1.5% / 3.6e-03 |
| 512_2x | JaxPM (64) | None | -- | not plotted | | |
| 512_2x | pmwd (16) | 16.49 | -- | not plotted | | |
| 256_2x | Ours (16) | 1.68 s | 5.09 | -0.0% / 1.4e-04 | -0.7% / 2.4e-03 | -2.0% / 1.3e-02 |
| 256_2x | DISCO-DJ (16) | 0.57 s | 2.6 | +0.0% / 9.7e-05 | -0.8% / 1.5e-03 | -2.5% / 1.1e-02 |
| 256_2x | JaxPM (64) | 2.59 s | 13.45 | -0.2% / 1.1e-04 | -1.1% / 1.6e-03 | -3.0% / 1.1e-02 |
| 256_2x | pmwd (16) | 2.46 | -- | not plotted | | |

Not plotted: pmwd at 2x (its own 2x-mesh path gives an invalid field -- P +6..19% and 1 - r 1e-2 already at k < 0.03 at 512^3 and 256^3 --
as recorded in addendum 2026-11-02; re-checked today); JaxPM 2x at 512^3 (its FORWARD asks 70 GiB, RESOURCE_EXHAUSTED on one A100-80GB).
DISCO-DJ's 2x / 512^3 gradient runs out of memory and kills the process (field saved with DJ_NO_GRAD=1). JaxPM 0.1.6 cannot run any 2x mesh as
shipped: cic_read / cic_paint reshape the particles to the MESH shape (1 particle per cell); runtime patch in bench_codes_matched_ic.run_jaxpm =
JaxPM's own flat-list kernels + particle mass mf^3 cells (its force normalisation assumes mean painted density 1; without it power was 8x low).
With the patch its 256^3 field is right (sigma 3.34 / skew 15.2 vs ours 3.41 / 15.2, DISCO-DJ 3.37 / 15.3). Readings: at 2x ours and DISCO-DJ agree
to the plotted digits in r and within ~0.3% in P; DISCO-DJ is ~2.5x faster forward and ~2x cheaper in gradient at 256^3; at 512^3 2x ours is the only
code here with a gradient on one A100 (16 / 49 s).

**Addendum (same day): the 5 Gpc/h cube extrapolated for every code of the matched comparison** (user: "extrapolate runtimes to the 5 Gpc Cube,
using the established aperiodic chunk losses"). `investigations/cube5_extrapolate.py` -> `results/cube5_extrapolation.json`; measured per-tile times x
tile counts, no new measurement. Rules: ours = open tiles (cores tile the cube, B = 16 / 8 evolved buffer, ICs included); periodic codes = core + 125 Mpc/h
buffer each side (the validated B = 64 + large-scale-correction mosaic; 32 cells at 256 / Gpc ASSUMED to carry over by physical width), tiles =
ceil(N / core)^3, each code at the LARGEST tile it can run on one A100-80GB, separately for forward and gradient, + the per-tile LS correction + one
global linear-field / psi_1 stage on a CPU node. Gradient = one evaluation from scratch (vjp; ours forward + backward). Wall = GPU-h / GPUs.

| config | code | forward GPU-h | gradient GPU-h | tiles fwd / grad | evolved / cube fwd / grad | + global stage (CPU node) |
|---|---|---|---|---|---|---|
| 512 / Gpc, 1x | **ours (8)** | **0.133** | **0.458** | open (125 of C 512) | 1.20 / 1.20 | none |
| | DISCO-DJ (8) | 0.084 | 0.616 | 125 / 343 | 1.95 / 2.74 | 253 s |
| | pmwd (16) | 0.418 | 1.92 | 343 / 343 | 2.74 / 2.74 | 253 s |
| | JaxPM (64) | 1.53 | 16.4 | 343 / 8000 | 2.74 / 8.0 | 253 s |
| 512 / Gpc, 2x | **ours (16)** | **0.569** | **1.70** | open (1000 of C 256) | 1.42 / 1.42 | none |
| | DISCO-DJ (16) | 0.622 | 5.78 (upper bound) | 343 / 8000 | 2.74 / 8.0 | 253 s |
| | JaxPM (64) | 5.76 | 29.9 | 8000 / 8000 | 8.0 / 8.0 | 253 s |
| 256 / Gpc, 2x | **ours (16)** | **0.058** | **0.177** | open (125 of C 256) | 1.20 / 1.20 | none |
| | DISCO-DJ (16) | 0.049 | 0.248 | 27 / 343 | 1.73 / 2.74 | 29 s |
| | JaxPM (64) | 0.247 | 1.28 | 343 / 343 | 2.74 / 2.74 | 29 s |

pmwd at 2x is excluded (invalid field). Readings: the forward is DISCO-DJ's at 1x (0.084 vs 0.133 GPU-h; the 512 / Gpc 1x DISCO-DJ row was MEASURED on the
real cube) and at 256 2x (0.049 vs 0.058), ours at 512 2x (0.57 vs 0.62); the GRADIENT is ours everywhere -- 1.35x (512 1x), 3.4x (512 2x), 1.4x (256
2x) fewer GPU-h than DISCO-DJ, 4x / 18x / 7x fewer than pmwd / JaxPM -- because a periodic code's gradient tile must shrink to fit memory, which
raises its buffer overhead to 2.7-8x the cube's particles against our 1.2-1.4x. Caveats: (1) ours = the sum of production tiles on one GPU each;
today's multi-node runs pay a host-side pipeline overhead not included here (the 25-process block-frame layer, 2026-11-14: 33 / 39 s per C = 512 tile
vs 6.5 / 10.3 alone; the 2-D/3-D decomposition fixed the memory limits, not yet this overhead). (2) DISCO-DJ's 2x / 512 gradient tile is the smallest
measured that fits (256^3); a 384^3 tile was not tried, so 5.8 GPU-h is an upper bound (a 384^3 tile has a 256-cell core -> 1000 tiles; at
(384/256)^3 x 2.6 s each that would be ~2.4 GPU-h, still 1.4x ours).
(3) The periodic codes' rows exclude the lightcone output and the ICs of each tile (they start from the given field); ours includes the FFT-free ICs.

**Addendum (same day): lightcones -- where ours is most and least favourable against DISCO-DJ** (user: "what are our most and least favorable
configs over theirs for lightcones"). DISCO-DJ (local checkout) has NO lightcone builder. The nearest path is `run_nbody(..., collect_all=True)`
(positions at every step, crossings found afterwards); in this version it (a) CRASHES for a 3-D particle lattice on every grid tried (512 / 384 /
256: "broadcast_shapes ... (9, N, N, N, 3), (1, 1, 9, 1, 1)", `investigations/bench_discodj_allsteps.py`), and (b) by DISCO-DJ's own code DISABLES its
adjoint method when collect_all is set (disco_dj.py: "adjoint_method = not ... and not collect_all") -- so a lightcone gradient would fall back to
autodiff through every step, more memory, smaller tiles. (`return_all_a=True` returns only the scale factors, not the positions.) Ours finds the
crossings inside the step loop (Hermite in the step), with the chunk-wise stop and the gradient built in.

Least favourable for us (per the measured tables above): forward-only, 1x, a volume that fits ONE periodic box (R <~ 0.5 Gpc/h): DISCO-DJ 1.15 s vs our
N-body 2.66 s (2.3x; our full model 3.8 s includes the ICs), IF a forward lightcone were extracted from its snapshots at little cost; tiled forwards at
512 / Gpc 1x (0.084 vs 0.133 GPU-h per 5 Gpc cube, 1.6x) and 256 / Gpc 2x (0.049 vs 0.058, 1.2x); and, today, any MULTI-NODE run of ours (host
pipeline ~5x per tile, not yet fixed). Most favourable: every gradient beyond one GPU's box (1.35x at 512 1x, >= 1.4x at 256 2x, up to 3.4x at 512 2x
where DISCO-DJ's 512^3 gradient tile does not fit); any lightcone GRADIENT at all (DISCO-DJ's lightcone path disables its adjoint and is broken here);
very large / deep cones (R >= 5 Gpc/h full sky: a periodic code's global linear-field stage is a >= 5120^3 FFT, beyond one CPU node, and DISCO-DJ has
no distributed FFT; ours has no global stage); galaxy-level cones (HEFT + potential FoG + RSD painting are ours, DISCO-DJ has none). The chunk-wise stop
(corner tiles 8 -> 4 steps: N-body 2.66 -> 1.78 s fwd, 7.38 -> 4.47 s grad) is ours in practice; a periodic code could set a_end per tile too.

## Addendum 2026-11-24: the ZOOM SUITE -- our nested multi-resolution forward vs multi-resolution N-body codes (Gadget-4, RAMSES)

User: "compare our multi-scale method to other codes like Gadget, RAMSES, etc which use multi-grids on the GPU ... matched accuracy at
faster speeds and appropriate gradient handling. Set up a test suite against other such multi-grid codes and run these here on this
node using all 4 GPUs."

**What exists to compare against.** Gadget-4 (TreePM, multi-mass zoom) and RAMSES (AMR, multigrid Poisson) are the multi-resolution
codes installed here (`/pscratch/sd/c/cjacobus/ext_codes`). **Neither runs on a GPU**: both are MPI CPU codes (no public GPU build of
either does gravity-only zooms), so the suite compares OUR 4 GPUs against THEIR CPU cores on the same node, and says so. A public
GPU code with adaptive meshes and particles (GAMER-2) was not built in this session; the single-resolution GPU PM codes (pmwd, JaxPM,
FastPM) are in the matched-IC benchmark above.

**The test** (`investigations/zoom_suite.py`, modes prep / ours / gadget_ic / gadget_post / ramses_ic / ramses_post / compare; figure
`investigations/plot_zoom_suite.py` -> `code-comp/zoom_suite_accuracy_cost.png`; record `results/zoom_suite.json`):
* Universe: Quijote fiducial #0, 1 Gpc/h, its OWN IC phases (psi_1 / psi_2 on the 512^3 lattice). Independent TRUTH: its Gadget-III
  z = 0 snapshot (512^3, dx = 1.95 Mpc/h), as a CIC field on the 512^3 grid (ABSOLUTE: sigma(delta) 3.895, skewness +35.5, max 1196,
  0.95% of cells above 10).
* Zoom: the central 500 Mpc/h cube at the truth's resolution, everything outside at half of it. Every code starts from the SAME 2LPT
  state at a = 0.1 (ours: its own start; Gadget-4 / RAMSES: a two-mass particle load built from the same psi_1 / psi_2 -- the fine
  lattice inside the cube, 2^3-averaged displacements with 8x the mass outside: 1.68e7 + 1.47e7 particles).
* Ours: `Nested([256 tier on the whole box, 512 tier on the cube], snapshot=1.0)` (new option: every tier is the flat-sky snapshot
  forward of `snapshot_overrides.py` in the run's own cosmology), 8 + 8 tiles of C = 128, parameters = the WHITENED noise of the true
  phases (per-mode division of delta_L by our FFT reference's transfer: std 0.9973, excess kurtosis +0.0008, round trip 2e-15) split by
  one coif3 analysis level into the root noise and the cube's detail coefficients.
* Metric: every arm vs the truth on the cube under one smooth window (apron 50 / 100 / 150 Mpc/h inside the zoom's faces), per k shell,
  power and cross power aggregated first; wall time of one forward (and gradient) on this node (4 x A100-40GB, 128 cores; all arms
  ran CONCURRENTLY, so every time below is on a loaded node).

**Results** (`results/zoom_suite.json`; window = 150 Mpc/h inside the zoom's faces, the deep interior every arm resolves; bands in
h/Mpc; power = P / P_truth - 1, then 1 - r):

| arm | wall time, one forward | gradient | k 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.8 | 0.8-1.2 |
|---|---|---|---|---|---|---|---|
| ours nested, 1x mesh, 8 steps (4 GPUs) | **2.5 s** (3.2 s on the loaded node) | **2.6 s** | -0.4% / 2.1e-4 | -2.3% / 6.1e-4 | -5.4% / 1.8e-3 | -12.4% / 7.2e-3 | -24% / 2.4e-2 |
| ours nested, 1x, 16 steps | 3.7 s | 3.7 s | -0.4% / 2.0e-4 | -2.3% / 5.7e-4 | -5.5% / 1.7e-3 | -13.0% / 6.7e-3 | -26% / 2.3e-2 |
| **ours nested, 2x mesh, 16 steps** | **3.9 s** | **5.4 s** | +0.5% / 2.2e-4 | -0.3% / 6.5e-4 | -1.2% / 1.8e-3 | -4.2% / 5.1e-3 | -10% / 1.5e-2 |
| ours nested, 2x mesh, 24 steps from a = 0.05 | 4.8 s | 7.1 s | +0.9% / 2.5e-4 | +0.2% / 8.2e-4 | -0.3% / 2.2e-3 | -2.8% / 5.6e-3 | -8.7% / 1.7e-2 |
| ours UNIFORM 512 (the all-fine run), 1x, 8 steps | 17.6 s | 14.3 s | -0.4% / 2.2e-4 | -2.3% / 6.3e-4 | -5.4% / 1.9e-3 | -12.3% / 7.4e-3 | -24% / 2.4e-2 |
| RAMSES AMR zoom (40 cores, levels 8-12) | 1015 s | none | +0.5% / 3.2e-4 | -0.3% / 9.8e-4 | -0.2% / 2.7e-3 | -1.2% / 7.1e-3 | -2.7% / 1.9e-2 |
| Gadget-4 TreePM zoom (80 cores) | 4484 s | none | +0.7% / 2.0e-4 | +0.1% / 5.7e-4 | +0.1% / 1.6e-3 | +0.1% / 4.6e-3 | +1.5% / 1.2e-2 |

What this shows, and what it does not:
* **The zoom costs nothing in accuracy:** in the science region our nested run equals our own all-fine uniform run to three digits at
  every k (1x arms), at 1/7 of its forward time.
* **Matched accuracy to k = 0.5 at ~1000x less wall time:** with the 2x mesh our power is within 1.2% (16 steps) / 0.9% (24 steps) of
  the truth to k = 0.5 and the phases equal Gadget-4's (1 - r 2.2e-4 / 6.5e-4 / 1.8e-3 vs 2.0e-4 / 5.7e-4 / 1.6e-3) and beat RAMSES's,
  in 3.9 s on 4 GPUs against 4484 s (Gadget-4, 80 cores: 1150x) and 1015 s (RAMSES, 40 cores: 260x). This is wall time on one node,
  GPUs vs CPU cores -- not a like-for-like hardware comparison (no GPU build of either code exists to make one).
* **Above k = 0.5 the tree / AMR codes are more accurate** (Gadget-4 within 0.1% at 0.5-0.8 where our best arm is -2.8%, and -9% vs
  +1.5% at 0.8-1.2): a mesh at 1-2 cells per particle cannot match a tree's force resolution. P3M on the zoom tier (`LH_PP`, sec 15 of
  the design doc) is the option for that; not run here.
* **The gradient exists only on our side:** 2.6-7.1 s per gradient; FD-gated in float64 for this configuration
  (`NG_SNAPSHOT=1.0 tests/diffpm/nested_grad_check.py`, new: 2.6e-7 / 9.1e-7 / 1.4e-6 / 6.4e-6 on the four cross-tier paths, PASS).
* **Our zoom wastes more of its box.** Usable region (cell-level agreement with the truth at the interior level): ours from ~100-125
  Mpc/h inside the zoom's faces (the nested apron: the central 250-300 Mpc/h of a 500 Mpc/h zoom, 13-22% of its volume); Gadget-4 from
  ~15 Mpc/h (>80%); RAMSES in my set-up from ~125 Mpc/h (its geometry-limited refinement; a RAMSES expert's set-up would do better).
  Per unit of USABLE fine volume the speed ratio is therefore ~4-6x smaller than the table's.
* **One-time compile:** a cold build of our model was 16-27 min on the loaded node (261 s idle, cached) -- comparable to RAMSES's whole
  run; it amortises only over repeated forwards / gradients (inference), which is the use case.
* Steps are not our lever (16 = 8 steps at 1x); the 2x mesh is.

**A trap this suite hit first (fixed in `compare`):** the mosaic PAINTS its output field with TSC (`scatter_multi_scan` order 3), the
truth and the particle codes were CIC fields. Uncorrected, every one of our arms showed a spurious extra power loss of -2 / -5 / -11%
at k 0.25 / 0.4 / 0.65 (found by running the same analysis on the matched-IC harness's fields, which gave the record's numbers). One
sinc per axis is now divided out of our fields. Phases (1 - r) were unaffected.

### Addendum 2026-11-24 (b): combined cost figure with RAMSES and Gadget-4

`code-comp/codes_Tk_rk_matched_times_combined.{pdf,png}` (`PLOT_TIMES=combined python investigations/plot_codes_tk_rk.py`; records
`results/codes_times_combined.json`, `results/codes_times_nbody_reference.json`). T(k) / r(k) panels unchanged; two wide cost panels.

* **Uniform box (per 1 Gpc^3/h^3 at 512^3)**: the 2026-11-19 bars plus RAMSES (AMR) and Gadget-4 (TreePM), CPU node-seconds
  (wall x ranks / 128). Both were launched on the uniform 512^3 box (`zoom_suite.py ZS_GIC=hi`, 64 ranks each, sharing the node) and
  NEITHER FINISHED in the allocation, so both bars are hatched estimates: Gadget-4 1.5e4 node-s from its progress (a = 0.135 after
  3551 s) and the time-vs-a curve of its finished zoom run; RAMSES 2538 node-s = its finished zoom run x 8 fine particles, which is
  probably LOW (the unfinished uniform run had already used 1578 node-s at a = 0.42). A progress curve from RAMSES's log was tried and
  discarded (it gave a total below the wall time already spent). The script picks up measured values if `time.log` of a finished run exists.
* **Graded lightcone (R = 5 Gpc/h, 256 -> 2048 per Gpc/h)**: ours forward is MEASURED (onion run, sum of every tier's IC stage + tile
  pass x 4 A100-40GB = 2.3 GPU-h, ICs and first-pass compilation included); everything else is extrapolated: our gradient = forward x
  the box's gradient / forward ratio (6.9 GPU-h); RAMSES / Gadget-4 = their box cost per particle x the nested layout's 2.60e10
  particles (138 / 795 node-h; no light-cone output or deeper time-step hierarchy accounted); the uniform-resolution codes = their
  per-Gpc^3 cost x 64 x 523.6 Gpc^3 (the sphere at 2048 per Gpc/h; ignores that none of them fits such a run in memory).
  Bases differ (ours includes ICs, on 40 GB cards): read the lower panel as orders of magnitude.

### Addendum 2026-11-24 (c): lightcone panel on a like-for-like basis; batch jobs for the N-body codes

User: "Submit batch jobs for all of these to measure fully at matched resolution. Compare the other non-nested codes at uniform 512. remove IC
generation and compilation from our lightcone time". This SUPERSEDES the lower-panel numbers of addendum (b).

* **Ours, graded lightcone, warm and IC-free (measured, 4 x A100-40GB; `onion_forward.py ON_TIMING=1 ON_REPS=2 LH_PROF=1`, one tier per
  process, `results/onion_timing_full_tier{0..3}.json`, copies `*_a100_40gb.json`)**: warm tile pass / of which the tiles' fine IC windows
  (sections icw.* + f.icwin) per tier 256 / 512 / 1024 / 2048: 415 / 183, 117 / 55, 155 / 67, 285 / 117 s -> IC-free 232 + 61 + 88 + 168 =
  550 s wall = **0.61 GPU-h** (was 2.3 GPU-h with ICs and compilation). Compilation was small (first pass 425 / 139 / 166 / 338 s); the ICs
  were most of it (global IC stage warm 112 / 37 / 86 / 113 s, plus ~42% of each tile pass). Gradient 1.8 GPU-h is still the box's
  gradient / forward ratio (not run).
* **Non-nested codes at uniform 512 per Gpc/h over the sphere** (per-Gpc^3 cost x 523.6): DISCO-DJ 0.35 / 2.6 GPU-h fwd / grad, pmwd 1.8 / 8.0,
  JaxPM 6.4 / 69, FastPM 6.8, COLA 6.9 node-h. Read with care: ours at 0.61 GPU-h carries 2048 per Gpc/h at the centre; our own uniform 512
  would be 2.41 s x 523.6 = 0.35 GPU-h. Per particle the onion is ~8x more expensive than our C = 512 box tile (C = 256 tiles with 64 + 64
  cell buffer / ghost at the fine tiers, lean host transfers f.plc_xfer, 40 GB cards).
* **Batch jobs** (submitted 2026-11-24): `slurm/codes_uniform512_gadget4_cpu.sbatch` (61942664) and `codes_uniform512_ramses_cpu.sbatch`
  (61942665): the uniform 512^3 box on one whole CPU node, 128 ranks, account cusp (nyx has 1 CPU node-h); `slurm/onion_timing_4gpu.sbatch`
  (61942666): the same warm timing on A100-80GB. Re-run `PLOT_TIMES=combined python plot_codes_tk_rk.py` when they finish: it reads
  `zoom_suite/{gadget,ramses}_hi_batch/time.log` (measured bars replace the hatched ones) and the tier timing records. The interactive
  attempts were stopped (they ran on the hyperthreads of a shared GPU node); a fixed bug: a stopped run's time.log was read as a measurement.
* `onion_forward.py`: the lean no-tracer forward returns the field twice (`_` aliased it) -- holding `_` across passes OOM-killed the 2560^3
  tier's second pass; fixed.

### Addendum 2026-11-24 (d): measured N-body references, ours at uniform 512, harness optimisation

`code-comp/codes_Tk_rk_matched_times_combined.{pdf,png}` (records `results/codes_times_combined.json`, `codes_times_nbody_reference.json`,
`codes_tk_rk_matched_nbody.npz`). Supersedes the estimates of addenda (b) / (c).

* **Gadget-4 / RAMSES on the uniform 512^3, 1 Gpc/h box: MEASURED**, one whole Perlmutter CPU node each (128 MPI ranks; jobs 61942664 / 61942665,
  account cusp): 8508 / 7587 node-s (2 h 22 / 2 h 06). The earlier RAMSES estimate (zoom x 8 = 2538) was 3x low. Both are CPU codes. Their z = 0
  snapshots give the T(k) / r(k) curves of the top panels (absolute: sigma 6.92 / 6.60, max delta 2449 / 2263 on the 512^3 CIC mesh).
* **Ours on the R = 5 Gpc/h light cone, warm, IC-free, 4 x A100-40GB** (DIFFPM_DESIGN.md 20.2): nested 256 -> 2048: 0.43 GPU-h (0.61 before the
  async host assembly); uniform 512 with 256-cell tiles: 0.61 GPU-h. Gradients (1.3 / 1.8 GPU-h) are the box's gradient / forward ratio, not run.
* The other codes' light-cone bars are their per-Gpc^3 box cost x 523.6 Gpc^3 (uniform 512; DISCO-DJ 0.35 GPU-h forward, 2.6 gradient) or per
  particle x the nested layout (Gadget-4 463, RAMSES 413 node-h): scalings, hatched. DISCO-DJ's forward is cheaper than ours in the harness;
  ours as a standalone 512 tile equals it (2.41 vs 2.42 s per Gpc^3), and ours is the only one of the two measured as a multi-GPU light cone.

### Addendum 2026-11-24 (e): ours at uniform 512 with 512-cell tiles vs DISCO-DJ

User: "try ours with the 512^3 chunks/tiles uniform vs DISCO-DJ". `onion_forward.py ON_LAYOUT=uni512big ON_C=512` (4 Gpc/h box, 2048^3,
64 tiles of 512 + 16 + 16, 4 x A100-80GB, debug jobs 61957513 / 14 / 16 via `slurm/onion_uni512_c512_class.sbatch`; three distance classes).
Warm tile pass / of which IC windows: 113.3 / 58.5, 112.9 / 57.5, 105.9 / 59.4 s at 0 / 2.5 / 4.5 Gpc/h -> IC-free **3.43 / 3.46 / 2.91
GPU-s per Gpc^3** (256-cell tiles on 40 GB: 4.86 / 4.91 / 3.75); the N-body + crossing + painting alone (f.lc) is 2.54 GPU-s per Gpc^3 at
d = 0, i.e. the standalone tile's 2.41; the rest is the long-range deposits (0.6), drain and solves. Over the R = 5 Gpc/h sphere:
**0.46 GPU-h** (256-cell tiles 0.61). DISCO-DJ: 2.42 GPU-s per Gpc^3 forward, 17.7 gradient (its z = 0 box cost with its periodic-tile
overhead, cube5 accounting) = 0.35 / 2.6 GPU-h for the sphere -- not run as a light cone. So on the forward ours in the multi-GPU light-cone
harness is 1.3x DISCO-DJ's scaled box cost (1.4x at d = 0, 1.2x beyond 4 Gpc/h); the gradient comparison still rests on the box ratio
(ours 7.3 vs 17.7 GPU-s per Gpc^3). The 576^3 windows do not fit an A100-40GB (DIFFPM_DESIGN.md 20.2).

### Addendum 2026-11-25: light-cone panel = uniform 512 vs nested; measurement jobs

User: "measure ours at 512-uniform" and "For the 10 Gpc lightcones, measure uniform-512 and nested for the zoom-capable codes, we will plot the
lower panel as uniform vs nested rather than forward vs grad". The lower panel of `code-comp/codes_Tk_rk_matched_times_combined` now shows the
FORWARD cost of the R = 5 Gpc/h light cone per code as two bars, uniform 512 per Gpc/h over the sphere and the nested 256 -> 2048 onion; codes
without multi-resolution show "no zoom". Jobs (all submitted 2026-11-25):
* `slurm/tile512_noic_classes.sbatch` (61984594 / 95, debug, 80 GB): the production C = 512 tile, IC-free, BFC, forward + gradient, nearest
  observer distance 0 / 0.5 / 1 / 2 / 3 / 4 / 4.5 Gpc/h (+ centre check) -> ours at uniform 512 = sum over the 10^3 tiles within 5 Gpc/h of a
  corner observer (forward bar measured; the gradient is printed in the panel title).
* `slurm/onion_tier_timing_80gb.sbatch` (61984596-98 + two queued behind the debug limit): the onion tiers on 80 GB, tile cores 256 / 384 (and
  320 at the root); the nested bar takes each tier's fastest measured configuration.
* `slurm/tier_cost_cpu.sbatch` (61987609-26, cusp, one CPU node each): Gadget-4 and RAMSES on 256^3 uniform boxes of 1000 / 500 / 250 / 125
  Mpc/h (the onion's four resolutions; ICs `investigations/tier_cost_ics.py`, 2LPT gated against Quijote's own psi_2: corr 0.970, amplitude
  1.03, `results/gate_tier_cost_ics.json`; absolute sigma_8 0.832 / 0.830 / 0.823 / 0.794 vs the boxes' band-limited 0.833 / 0.834 / 0.833 /
  0.825). Their nested bar = sum over tiers of particles x measured cost per particle at that resolution, calibrated at the 512 tier to the
  measured 512^3 box; until the runs finish it uses the 512^3 box's cost per particle for every tier (hatched). A real nested run (2.6e10
  particles) is beyond the allocation, so these bars stay extrapolations; the CPU codes are charged for the sphere only.
* **Results so far (2026-11-25 afternoon).** Ours at uniform 512, production open tile (G 16), IC-free, BFC, per nearest-distance class
  0 / 0.5 / 1 / 2 / 3 / 4 Gpc/h: 2.82 / 2.92 / 2.73 / 2.15 / 2.07 / 1.79 s forward, 7.86 / 7.95 / 7.26 / 5.94 / 5.43 / 4.89 s gradient
  (centre 2.82 / 7.81; the same tile with ghost 0 2.51 / 6.51 -- the 2.41 / 7.30 s reference of 2026-11-19 is within that range); over the 720
  tiles within 5 Gpc/h of a corner observer **0.39 GPU-h forward, 1.07 GPU-h gradient**, both measured per class. Ours nested (fastest measured
  configuration per tier: root C = 320 on 80 GB, 512 / 1024 tiers C = 384 on 40 GB, 2048 tier C = 384 on 80 GB; IC-free 75 / 28 / 42 / 86 s
  warm on 4 GPUs) **0.26 GPU-h**. Gadget-4 per particle at 256 / 512 / 1024 / 2048 per Gpc/h: 6.22 / 6.21 / 8.01 / 11.65 e-5 node-s (256^3
  boxes; the 512^3 box 6.34e-5, calibration 1.02) -> nested 517 node-h, uniform 1237. RAMSES tiers failed at start-up first (RAMSES'
  `initfile` is character(80): the absolute IC path was 81 characters with `/ic_part`; and ascii reading needs npartmax > 1e6 on the reading
  rank) -- fixed (relative path), resubmitted; its nested bar is the per-particle fallback until then.
* Fixed on the way: `lightcone_hmc_mosaic.make_lc_chunk` crashed on the periodic tile (ghost 0) since the planner memo of 2026-11-21 (its cache
  key read `FCACHE`, bound only on the convf path); `FCACHE = False` is now bound first.

### Addendum 2026-11-26: the GPU codes' uniform-512 light-cone volume actually run; harness forward on BFC

User: "Run the uniform-512 lightcones with the other GPU codes for real, don't extrapolate. If we still do not win cleanly over DISCO-DJ we will
need to revise further". `investigations/bench_codes_sphere.py` + `slurm/bench_codes_sphere.sbatch` evolve EVERY periodic tile (core + 64-cell
buffer, own 2LPT + PM to z = 0, + the tile side of the large-scale correction) whose core lies within 5 Gpc/h of a corner observer -- the same
rule and grid as ours -- one worker per GPU, warm GPU-s summed (`results/bench_codes_sphere_r5.json`): **DISCO-DJ 720 tiles of 640^3 0.462 GPU-h,
pmwd 1688 tiles of 512^3 1.157 GPU-h**, JaxPM (1688 x 512^3) re-running on BFC. All three agree on the z = 0 rms displacement (10.0-10.1 Mpc/h).
TRAP: the first launch used the platform allocator and DISCO-DJ ran 2x slower per tile (4.5 vs 2.3 s; pmwd 1.8x): every code comparison is on
JaxPM's / JAX's BFC pool (`ALLOC=bfc` is now the launcher default). Ours, same volume, the production C = 512 tile per distance class with the
FORWARD-ONLY program (`BENCH_FWD_ONLY=1`, no gradient caches: 2.62 / 2.69 / 2.36 / 1.88 / 1.69 / 1.51 / 1.34 s at 0 / 0.5 / 1 / 2 / 3 / 4 / 4.5
Gpc/h; centre 2.49): **0.324 GPU-h = 1.43x faster than DISCO-DJ's real run**; nested 0.26 GPU-h (being re-timed on BFC). The gradient is not part
of this panel (ours 1.07 GPU-h measured at uniform 512; DISCO-DJ's box gradient is 2.4x ours per Gpc^3).

Harness forward (DIFFPM_DESIGN.md 20.2): (1) **BFC on 80 GB cards**: the 512-tile uniform layout's warm pass 113.3 -> 88.8 s, N-body section
40.7 -> 28.5 s; IC-free 3.43 -> 2.50 GPU-s per Gpc^3 = the standalone tile -- the harness overhead vs the tile was the platform allocator. The 80 GB
harness launchers now default to `LH_ALLOC=bfc` (the global `LH_ALLOC=auto` rule of 2026-10-19 is unchanged). (2) `LH_FWD_ICW_CACHE_GIB` (opt-in):
the long-range pass's IC windows kept on the GPUs for the tile pass, -25% on a forward WITH ICs, field equal at the run-to-run floor
(`results/gate_fwd_icw_cache.json`). (3) Measured, no gain: the opt-in Pallas short-range kernel in forward mode (1.91 vs 1.85 s), the
long-range source deposit's scatter chunk size (33 ms per epoch at 2^21 .. 2^24); a kernel trace of the tile forward is GPU-bound with no dominant
kernel (force gather 20%, then a long tail).

### Addendum 2026-11-26 (b): forward items 1 and 2 (right-sized nested tiers; coarse long-range source deposit)

Details and gates: DIFFPM_DESIGN.md 20.3. Item 2 `LH_LP_COARSE=2` (opt-in): every particle on a 2x coarser grid with the exact second-moment
kernel fix -- matter power within 1e-4 of the fine deposit at every k, phases 1e-7, FD gradient unchanged; C = 512 tile forward 2.56 -> 2.20 s
(-14%), forward + gradient 7.72 -> 7.24 s (-6%); uniform-512 light cone ~0.324 -> ~0.28 GPU-h (scaled by the centre tile's ratio, not re-measured
per class). The block-mean variant (`=1`) fails (-0.5% power at k 0.05-0.2). Item 1 `ON_LAYOUT=slim`: 512 / 1024 tiers right-sized pass (<= 1e-5 /
<= 7e-5 inside the science radius), the 2048 tier at a 62.5 Mpc/h margin fails (1 - r ~1e-2 at its centre); nested light cone 0.172 -> 0.155 GPU-h
with tiers 1-2 right-sized. The comparison figure's nested bar (0.216 GPU-h from the batch tier records) has not been switched to these
same-node numbers.
* **Update, same day:** with `LH_LP_COARSE=2` (now the default of the large forward runs) ours at uniform 512 over the R = 5 Gpc/h light cone is
  **0.269 GPU-h vs DISCO-DJ 0.462 (1.72x), pmwd 1.16, JaxPM 7.49** -- every number a real run (ours: per-distance-class production tiles summed over
  the same 720 tiles; theirs: every tile evolved). Nested 256 -> 2048 (graded layout): 0.148 GPU-h. DIFFPM_DESIGN.md 20.3.

### Addendum 2026-11-26 (c): sCOLA in the light-cone panel (paper rates, not run); figure layout

User: "Rather than using FastPM for the COLA estimate, use the production version of sCOLA from https://git.aquila-consortium.org/Aquila-Consortium/simbelmyne".
That server (athos.iap.fr, 194.57.221.134) is UNREACHABLE from Perlmutter (ports 443 / 22 / 80 time out from compute and login nodes; no public
mirror found), so sCOLA could not be built or run here. User: "Plot the 690 on the plot with an astrix and add a dashed bar extending directly above
to 1400. Make a note of this." The light-cone panel's COLA bar is now **sCOLA (10), extrapolated from the paper's rates** (Aubin, Leclercq & Lavaux,
arXiv:2610.26639; inputs verified against the abstract + sec. I only, the oversimulation factors from a summary): 4.6 CPU-s per million evolved
particles per step, 10 KDK steps from a = 0.05, PM mesh 2x the particle grid, ICs not counted; scaled to our uniform-512 R = 5 Gpc/h light cone
(7.0e10 particles kept, dx 1.95; the buffer keeps its physical width, so the oversimulation carries over). **690 CPU-h** (solid bar, `*`) = their
recommended 192/16 tiles (oversimulation 1.59) with their light-cone tile stop (-52%); **dashed to 1400 CPU-h** ~ the 64/16 tiles as run in the
paper (3.38) with the stop, or 192/16 without it (3,050 CPU-h for 64/16 without the stop is off the bar). Plotted in node-h at 128 cores per node
(5.4 / 10.9). Their CPU-h are on their cluster, not Perlmutter Milan; their 52% stop saving is for an octant to z = 10.9 (ours saves ~30% at R = 5).
The box panel keeps the measured FastPM COLA bar. Once the code is on Perlmutter (clone elsewhere, rsync to /pscratch/sd/c/cjacobus/ext_codes/), the
bar becomes a real run. Layout (same request): both bar panels carry a right-hand CPU axis (CPU node-s / node-h, same scale as the GPU axis); the r(k)
label and tick labels are on its panel's right side; the square panels are larger (wspace 0.36 -> 0.10, top row 4.6 -> 5.2).

### Addendum 2026-11-26 (d): volume-scaling figure (extrapolated from the records above)

User: "Make a plot showing how our mosaic tiles scale at uniform 512 vs distributed codes without tiling. Plot log-log volume vs time, from
1 Gpc^3 to 1000. extrapolate from timings we already have." `code-comp/codes_scaling_volume.{pdf,png}` (`investigations/plot_codes_scaling.py`,
record `results/codes_scaling_volume.json`; nothing new was run). Left: total forward cost vs V (GPU-h / CPU node-h on one axis); right: cost per
Gpc^3. Rules: ours (tiled) = 2.41 GPU-s per Gpc^3 forward, 7.30 gradient, x V (after the ICs a tile exchanges only the 2LPT long-range-source
halo), with three measured anchors (one tile; 64 tiles on 4 GPUs, 2.50 GPU-s per Gpc^3; the R = 5 Gpc/h light cone, 0.269 GPU-h, cheaper per
volume through the tile stop). Untiled codes = their measured 1 Gpc^3 box cost x V log N(V) / log N(1) (RAMSES x V) -- PERFECT weak scaling,
communication not charged: LOWER BOUNDS for JaxPM (distributed FFT), FastPM, COLA, Gadget-4, RAMSES. DISCO-DJ / pmwd (single-device codes) are
their 1 Gpc^3 points; their measured tile-ensemble light cones are shown as open markers at 523.6 Gpc^3. sCOLA (also tiled) is linear from the
paper's rates (76.7 node-s per Gpc^3), not run. At 1000 Gpc^3: ours 0.67 / 2.0 GPU-h fwd / grad; JaxPM >= 16.7 / 179 GPU-h; FastPM / COLA >= 18
node-h; sCOLA ~21 node-h; RAMSES >= 2.1e3, Gadget-4 >= 3.2e3 node-h. Not shown: our global coarse IC stage (it grows with V; the comparison
excludes IC generation for every code). The one measured multi-NODE point of ours is with ICs (the 25-rank layer, sec 13 of DIFFPM_DESIGN.md)
and is therefore not on this figure.

### Addendum 2026-11-26 (e): published weak-scaling bands; weak-scaling measurement jobs

User: "I would have expected the slopes of the distributed (non-mosaic) codes to be steeper" -> "queue jobs to measure these times for all codes.
meanwhile fill in the plot with estimated numbers from their published results". The first version charged the untiled codes only N log N
(perfect weak scaling: log2 N 27 -> 37 over 1 -> 1000 Gpc^3, a slope ~1.05 on log-log). Now each untiled code is a band: perfect scaling (thin) to
cost / e(P) with a PUBLISHED weak-scaling efficiency (bold), P = V devices at the measured box's load, extended log-linearly in P, floored at 20%:
Gadget-4 66% at 1e5 cores vs 1 core w.r.t. N log N (Springel+ 2021 sec. 10.2, Fig. 62; read from the paper's text) -> 0.76 at 1000 nodes relative
to one node; RAMSES 65% per x64 ranks (DEUS, arXiv:1206.2838, full run; 90% for the Poisson solver alone -- from a search snippet, not re-read);
FastPM / COLA: no weak-scaling test published (Feng+ 2016 sec. 2.4 is strong scaling: cost x1.45 for x64 cores), proxy CUBEP3M 58% per x25 cores
(Harnois-Deraps+ 2013 as quoted by Springel+ 2021); JaxPM: jaxDecomp's FFT weak scaling read off Kabalan+ 2026 (JOSS 11, 8852) Fig. 3 (float32,
H100, 2^20 elements per GPU: 0.119 ms at 2 GPUs -> 0.388 ms at 256, x3.26 vs x1.33 for N log N = 41% per x128), applied to the whole step --
pessimistic (tiny local volume, FFT only part of a step). At 1000 Gpc^3 forward (published edge): JaxPM 84 GPU-h, FastPM / COLA ~89 node-h, RAMSES
5.0e3, Gadget-4 4.2e3 node-h; ours 0.67 GPU-h (linear, multi-node unmeasured), sCOLA ~21 node-h.

Measurement jobs (submitted 2026-11-26; launchers in slurm/): weak scaling at a fixed load per device --
* ours: `weak_scaling_ours.sbatch` (bench_5gpc_mosaic.py with the new `BENCH_NOIC=1`: IC stage outside the timer, forward(ic=),
  grad_through(ic_adjoint=False)), one C = 512 tile per GPU, 1 / 8 / 64 GPUs = 1^3 / 2^3 / 4^3 tiles, block frame + MPI + local painting + LR coarse
  frame, DM, all 8 steps (LH_LC_STOP=0), BFC: jobs 62068242 / 43 / 44 (chained afterok).
* JaxPM's own distributed mode: `weak_scaling_jaxpm.sbatch` + `investigations/weak_scaling_jaxpm.py` (jax.distributed, NamedSharding over a 2-D pencil
  grid, jaxdecomp FFT + halo 32), 512^3 per GPU, 1 / 8 / 64 GPUs, 64 steps, IC timed separately: first chain 62068245 failed at once (JaxPM 0.1.6 autoshmap passes check_rep positionally; JAX 0.9 made it keyword-only check_vma -- shimmed in the driver, no arithmetic change), resubmitted 62068439 / 40 / 41. jaxdecomp 0.2.9 under JAX 0.9.0 on
  CUDA is untested -- the 1-GPU arm (debug) is the canary.
* FastPM / COLA: `weak_scaling_fastpm.sbatch`, 512^3 per CPU node, 1 / 8 / 64 nodes, FastPM's own ICs from the CAMB table, IC time removed by a
  one-step run: FastPM 62068248 / 49 / 50, COLA 62068251 / 52 / 53 (account cusp).
* Gadget-4 / RAMSES: `weak_scaling_nbody.sbatch`, 256^3 per node: 8 nodes on the measured uniform 512^3 box's inputs (62068254 / 55); the 1-node point
  at that load is the measured 256^3 / 500 Mpc/h tier run. A 64-node Gadget-4 point needs 1024^3 ICs and a PMGRID = 1024 build (not set up); RAMSES
  ascii ICs do not scale to 1e9 particles (one reading rank) -- grafic ICs would be needed.
When they finish, `plot_codes_scaling.py` should take the measured e(P) in place of the published ones (not wired yet).
