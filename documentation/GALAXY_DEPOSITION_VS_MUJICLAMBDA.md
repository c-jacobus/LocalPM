# Galaxy deposition: ours vs MujicΛ's vs Eulerian b1 + b2, on a matched forward against Abacus

2026-11-13. Record of one test, prompted by the IPMU paper below. Chronological log entry: `SAMPLING_RESULTS.md` sec 9.130 (+ addendum).
Status: **done, one train box / one test box / one HOD sample** -- indicative, not a calibration.

## 1. The paper

**MujicΛ** -- C. Dong, B. Horowitz, A. E. Bayer, K.-G. Lee (Kavli IPMU / UTokyo / LBNL / Flatiron CCA), arXiv:2604.26823, submitted 29 Apr 2026,
"to be submitted to JCAP". <https://arxiv.org/abs/2604.26823> (DOI 10.48550/arXiv.2604.26823).
Title on the abstract page: *"MujicΛ: Reconstructing Initial Conditions from Incomplete Redshift Surveys with Projected Optimization"*; the
HTML / PDF body prints *"MujicΛ: Initial Condition Reconstruction on Realistic Redshift Surveys with Augmented Optimization"* -- check before citing.

What it is (read in full from the arXiv HTML, 2026-11-13): an **optimiser, not a sampler**. Initial conditions at FIXED cosmology (Planck13),
no posterior, no cosmological or bias parameters inferred.

| ingredient | MujicΛ |
|---|---|
| gravity | JaxPM (<https://github.com/DifferentiableUniverseInitiative/JaxPM>; FastPM scheme), 256^3 particles at 1.95 cMpc/h, 2LPT to a = 0.1, 18 leapfrog steps at constant Δa = 0.05 |
| geometry | lightcone cone inside a 500 cMpc/h cube centred 400 cMpc/h from the observer; 25.8% of the cube holds tracers; snapshots at a = 0.8, 0.9, 1.0 + an iterative lightcone scheme |
| redshift space | particles shifted along the line of sight by their velocity (their eqs. 2-3); no finger-of-god term |
| galaxy model (their eq. 4) | λ_G = N̄_G (1 + δ_m)^α · sigmoid(K (δ_m − δ_th)) on the evolved matter mesh; fiducial (α, δ_th, K) = (0.7, 1.2, 3.0), "mainly valid for large scales"; × a radial × angular survey response |
| likelihood | Poisson per mesh cell on CIC-binned galaxy counts; no free noise parameter |
| Gaussianity of the ICs | no prior penalty: L-BFGS on the likelihood + a PROJECTION (z-score normalisation; clip-and-resample \|s\| > 10; rank-order matching to a Gaussian in real space and in 100 \|k\| bins, skipping k < 0.1 h/cMpc) |
| schedule | 250 iterations at 4 cMpc/h (matching every 5), then 3,600 at full resolution (matching every 20) |
| cost | "roughly 3030 hours ... on one 32GB NVIDIA V100 GPU" as extracted -- very likely a rendering artefact of "~30 hours"; check the PDF |
| code release | none stated |

**Their mock (the "SAM sources").** A semi-analytic lightcone, not an HOD:

- Lightcone catalogue "H15", lightcone LC001: B. M. B. Henriques, S. D. M. White, P. A. Thomas, R. Angulo, Q. Guo, G. Lemson, V. Springel,
  R. Overzier (2015), *Galaxy formation in the Planck cosmology - I*, MNRAS 451, 2663. arXiv:1410.0365, DOI 10.1093/mnras/stv705.
- The "Munich" SAM as cited in their text: Q. Guo et al. (2011), *From dwarf spheroidals to cD galaxies*, MNRAS 413, 101. arXiv:1006.0106,
  DOI 10.1111/j.1365-2966.2010.18114.x.
- N-body: the Millennium simulation (500 cMpc/h, 2160^3): V. Springel et al. (2005), Nature 435, 629. astro-ph/0504097,
  DOI 10.1038/nature03597. Code GADGET-2: V. Springel (2005), MNRAS 364, 1105, astro-ph/0505010.
- Rescaled to Planck13 (box 500 → 480.279 cMpc/h) with R. E. Angulo & S. Hilbert (2015), MNRAS 448, 364. arXiv:1405.5888, DOI 10.1093/mnras/stv050.
- Lightcone construction: J. Blaizot et al. (2005), *MoMaF: the Mock Map Facility*, MNRAS 360, 159, astro-ph/0309305; line of sight after
  M. G. Kitzbichler & S. D. M. White (2007), MNRAS 376, 2, astro-ph/0609636.
- Selection: r < 21, 20° half-opening angle, 0.07 < z < 0.22 → 1.06 × 10^6 galaxies over ~1.24 × 10^3 deg^2. Cosmology: Planck 2013 XVI
  (arXiv:1303.5076): σ8 = 0.829, h = 0.673, (Ω_Λ, Ω_m, Ω_b) = (0.685, 0.315, 0.0487).
- Their bias form is taken from M. Ata, F. Kitaura, V. Müller (2015), MNRAS 446, 4250 (arXiv:1408.2566) and J. Jasche & G. Lavaux (2019),
  A&A 625, A64 (arXiv:1806.11117). FastPM: Y. Feng et al. (2016), MNRAS 463, 2273 (arXiv:1603.00476); A. E. Bayer et al. (2021), JCAP 01, 016
  (arXiv:2007.13394).

**Our target here** is different: AbacusSummit small boxes with CompaSO haloes and an HOD (standard references, quoted from memory and not
re-verified today: N. Maksimova et al. 2021, MNRAS 508, 4017, arXiv:2110.11398; B. Hadzhiyska et al. 2022, MNRAS 509, 501, arXiv:2110.11408;
Z. Zheng, A. Coil, I. Zehavi 2007, ApJ 667, 760, astro-ph/0703457). So this test puts their galaxy MODEL on our forward and our data; it does not
reproduce their reconstruction or their mock.

## 2. How the three depositions differ

| | ours (HEFT) | MujicΛ | Eulerian b1 + b2 |
|---|---|---|---|
| where the bias lives | Lagrangian: operators of the initial field (1, δ, δ², s², ∇²δ at Λ = k_Nyq/2) are particle WEIGHTS | Eulerian, local: a function of the evolved matter density in the cell | Eulerian, local: polynomial in the evolved matter density |
| how it reaches the mesh | weights advected with the particles, CIC-deposited (5 deposits) | matter CIC mesh (1 deposit), then a cell-wise non-linear map | matter CIC mesh, then δ and δ² − ⟨δ²⟩ |
| free numbers | 5 linear coefficients | α, δ_th, K (non-linear) + normalisation | b1, b2 (+ a smoothing scale) |
| sign | can go negative | positive by construction (needed for their Poisson likelihood) | can go negative |
| redshift space | particles moved along the LOS before deposit | matter painted at redshift-space positions | same |
| finger of god | potential-width dispersion per particle (production default) | none | tested with the same potential-width dispersion |

## 3. Test

`investigations/abacus_deposition_compare.py TRAIN TEST TARGET` (fits + scores; CPU or one GPU, ~8 min),
`investigations/plot_abacus_deposition_compare.py TEST TARGET` (figures). Run: `... 3000 3001 sat`.

- **Shared forward** (so only the deposition differs): the saved states of `abacus_evolved_ops.py build` = AbacusSummit small boxes
  c000 ph3000 / ph3001, Abacus's own initial conditions truncated to 256^3 in 500 Mpc/h (1.95 Mpc/h), Zel'dovich ICs + 8 BullFrog PM steps to
  z = 0.2, line of sight = z (the `abacus_tracer_validation.py` protocol). Not the production 12-step / 2LPT forward.
- **Target**: CompaSO HOD galaxies, sample `sat` (n = 3.0 × 10⁻⁴ (h/Mpc)³, satellite fraction 0.28-0.29), in real space and in redshift space
  from the same random draws (the redshift-space field equals the cached `T_sat` to 1e-7).
- **Fits on ph3000, scores on ph3001.**
  - ours: least squares for the 5 coefficients at k ≤ 0.4, per space; redshift space also with a potential-width dispersion
    A √((D − D0)₊) from the forward's own potential (Gaussian R = 7.8 Mpc/h), frozen draws, (A, D0) by a grid (chosen: 0.15, 0: rms 2.2 Mpc/h on 60% of particles).
  - MujicΛ: (α, δ_th, K) by maximising THEIR Poisson likelihood of the CIC galaxy counts, per space: real (1.30, 4.16, 0.85), redshift
    (0.96, 7.18, 0.39); their fiducial is worse by 22,700 / 16,000 in −ln L. Their fiducial values are also scored as published.
  - Eulerian b1 + b2: least squares at k ≤ 0.4; Gaussian smoothing R ∈ {0, 2, 4, 6} Mpc/h chosen on train (R = 0 won in both spaces);
    (b1, b2) = (2.22, 0.020) real, (1.51, 0.051) redshift; redshift space also with the potential-width dispersion of the matter particles (chosen A 0.1, D0 100).
- **Absolute checks** (CLAUDE.md): σ8(δ_L) 0.818 / 0.825 vs the band-limited 0.808; evolved matter σ 2.5, skewness +27, max 500-560.
- **Statistics**: T(k, μ) = √(P_model / P_Abacus) (the target's shot noise is inside P_Abacus) and the cross-correlation r(k, μ), three μ bins.

## 4. Results (test box ph3001, μ-averaged, k = 0.12 / 0.20 / 0.32 / 0.52 h/Mpc)

| space | model | T | r |
|---|---|---|---|
| real | ours: HEFT deposit | 0.976 / 0.956 / 0.907 / 0.842 | **0.958 / 0.928 / 0.899 / 0.867** |
| real | MujicΛ form, fitted | 1.175 / 1.152 / 1.092 / 1.005 | 0.947 / 0.915 / 0.881 / 0.844 |
| real | MujicΛ form, their fiducial | 0.674 / 0.579 / 0.470 / 0.357 | 0.923 / 0.863 / 0.806 / 0.745 |
| real | Eulerian b1 + b2 | 1.058 / 0.955 / 0.837 / 0.729 | 0.944 / 0.907 / 0.869 / 0.827 |
| redshift | ours: HEFT deposit | 0.923 / 0.921 / 0.885 / 0.786 | **0.959 / 0.915 / 0.842 / 0.735** |
| redshift | ours: HEFT + potential width | 0.951 / 0.931 / 0.861 / 0.719 | 0.959 / 0.916 / 0.842 / 0.725 |
| redshift | MujicΛ form, fitted | 0.965 / 0.948 / 0.892 / 0.761 | 0.957 / 0.912 / 0.837 / 0.728 |
| redshift | MujicΛ form, their fiducial | 0.722 / 0.653 / 0.559 / 0.422 | 0.934 / 0.878 / 0.797 / 0.670 |
| redshift | Eulerian b1 + b2 | 0.959 / 0.907 / 0.820 / 0.677 | 0.950 / 0.901 / 0.821 / 0.701 |
| redshift | Eulerian b1 + b2 + potential width | 0.961 / 0.905 / 0.811 / 0.655 | 0.949 / 0.901 / 0.820 / 0.699 |

Figures: `figures/abacus_deposition_fields_3001_sat.png` (1 + δ, 3 Mpc/h Gaussian, 31 Mpc/h slab; real space x-y, redshift space x-z;
columns Abacus / ours / MujicΛ fitted / Eulerian b1 + b2), `figures/abacus_deposition_tr_3001_sat.png` (T and r vs k in three μ bins, with the
Poisson expectation √(1 − 1/(n̄P))). Data: `results/abacus_deposition_compare_3001_sat.json`; fields
`$PSCRATCH/hyppm_runs/abacus_evolved_ops/deposition_compare_3001_sat.npz`.

## 5. Reading

1. **Ranking in r is the same at every k and μ, both spaces: HEFT deposit > MujicΛ's power law + threshold (fitted) > Eulerian b1 + b2.**
   Real space at k = 0.52: 0.867 / 0.844 / 0.827 (error power 1 − r² 0.25 / 0.29 / 0.32).
2. **Real space separates them; redshift space nearly does not.** In redshift space HEFT and the fitted MujicΛ form agree to 0.007 in r at
   all k; MujicΛ has the better amplitude along the line of sight below k = 0.3 (T 1.00-1.04 at μ > 2/3 vs our 0.90-0.98).
3. **A Poisson fit to counts does not fix the two-point amplitude:** the fitted MujicΛ form over-predicts real-space power by 33-38% at
   k ≤ 0.2 (T 1.15-1.18) while its r is good.
4. **Their published parameters do not transfer to this sample** (T 0.36-0.72): the form must be refitted per tracer.
5. **The quadratic Eulerian form is the weakest and its T is not flat** (1.06 → 0.73 in real space): two local polynomial terms on an
   unsmoothed, strongly non-Gaussian mesh; smoothing before squaring only loses correlation (train r 0.883 → 0.720 for R = 0 → 6 Mpc/h).
6. **The potential-width dispersion is not a field-level gain on this forward for any of the three** (|Δr| ≤ 0.01; it removes power at
   μ > 2/3 above k = 0.3). Its recorded gains (9.76, 9.83) are in P0 / P2 on the production forward; this is not in conflict, but it is not support either.
7. **All models beat the Poisson expectation for r** (redshift space, k = 0.5: 0.73 vs ~0.5; real space: 0.87 vs 0.75): the galaxies'
   stochasticity given the matter field is strongly sub-Poisson. Same conclusion as `SAMPLING_RESULTS.md` 9.129 from the SBI side.
8. Their intensity is positive everywhere; our deposit dips negative in voids (smoothed 1 + δ minimum −0.26 in the real-space slab).

## 6. What we take from the paper

- A count-based likelihood has no noise amplitude to mis-set; ours had one fixed and wrong for Abacus (9.129). Poisson itself is not right for
  us (sub-Poisson stochasticity, signed field), but a density-dependent or count-based noise term is the next thing to test.
- Projection onto the Gaussian set in place of a prior penalty closes the escape route that makes our profile likelihood run to high
  amplitude (9.126). Untested here; cheap with the existing MAP code; discontinuous, so for optimisers only.
- Their stated limits match ours: bias misspecification along filaments and knots, no FoG, resolution effects above k ≈ 0.3.

## 7. Limits of this test

One train and one test box; one HOD sample (satellite-rich, n = 3 × 10⁻⁴); the older Zel'dovich + 8-step forward at 256^3; coefficients fitted
by least squares (ours, b1 + b2) vs Poisson likelihood (MujicΛ) -- each model with its own natural objective, which is not the same objective;
T includes the target's shot noise. No reconstruction was run: this compares forward galaxy models at the TRUE phases only.
