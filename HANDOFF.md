# Handoff: paper6 follow-up 1 (viscous SOA + AS skin and water trapping)

Paste the "Prompt for the new session" at the end together with this zip (soa_followup1.zip).

## Goal
paper6 (AIOMFAC-based phase-field model of LLPS in drying PEG-400 + AS droplets) proposed four follow-ups; #2 (sub-micron
size-dependent LLPS) is running elsewhere. This work started #1: viscous SOA + AS, mobility D(w) from AIOMFAC-VISC,
Pe_evap >= 30 regime, skin formation, water trapping, layers. It also answered paper6 review items A-1 (3D vs 2D) and
A-2 (H = 0 control, exact binodal a_w).

## State (2026-10-20)
- Done: solver port + validation, MBTCA + AS tables, 11 SOA runs, 7 PEG runs (+4 validation runs), figures, write-up doc
  ("후속 연구 1 예비 결과", claude.ai artifact on the old account; export it to Markdown/Word and attach).
- All numbers below are in `figures/summary.csv` and `runs/<tag>_hist.csv`.

## Environment (no dolfinx needed)
```
git clone https://github.com/SeoulTechPSE/aiomfac-python.git && pip install -e aiomfac-python
pip install epam.indigo "jax[cpu]" numpy scipy pandas matplotlib
```
PEG runs need the paper6 bundle data (not in this repository): unzip m3f_bundle.zip so that `m3f_bundle/data`
sits next to `sph1d.py` (git-ignored), or set `M3F_DATA=<path>/data`, or pass `--data`. SOA runs use `--system results/MBTCA`.
Typical SOA run: `python3 sph1d.py --system results/MBTCA --rh_ref 0.75 --rh0 0.85 --n 600 --grade 10 --dtmax 2
--nsnap 50 --wmin 1e-6 --lfloor 1e-7 --rh 0.30 --visc 1 --tend_s 200 --tag soa_rh0.30_xi1_e0` (~7-15 min on 1 core).

## Key decisions and why
1. Solver: JAX port of paper6 `code/m3g_drying_sph.py` (conda-forge blocked, no FEniCSx). Same P1 weak form;
   Jacobian by 12 coloured JVPs + banded LU. Validated: sigma_num planar 0.00568 vs 0.00576 (M3e); 2D disc R(t),
   a_w,surf vs the paper6 m3g states to 4 digits.
2. Implicit radius (`--implicit 1`, default): explicit Rdot overshot once a thin low-mobility skin formed
   (surface w_water < 0). R(t+dt) is a Newton unknown (bordered banded solve).
3. Positivity: organic in the AS-rich phase is ~1e-7 at RH 0.3; WMIN 1e-3 / mobility floor 1e-4 let w_P go to
   -0.02 and runs collapsed late. SOA runs use --wmin 1e-6 --lfloor 1e-7; PEG runs keep the paper6 values.
4. SOA proxy MBTCA (O:C 0.75): SRH 0.8169 (PEG-400 0.9016). C19H28O7 dimer, pinic, pinonic acid are immiscible
   with AS at all RH in AIOMFAC (rejected). DTAA (SRH ~0.985) and terpenylic acid (~0.96) are alternatives
   (`SOA=DTAA python3 s1_phases.py` etc.).
5. G_ex fit: degree 12 with the water ideal term w(ln w - 1)/M_w split off (valid w_water >= 0.04). Tie lines within
   0.003 (RH 0.75-0.40), 0.01-0.02 near the critical point; ln a_w within +-0.005 to RH 0.2. Systematic ln a_w bias
   -0.0015 -> final radius 0.8029 vs AIOMFAC 0.7995 at RH 0.3.
6. Viscosity: AIOMFAC-VISC, x_org-weighted aquorg/aquelec (as paper6). The organic phase holds AS (w 0.22-0.29), so
   it is only 10^3.5-10^5.6 Pa s at RH 0.2: semi-solid skin, not glass. Dry eta0 = 6e10 (D2018 Tg 286 K), 1e12,
   1e14, 1e16 as an oligomer sensitivity. Mobility L_i ~ D_ref (eta_ref/eta)^xi, eta_ref 0.0086 Pa s, D_ref 1e-10.
7. Mobility normalisation (session 2): D = D_ref at eta_ref = 0.0086 Pa s for every eta0 (D*eta fixed, Stokes-Einstein);
   the first eta0 runs normalised at each run's own initial viscosity (up to 1.9x larger D).
8. Metric: remaining evaporable water f_w = (R^3 - Rinf^3)/(1 - Rinf^3), Rinf = each run's own final radius.
   Layered xi = 1 runs hold ~0.7 % more water than the constant-D run in their diffuse interfaces (artefact).

## Results
| case (RH 0.85 -> ) | t90 (s) | t99 (s) | layers |
| --- | --- | --- | --- |
| 0.30 constant D | 0.14 | 0.26 | 2 |
| 0.30 xi 0.5 | 0.16 | 0.60 | 2 |
| 0.30 xi 1, eta0 6e10 / 1e12 / 1e14 / 1e16 (D*eta fixed, `*_er`) | 0.68 / 1.1 / 2.6 / 6.6 | 11.6 / 24.1 / 82.6 / 315 | 7 |
| 0.30 xi 1, H = 0 | 0.71 | 12.4 | 6 |
| 0.30 xi 1, 60 s ramp | 43 | 69 | 2 |
| 0.50 / 0.80, xi 1 | 0.28 / 0.77 | 1.2 / 3.0 | 3 / 2 |
(t90/t99 log-interpolated between snapshots; the first draft of the doc used the first snapshot past the level and the
own-eta_ref eta0 runs: 12.4 / 24.5 / 61.5 / 175, H = 0 14.5. The 1 % level is close to the model floor: xi = 1 runs
end 0.6-0.8 % above the constant-D radius, the ramp 0.2 % below; `t_mean_s` (mean a_w within 0.01 of RH: 31 / 62 / 222 /
944 s) gives the same eta0 ratio.)
- Late decay time tau = 0.36-0.42 L^2/D_shell with D_shell from the harmonic (series) mean of the mobility factor over the
  outer MBTCA-rich shell (L 0.55-0.7 um; fine mesh 0.48); the doc's 0.8-1.1 came from a geometric mean. `figures/scaling.csv`.
- Surface a_w within 0.02 of RH by 0.36 s in all step runs (within 0.01 only by 0.62 s); surface w_MBTCA reaches 0.71 at
  0.10-0.11 s (eta0 1e16: first snapshot 0.2 s), peak 0.74, for H = 2 and H = 0.
- Mesh check (n 1200, grade 20): R within 5e-4, mean a_w within 1e-3. Mass error < 1.4e-6 everywhere.
- PEG A-1: 3D final R 0.824 (AIOMFAC 0.820) vs 2D 0.749 (0.743); aqueous onset 0.17 s (3D) vs 0.22 s (2D);
  95 % radius change 0.85 vs 1.13 s; onset mean a_w 0.893-0.903 vs binodal 0.9016
  (onset times resolved to one snapshot, ~12 %).
- PEG A-2 (H = 2 / H = 0): onset time 0.155/0.155, 0.173/0.173, 0.138/0.123 s at Pe 0.038/0.38/3.8; with H = 0 the
  AS-rich phase forms at the surface (X = 1) and covers it (final surface w_PEG 0.002). Location/time of onset =
  evaporative enrichment; PEG-rich shell = wetting.

## Session 2 (2026-10-20): review fixes and sensitivity (branch review-fixes)
- Mobility normalisation: D_ref = 1e-10 was set at each run's own initial viscosity, which grows with eta0 (0.0086,
  0.0100, 0.0128, 0.0163 Pa s), so the high-eta0 runs had D*eta up to 1.9x too large for Stokes-Einstein. With
  `--eta_ref 0.0086` (runs `*_er`): t99 11.6 / 24.1 / 82.6 / 315 s (was 11.6 / 21.1 / 57.5 / 168). The eta0 range
  then spans 27x in t99, more than xi 0.5 vs 1 (19x): the doc's "xi matters far more than eta0" no longer holds.
- Interface width (kappa x0.5 / 1 / 2, n 1200): t99 11.5 / 11.5 / 10.5 s (eta0 6e10), 165 / 169 / 168 s (1e16);
  tau unchanged. Layer count 10 / 6 / 2 and 9 / 7 / 5, L 0.45 / 0.55 / 0.68 um (~kappa^0.3). Seed 2: same 6 layers.
  => drying times are robust; the number of layers (and L) is set by the artificially wide interface, not a prediction.
  The step-vs-ramp layer-count contrast (7 vs 2) must not be offered to experiments as is.
- Scaling: tau does not follow L (tau/(L^2/D_shell) 0.28-0.58 across kappa). The whole-particle time
  R^2/(pi^2 D_ref <factor>_harm) gives tau/t = 0.11-0.19 for all xi = 1 runs at RH 0.30 (tau 5-164 s), independent of
  kappa, eta0, eta_ref and seed: the late drying is set by the bulk organic-phase mobility, not by the outer shell.
- Interface-held water (f_w floor vs constant D): 0.6-0.7 % for all kappa except e0 kappa x2 (2 layers, 0.09 %); the
  floor is not simply proportional to the layer count.

- Size dependence (`run_size.sh`, eta0 6e10). sph1d.py is nondimensional (time unit R0^2/D_ref, kappa in R0^2), so
  changing only R0 rescales time exactly (R1_naive: t99 0.1159 s = 10 um x 0.01). With the physical interface width
  fixed (kappa_nd = 2e-4 (10 um/R0)^2): 30 um has 16 layers, tau 57.0 s, tau/R0^2 +8 % vs 10 um (tau ~ R0^2.07, t99
  119 s), c = tau/(R^2/pi^2 D_harm) 0.115. 1 and 3 um do NOT phase-separate (the artificial interface, ~0.1-0.5 um, does
  not fit), D_harm is 6-9x larger and t99 7-9x shorter than R^2 scaling; c 0.088 / 0.100. Sub-10 um results need a
  thinner (physical) interface and a finer mesh; LLPS suppression itself is a sub-micron effect (follow-up #2).

- Three-mobility model (`--mob3 1`, `run_mob3.sh`, fig7): species mobilities m_i = d_i M_i w_i (eta_ref/eta)^xi_i in the
  fast-mode Onsager matrix Lambda_ij = m_i delta_ij - (m_i w_j + w_i m_j) + w_i w_j sum_k m_k for the exchange potentials
  (PSD, same 4 unknowns per node; a vanishing matrix mobility still lets water leave via w_P^2 m_W, unlike slow mode).
  Organic and AS: xi = 1; water: xi_w, anchored at pure water (D ~1.9e-9 m2/s, 1.08 mPa s at 290 K, approximate):
  dW = 19 (1.08e-3/8.604e-3)^xi_w. `--mob3 0` reproduces the earlier runs bit for bit (checked).
  t99 (s), RH 0.30, D*eta fixed:   xi_w 0.5 / 0.75 / 1      2-mobility (xi 1)
     eta0 6e10                     2.3 / 28 / 249            11.6
     eta0 1e16                     9.8 / 321 / >=4000 (not at equilibrium at 1e4 s)   315
  Matrix form alone (all mobilities constant): t99 0.41 vs 0.26 s. With dW = 1 (runs m3w*): xi_w 0.5 gives 15 / 87 s.
  => The water diffusion law is now the dominant uncertainty: xi_w 0.5 -> 1 changes t99 by 100x (eta0 6e10) to >400x
  (1e16); eta0 changes it by 4x (xi_w 0.5) to >16x (xi_w 1). The 2-mobility xi = 1 results sit near xi_w ~ 0.75.
  tau ~ R^2/(pi^2 D_bar) with D_bar from the organic factor no longer applies (water has its own mobility).

- Water diffusion constrained by measurements (session 2, 2026-10-21; results/water_diffusion/README.md, fig8, fig9).
  Lienhard 2015 (3-MBTCA, EDB) and Price 2014 (raffinose/M5AS with 7.7 % AS, Raman) agree on D_w(a_w) at 290 K
  (1.8e-14 / 1.6e-14 at a_w 0.2, 3.7e-11 at 0.75). Against the model viscosity of the AS-containing MBTCA-rich phase
  they imply xi_w 0.90 / 0.84 (0.35-0.4 decades rms) for eta0 6e10, but 0.64-0.68 for eta0 1e16: xi_w is not
  transferable, so `--dw_model` takes D_W(a_w) at the local a_w directly (`run_dw.sh`).
  t99 (s), RH 0.30, 10 um, D_W measured:  Price 2015 SOM (x100) 21 | M5AS 54 | 3-MBTCA 116 | Lienhard SOA 608
     eta0 1e16 (organic xi 1, same D_W):                         M5AS 53 | 3-MBTCA 129
  => With the water diffusivity from data, the trapping time is 50-130 s for acid/AS-type matrices (5-10x the 2-mobility
  baseline of 11.6 s) and nearly independent of eta0: in the 2-mobility model the eta0 dependence came from tying water
  to the organic mobility. The spread between SOA data sets (21-608 s) is now the main uncertainty; an oligomer-rich SOA
  should be represented by its own D_W(a_w) data, not by eta0.

## Session 3 (2026-12-05): temperature as a parameter
- `T_K` (environment, default 290.15) in `soa_common.py`/`srh.py`/`water_diffusion.py`; files carry `_<round(T)>K`
  (290 K names unchanged). `sph1d.py --T` picks `gex_fit_`, `m3a_peg_as_`, `tables_` and `dw_aw_<TAG>` and checks the
  fit's stored T. PEG (paper6 bundle) stays 290 K only. `s3_gexfit.py` default degree is now 12 (= the committed fit).
- Regression at 290.15 K: water_diffusion.py CSVs byte-identical, a 20 s `--dw_model mbtca` run bitwise identical.
- 294.15 K tables (results/MBTCA/*_294K.*, results/water_diffusion/dw_aw_294K.csv): phase compositions within 0.004
  in w_water of 290 K, viscosity 1.3-1.6x lower (eta0 VTF 6.8e9 vs 6e10), D_W(a_w) 1.2-1.44x higher; separation RH
  MBTCA 0.8171 (290 K 0.8169), PEG-400 0.9025 (0.9016). The G_ex fit (degree 12) matches as at 290 K for RH 0.3-0.81
  (tie lines within 0.011); at RH 0.25/0.20 fsolve does not converge at either T (the 0.082 'max deviation' is that).
- `sph1d.py --T` now scales the defaults D_ref = 1e-10 T/290.15 (with --eta_ref fixed, D eta/T is constant as
  Stokes-Einstein requires) and Dg = 2.5e-5 (T/290.15)^1.75; both factors are exactly 1 at 290.15 K (20 s run
  bitwise identical). An explicit --D/--Dg is used as given.
- `run_temp.sh` (RH 0.85 -> 0.30, 10 um, measured D_W, D*eta fixed): mbtca t90 6.8 -> 5.0 s, t99 115.8 -> 90.6 s
  (x1.28); m5as t90 3.6 -> 2.8 s, t99 54.0 -> 45.6 s (x1.18). Final R 0.8009 -> 0.8004. (Re-run 2026-12-06 with the
  1.4.0 294 K tables; the first version, 4.5 / 84.8 s and 2.6 / 43.9 s, used 1.3.0 viscosities 0.07 log10 too low.) The *_D290 runs (D, Dg of
  290 K) differ by < 0.7 %: the water mobility is the absolute D_W(a_w, T), so the speed-up comes from D_W (x1.2-1.44)
  and the lower viscosity (x1.3-1.6), not from D_ref or Dg. analyze.py reads soa294_* (T_K column in summary.csv and
  scaling.csv, R_eq from the phase table at T) and draws fig10_temperature.png.
- Re-running s3_gexfit.py at 290 K does not reproduce the committed coefficients bitwise (ill-conditioned LSQ, same
  tie-line quality); the committed gex_fit_290K.npz is kept.

## Session 3b (2026-12-05): core-shell initial condition (E11 prerequisite)
- `sph1d.py --init coreshell`: tie line of the fitted g at --rh0 (fsolve from the AIOMFAC tie line; RH 0.80: org
  0.3396/0.2273, aq 0.0981/0.3577 vs AIOMFAC 0.3460/0.2253, 0.0958/0.3604), core radius from the lever rule on the
  overall organic:AS ratio (brentq on the tanh profile, P:S exactly 1), no noise. Default --init single is bitwise
  unchanged (20 s run).
- Hold tests (RH stays at rh0): RH 0.75 20 s and RH 0.80 100 s, surface a_w stays at rh0 to 1e-4, R moves 3-4e-4
  (interface relaxation), mass 1e-8: the start state is an equilibrium of the model.
- Step RH 0.80 (core-shell) -> 0.30, measured D_W 3-MBTCA (run_coreshell.sh): mean a_w history and the time to mean
  a_w within 0.01 of RH (210.6 s) equal the homogeneous RH 0.85 start (210.2 s). t90/t99 are 16.7/175 s vs 6.8/116 s
  only because f_w is normalised by the evaporable water from rh0 (less from 0.80, so 1 % is a smaller amount);
  compare t_mean_s, not t99, across start states. The AS core phase separates again inside (organic-rich centre),
  final structure organic centre / AS-rich layer / organic shell (2 organic layers, as the homogeneous start's 2-3).
  R_final 0.8419 vs R_eq (AIOMFAC, relative to the RH 0.80 state) 0.8422.
- For E11 (rh0 0.95 for the real SOA proxies): MBTCA is single phase above RH 0.817, so --init coreshell needs a
  proxy that is phase separated at the start RH; the tie-line solve can fail where the fit is poor (RH <= 0.25).

## Session 3c (2026-12-05): gate G2 of the work plan (proxy phase separated at the start RH)
- `proxy_srh.py` (results/proxy_srh_294K.txt): separation RH at 294.15 K, AS 1:1. D-I proxy (pinonic + pinic acid
  equal mass + dimer C19H28O7 = pinic acid ester of 10-hydroxypinonic acid, f_d 0.3 and 0.5): two-phase already at
  RH 0.995, so the RH 0.95 core-shell start of E11 is possible. Pinonic 0.9945, DTAA 0.9818, pinic 0.9789,
  terpenylic 0.9596, MBTCA 0.8171.
- RH 0.95, f_d 0.3: organic-rich phase w_w 0.13, w_AS ~0; AS-rich phase w_org 0.009 (mostly pinic acid). The
  pinonic/pinic/dimer ratio in the organic-rich phase is 0.36/0.32/0.32 vs 0.35/0.35/0.30 overall (equal below RH
  0.8): the pseudo-component (fixed-ratio) approximation of E7/E8 looks good (gate G3).
- Next: pseudo-component thermodynamics for the D-I proxy (phases, activity/viscosity grid, G_ex fit at 294 K).

## Session 3d (2026-12-05): D-I proxy as a pseudo-component (E7/E8 first pass), branch di-proxy
- `soa_common.py`: SOA=DI03/DI05 = pinonic + pinic (equal mass) + dimer C19H28O7 (pinic acid ester of
  10-hydroxypinonic acid) at f_d 0.3/0.5, one pseudo-component with fixed internal ratio Y: mu_P = sum Y_k ln a_k/M_k -
  ln a_w/M_w, M_ORG number-average (217.7 / 245.9 g/mol). Pure-organic viscosities VTF with Derieux Tg (249, 262, 330 K;
  stand-in for V); viscosity sets in tables: dTg 0, -16, +16, +21 K of every organic (E14 bands). One-compound
  proxies give bitwise the same s1/s2 output as before.
- Grid for D-I: extra rows near w_AS = 0 and w_org = 0, w_org to 0.985, w_water >= 0.01. G_ex fit: degree 14,
  GEX_SMIN 4e-4, GEX_PMAX 0.985, w_w >= 0.015.
- Fix in s3_gexfit.py/sph1d.py: G_ex carries the constant 1/M_W (g(0,0) = 0 but the water ideal term is -1/M_W there).
  The polynomial has no constant; at w_AS >= 0.01 (MBTCA) sqrt(s) terms mimicked it, near w_AS = 0 they cannot and ln a_w
  was off by exactly -1. Now c0 = 1/M_W is stored in the fit (`c0`) and added in sph1d (absent in old fits -> 0).
- Gate G3 (`g3_check.py`, results/DI0x/g3_294K.*), DI03 (DI05 similar):
  RH <= 0.92: internal ratio within 0.01 of Y, <= 2 % of the organic in the AS-rich phase -> pseudo-component fine.
  RH 0.95: dy 0.03, 5 % (DI05 4 %); RH 0.97/0.99: 13 %/45 % (pinic acid partitions into the AS-rich phase): the
  approximation fails above ~0.95. Tie lines of the fit vs AIOMFAC (robust solver, small compositions in log):
  max 0.0048 for RH 0.80-0.40 (DI05 0.0035; plan's E8 criterion 0.003, mostly the 0.003-0.008 AS content of the
  organic phase), 0.011 at RH 0.2. ln a_w error <= 0.0033 for RH 0.92-0.3 (0.009 at 0.95, 0.015 at 0.2 in the AS phase).
- sigma_num (planar, rh_ref 0.75): DI03 0.0506, DI05 0.0527 (MBTCA 0.0033: far larger tie-line contrast). With
  --wet 2 the step collapses (H = 0.10); --wet 0 runs. Core-shell start at RH 0.95: shell only 5.6 % of R (X_c 0.944);
  hold 20 s: surface a_w 0.956 -> 0.950 (initial relaxation of the thin tanh shell), R drift 1.3e-3. Smoke step to
  RH 0.30 (Lienhard SOA D_W): at 30 s surface a_w 0.30 but mean 0.64, centre 0.66 (water held behind the shell,
  log fac min -5.9), mass 5e-7.
- aiomfac_py 1.3.0 gives AIOMFAC-VISC viscosities 5-28 % different from the committed MBTCA 290 K tables (phase
  compositions identical). CORRECTED 2026-12-06: this was the 1.3.0 G2020 Eq. 5 bug, not a later library change; the
  October tables equal 1.4.0 to 1e-13. The 294 K tables are now rebuilt with 1.4.0 (see Session 3h), so both
  temperatures use one version. D_W (measured) does not depend on it.
- For E11: the pseudo-component is valid up to RH ~0.92-0.95; decide between a 0.95 start (5 % organic in the core
  neglected) and 0.92. Tg from V instead of Derieux; H = 0; thin shell needs n >= 600 and cs_width <= 0.02.

## Session 3e (2026-12-05): E11 start RH = 0.92, branch e11-start
- Decision: E11 starts from the core-shell equilibrium at RH 0.92 (cases become 0.92 -> 0.30, 0.92 -> 0.50, ramp
  0.92 -> 0.30); the 0.95 start is kept as a sensitivity case for DI03 only.
- Why, against the plan's gate G3 (water mass fraction <= 0.01, organic ratio change <= 10 %, same number of phases):
  | RH   | proxy | dw_w org / aq phase | ratio change | organic in AS phase |
  | 0.95 | DI03  | 0.0032 / 0.0027     | 8.0 %        | 5.3 %               |
  | 0.95 | DI05  | 0.0029 / 0.0026     | 10.4 % fail  | 4.0 %               |
  | 0.92 | DI03  | 0.0013 / 0.0010     | 2.9 %        | 1.8 %               |
  | 0.92 | DI05  | 0.0013 / 0.0011     | 3.6 %        | 1.4 %               |
  0.92 is the highest RH where both f_d pass with margin; at 0.95 DI03 passes narrowly and DI05 fails, so the f_d
  comparison of E11/E14 would mix a model error into the f_d effect. ln a_w error at the start: 0.003 (0.92) vs 0.009.
- Gate G2 still holds: the proxy is two-phase at 0.92 too, so the start is core-shell (shell 7.9 % of R, X_c 0.921,
  vs 5.6 % at 0.95: easier on the grid).
- Test runs (n 600, --wet 0, Lienhard SOA D_W): hold 20 s at 0.92 stays put (R drift < 2e-4 vs 1.3e-3 at 0.95;
  surface a_w settles to 0.9200). Step 0.92 -> 0.30 at 30 s: DI03 R 0.818, mean a_w 0.652, centre 0.675; DI05
  R 0.821, mean 0.660, centre 0.682 (water held behind the shell as from 0.95: DI03 0.95 start mean 0.638 at 30 s).
  Mass error <= 4e-7. Compare starts by t_mean (mean a_w within 0.01), not t99 (f_w normalisation depends on rh0).
- What 0.92 gives up: the water lost between 0.95 and 0.92 (mostly from the AS-rich core, w_w 0.83 -> 0.76) is
  outside the run; a lab experiment starting at 0.95 would see it. The DI03 0.95 sensitivity run covers this.

## Session 3f (2026-12-05): Tg of V and the dimer of V, then E11 (branch v-tg)
- V = paper_1 (SOA viscosity pipeline), notebooks 13/14: Tg from the ML predictor (aiomfac_py.tgml_armeli,
  predict_tg_ml_smiles): pinonic 267.8, pinic 271.0, pinonyl-pinyl ester C19H28O7 329.7 K (Derieux stand-ins were
  249.1, 262.5, 329.5). soa_common.py now uses these for the D-I proxy (one-compound proxies keep Derieux, so MBTCA
  is unchanged). Organic mixing is G2020 in both (aquorg_viscosity calls organic_mixture_viscosity).
- The dimer SMILES is now V's: the CH2-COOH arm of pinic acid esterified (Sessions 3c-3e esterified the ring COOH;
  same formula, AIOMFAC groups differ by one CH2 <-> CH). Phase compositions change by < 5e-4, G3 unchanged
  (RH 0.92: ratio change 2.9 % / 3.6 %, f_aq 1.8 % / 1.4 %; tie-line 0.0047 / 0.0034), sigma_num 0.0507 / 0.0529.
- Viscosity (dTg 0 set): log10 eta up by 0.20 (median), at most 1.4 (organic-rich, monomer-dominated compositions).
- runs/di0*_hold09*/smoke* (Sessions 3d-3e) use the old Tg and dimer; the E11 runs (runs/e11) use the new tables.
- E10 (Price 2015 SOM): the ESI (Chem. Sci. 6, 4876, c5sc00685f1, downloaded by hand; not in the repository) gives the
  full Vignes fit (Eq. 3-6, Table S1: p -13, q 0.043, r -10.5, s 0.035, T_cutoff 230 K, A 7.4, B 650, T0 165 K; x_w by
  kappa-Koehler, kappa 0.1, M 180 g/mol, rho 1.2 g/cm3). wdiff.price2015 reproduces the "parameterisation" column of
  Table S2 (26 points, 243-280 K) within 0.07 log10. New column som_price15 in dw_aw_*.csv (som_price, the x100
  bracket, kept for the follow-up 1 runs). At 294 K it is 1.2x the x100 bracket at a_w 0, but 0.02-0.05x at
  a_w 0.6-0.8: the upper bound lies 100x above Lienhard SOA only when dry and ~2x above it for a_w >= 0.7. 294 K is
  an extrapolation of the fit (data to 280 K).
- Solver: with the V Tg the step 0.92 -> 0.30 collapsed at t ~ 1.6 ms (Newton 2-cycle at the surface node). Cause:
  Thermo.gex floors w_AS by max(s, 1e-4), so dG_ex/ds = 0 at the dried surface (w_AS ~ 5e-5). New option
  --s_floor smooth (0.5 (s + sqrt(s^2 + 4e-8))); default hard, so earlier runs are unchanged. The 30 s step test then
  runs with no rejected steps (R 0.818, mean a_w 0.654 at 30 s).
- E11: run_e11.sh (23 runs: cases a/b/c6/c60/c600 x f_d x D_W (soa_lienhard, som_price15), 0.95 start sensitivity,
  n 1200 grid check; --s_floor smooth), e11_summary.py -> results/E11/summary.csv, figures/E11_*.png.

## Session 3g (2026-12-05): E11 results (runs/e11, results/E11/summary.csv, figures/E11_*.png)
10 um, 294.15 K, core-shell start at RH 0.92, H = 0, V Tg, G2020, three-mobility, --s_floor smooth. t_mean = mean a_w
within 0.01 of RH (main measure); t99 from f_w with the run's own end radius (same rh0 only).
  t_mean (s)          Lienhard SOA (lower D_W)   Price 2015 SOM (upper D_W)
  step 0.92 -> 0.30   4953 (f_d 0.3) / 5557 (0.5)   161 / 174
  step 0.92 -> 0.50    728 / 787                     91 / 99
  ramp 6 s -> 0.30    4954 / 5556 (= step)          161 / 175
  ramp 60 s           4974 / 5583                    193 / 207
  ramp 600 s          5403 / 5833                    662 / 688   (ramp-limited: equilibrium ~60-90 s after the ramp)
  start 0.95 -> 0.30  4085 (f_d 0.3)                 129
  t99, step to 0.30:  3072 / 3433                    116 / 128
- The D_W bracket dominates: x30 in t_mean. f_d 0.3 -> 0.5 adds 8 % (Price) to 12 % (Lienhard) although the lowest
  organic mobility drops by 10x (log fac min -7.2 -> -8.1): the water flux through the shell follows D_W(a_w), which does
  not depend on f_d (the circularity of E14, review item 3).
- Water trapping: the surface a_w reaches RH + 0.01 within ~1 s in every step run; the mean lags by 2-4 decades.
  Excess mean water mass fraction at 100 s: 0.15 (Lienhard) vs 0.02 (Price); at 1000 s 0.05 vs 0.002.
- Structure: one core-shell interface throughout (AS-rich core, organic shell, layers 1); the core shrinks
  (r/R0 0.92 -> 0.63 by 1000 s); the a_w gradient sits entirely in the shell, the core is uniform (E11_profiles.png).
  No secondary phase separation in the core (unlike MBTCA). The a_w spike at the core-shell interface is the
  Cahn-Hilliard gradient term (interface artefact, width ~kappa).
- Start 0.95 is faster only because R0 = 10 um is the WET start radius: less dry mass, end radius 0.675 vs 0.750, and
  (0.675/0.750)^2 = 0.81 matches the 0.82 (Lienhard) and 0.80 (Price) ratios of t_mean. Compare starts at equal dry
  size if needed.
- Checks: mass error <= 6.5e-7 (<= 1e-6); dtmax 8 vs 2 (runs/e11/tend5000, up to 5000 s) R and mean a_w within 2e-4;
  grid n 600 -> 1200: t_mean 4953 -> 4951 s, t99 3072 -> 3149 s (+2.5 %, above the 1 % criterion) but with a common end
  radius both give 3149 s: the grids differ in the END state (finer grid holds less interfacial water, R_end lower by
  1.7e-4), not in the drying path. R_end/R_eq(AIOMFAC) - 1 = 0.43-0.49 % in every run: the model's own equilibrium (fit
  tie-line error ~0.005); R changes < 2e-5 over the last 3000 s (n 600).
- The mean a_w of a finished run is 0.302, not 0.300 (interfacial regions); t_mean uses tol 0.01, unaffected.

## Session 3h (2026-12-06): E12, viscosity of the organic-rich phase against V; D-I tables rebuilt with 1.4.0 (branch e12)
- `e12_compare.py` (T_K=294.15; reads paper_1/notebooks/oligomer_surrogate_results.json, ambient_oligomer_results.json
  and gervasi_supp.zip; `E12_RUNS` picks the E11 run folder, default runs/e11). Output results/E12/e12_levels.csv,
  e12_summary.json, figures/E12_viscosity.png (aiomfac_py 1.4.0, tables rebuilt, E12_RUNS=runs/e11_v140). The `_v130`
  files are the first pass: installed 1.3.0 and the old tables (kept as the record of the version offset).
- Implementation check passes: V's method (salt-free organic-rich branch from dry, organic_mixture_viscosity G2020,
  ML Tg, C19H28O7) re-run here with 1.4.0 reproduces V's stored curve at 294.0 K to < 1e-4 log10.
- Version mismatch found and fixed: the INSTALLED aiomfac_py is 1.3.0, which still has the G2020 Eq. 5 bug fixed in
  1.3.1 (commit 6847643; V ran from the fixed code). The D-I tables were built with it. Rebuilt with 1.4.0 (`git archive
  v1.4.0` of the local aiomfac-python clone, used through PYTHONPATH; the installed package is unchanged):
  `T_K=294.15 PYTHONPATH=<v1.4.0>/src SOA=DI0x python3 s1_phases.py && ... s2_tables.py` (s2 now stores `aiomfac_py`
  in tables_294K.npz). Activities, mu_P, mu_S, g identical to 2e-13, so gex_fit, g3, sigma_num are unchanged and were
  not rebuilt. The viscosity grid rises by +0.18 (DI03) / +0.22 (DI05) log10 median, at most 0.34 / 0.40; m3a
  organic-rich phase by at most 0.17 / 0.20 (largest at high RH), 0.05-0.07 at RH 0.2-0.4.
- E11 recheck (runs/e11_v140: step a, both f_d, both D_W, rebuilt tables): interpolated t_mean -0.04 to -0.30 %, t99 at a
  common end radius +0.01 to +0.10 %, R_end within 6e-5. E11's numbers stand; the other runs in runs/e11 were made with
  the 1.3.0 tables and are not redone.
- Note on t_mean in e11_summary.py: it is the first SNAPSHOT after the last excursion beyond RH +- 0.01 (no
  interpolation), so it moves in snapshot steps: e.g. DI03 Price 161.4 -> 156.1 s (-3.3 %) between the two table
  versions is a straddle of one snapshot; interpolated, 155.9 -> 155.8 s. The interpolated values are 2-3 % below the
  reported ones for the Lienhard runs (4856 vs 4953 s), i.e. the snapshot spacing (nsnap 240, log) is ~2 % there.
- Decomposition at RH 0.2-0.4 (log10 eta, D-I minus V, all 1.4.0): 294.15 vs 294.0 K -0.015 to -0.019; AS in the
  organic-rich phase (AIOMFAC LLE, w_AS 0.005-0.011, aquorg/aquelec mixed as the table) -0.15 to -0.35; table
  interpolation at the LLE composition -0.04 to +0.03. LLE organic-rich phase minus V: -0.17 to -0.37. Water contents
  agree (0.027 vs 0.027 at RH 0.30): the AS effect is the aquorg rule, not water uptake. So V's "organic-rich liquid
  approximated as salt-free" (Table 8 ambient offsets) is 0.15-0.35 log10 too high where that phase holds ~1 % AS.
- What the drying model uses: shell nodes (w_P > 0.9) of E11 step a (e11_v140), all snapshots, a_w 0.2-0.4: median
  -0.07 (DI03), -0.10 (DI05) vs V (5-95 %: -0.19 to -0.05 / -0.16 to -0.08). Final states: RH 0.30 5.11 / 6.10
  (V 5.20 / 6.21), RH 0.50 3.46 / 4.20 (V 3.56 / 4.29; step b composition from runs/e11). The model sits between
  salt-free and AIOMFAC LLE because the G_ex fit tie line puts less AS in the shell (w_AS 0.0033 vs 0.0079 at RH 0.30,
  the known tie-line error ~0.005).
- Context: all of this is small against V's own chamber MAE (1.35-1.64 at f_d 0.3-0.5), the chamber data above every
  curve at RH 0.25-0.55 (V), and the Tg shifts of E14 (+-16 K ~ 1-2 log10). V's ambient result: the f_d that matches
  the site median at its median RH is 0.31 (Seoul, RH 0.34), 0.42 (Beijing, 0.32), 0.56 (Ansan, 0.30); the D-I
  bracket 0.3-0.5 spans Seoul and Beijing.
- 2026-12-06: aiomfac_py 1.4.0 INSTALLED in /opt/miniconda3 (`pip install --no-deps --no-build-isolation` of `git archive
  v1.4.0`, tag b0603fd of the local aiomfac-python clone; replaces 1.3.0). No PYTHONPATH needed any more. Check:
  e12_compare.py with the installed package reproduces results/E12/e12_levels.csv exactly (max diff 0).
- MBTCA tables rebuilt with the installed 1.4.0 (2026-12-06; `T_K=290.15|294.15 SOA=MBTCA python3 s1_phases.py &&
  ... s2_tables.py`; old files in the scratchpad backup). 290 K: identical to the October tables (activities 2e-13,
  log10 eta 0) -- the October library predates the 1.3.0 bug. 294 K: activities, phase compositions identical (gex_fit
  kept); log10 eta grid +0.067 median, up to +0.20; m3a phases up to +0.06 (org aquorg) / +0.15 (org aquelec).
  290 -> 294 K viscosity drop with one version: median 0.10 log10 (x1.01-4.3 over the grid).
- The only runs on the 294 K MBTCA tables, run_temp.sh's soa294_* (4 runs), re-run: t90 +6.6 to +10.4 %, t99 +3.8 to
  +6.9 %, t_mean within 0.3 %, R_end within 3e-5; late decay tau (scaling.csv) mbtca 15.1 -> 18.2 s, m5as 8.67 ->
  8.61 s. analyze.py re-run (summary.csv, scaling.csv, fig10_temperature.png). Note for reruns: run multi-argument
  shell variables under bash (zsh does not word-split $B; the first attempt failed with 'unrecognized arguments').

## Session 3i (2026-12-07): E14, viscosity error of V propagated into the drying (branch e14)
- Setup: E11 case a (step RH 0.92 -> 0.30, 10 um, 294.15 K, core-shell start, three-mobility, H 0, --s_floor smooth),
  f_d 0.3/0.5 x D_W Lienhard/Price, viscosity set of the table: Tg of every organic -16/+16 K (V random-split OOF),
  -21/+21 K (cluster split), and Tg of V with the mole-fraction organic mixing rule instead of G2020. s2_tables.py now
  has 6 D-I viscosity sets (eta_idx 0-3 unchanged bitwise, 4 = Tg -21 K, 5 = mole fraction; `eta_mixing` stored);
  activities unchanged. At the RH 0.30 organic-rich phase: log10 eta -1.6/+2.1 (+-16 K), -2.0/+3.0 (+-21 K), +0.3/+0.5
  (mole fraction). Reference = E11 runs. run_e14.sh (runs/e14), e14_summary.py -> results/E14/{summary,table}.csv,
  figures/E14_sensitivity.png.
- Outputs: t_mean (now interpolated at the last crossing), t99, tau_org = d^2/(4 pi^2 D_org) at the end state
  (d = end diameter, D_org = D_ref * fac = the model's own Stokes-Einstein mobility, harmonic mean over the particle;
  shell-only value tau_org_shell), layers.
- Result (ratio to the reference of the same f_d, D_W and grid):
    t_mean x0.95-1.04 (Lienhard x0.95 at -21 K .. x1.04 at +16 K; Price x0.99-1.02); t99 x0.95-1.07
    tau_org x0.008 (-21 K), x0.02-0.03 (-16 K), x98-156 (+16 K), x615-764 (+21 K, Price), x1.9-2.5 (mole fraction):
    tau_org follows the shell viscosity with slope ~1 (figure). Reference tau_org 1.2e5 s (f_d 0.3) / 1.2e6 s (0.5);
    range over the sets 1.0e3 s .. 8.6e8 s. f_d 0.3 -> 0.5 inside every set: t_mean x1.08-1.13, tau_org x7.8-12.4.
    Layers: 1 in every run (no secondary separation).
  So the plan's statement holds: the water trapping time is robust (<= 5 %) to V's whole viscosity error, the organic
  mixing time is not (4-5 decades). Circularity (review item 3): D_W(a_w) is measured and does not depend on Tg/f_d, so
  the robustness of t_mean is partly built in; what E14 adds is that the organic shell's mobility does not feed back
  on the water path even at 10^-10 relative mobility.
- Numerics: at grade 10 the Price runs at +16/+21 K and with mole-fraction mixing, and both Lienhard +21 K runs,
  collapsed early (0.1-11 s). SPH_DEBUG=1 (new, diagnostics only) shows Newton converges but the surface w_AS goes below
  -0.02: an odd-even oscillation of w_AS and w_W over the last 3-4 nodes of the dry skin (~0.003 R thick, 7 nodes at
  grade 10). With a nearly immobile organic (fac < 1e-9) the AS equation is pure advection by the shrinking coordinate
  (Galerkin, no upwinding) and nothing damps it. A mobility floor does not help (fac_min 1e-11, 1e-10, 1e-9 collapse at
  the same time; a floor above the reference's 1e-7.2 would change the physics); grade 30 still fails; grade 100
  (35 nodes in the skin, surface spacing 0.8 nm at 10 um) runs all Price cases. The Price reference at grade 100:
  t_mean +0.7/+1.3 %, t99 +3.0/-4.6 %, tau_org +12/+14 % vs grade 10; ratios are taken within one grade. Grade-100
  runs have mass error 2.9e-6 (plan 1e-6; the reference at grade 100 too, so it is the grading, not the viscosity).
- Not resolved: Lienhard +21 K collapses even at grade 100 (0.02 s): with the slow dry D_W the skin forms at once and
  is thinner than the grid; the +16 K runs give the trend. A positivity-preserving (upwinded) AS transport in sph1d
  would be the fix if needed.

## Session 3j (2026-12-07): E15, MBTCA control with E11's settings (branch e15)
- Setup: run_e15.sh, MBTCA tables of 294.15 K (aiomfac_py 1.4.0), 10 um wet start radius, three-mobility, measured
  D_W (soa_lienhard / som_price15), H 0, --s_floor smooth, step to RH 0.30, grade 10, n 600 (as E11). MBTCA separates
  only below RH 0.817, so E11's core-shell start at 0.92 does not exist: two starts, a92 (single phase at RH 0.92, E11's
  start RH and radius) and cs80 (equilibrium core-shell at RH 0.80, E11's start structure). Diagnostic _mob-3:
  --eta_ref x 1e-3 (organic and AS mobility 1000x lower, D_W unchanged), i.e. MBTCA thermodynamics with a D-I-like
  organic mobility (log10 fac min -7.2 vs -4.3). e15_summary.py -> results/E15/summary.csv, figures/E15_mbtca_control.png.
  All 8 runs finished at grade 10 (wall 14-38 min).
- t_mean (s; dry-size scaled to DI03's end radius with t ~ R^2 in brackets; ratio to DI03 case a):
                        Lienhard SOA                Price 2015 SOM
  D-I f_d 0.3 (E11)     4856                         156
  D-I f_d 0.5 (E11)     5381 (x1.11)                 171 (x1.10)
  MBTCA a92              418 [475] x0.098             41 [46] x0.30
  MBTCA cs80             670 [533] x0.11              63 [50] x0.32
  MBTCA a92 mob-3       1633 [1843] x0.38             51 [58] x0.37
  MBTCA cs80 mob-3      2523 [2002] x0.41             89 [71] x0.45
- With the same D_W(a_w) the MBTCA particle traps water 3-10x shorter than the D-I proxy. Two causes:
  1. Thermodynamics (x0.4 with D-I-like mobility, both D_W): the D-I organic phase holds much less water at the same
     a_w (organic-water binary w_water 0.025 / 0.115 at a_w 0.3 / 0.9 vs MBTCA 0.065 / 0.385). The water mobility is
     D_W(a_w) x w_W, so the D-I shell is less permeable at equal D_W.
  2. Organic mobility (another x0.26 with Lienhard, x0.8 with Price): MBTCA's organic factor (~1e-4) is comparable to
     the dry D_W/D_ref (Lienhard ~1e-4), so the organic no longer stays put; with Price D_W is 10-100x higher and the
     organic mobility matters little. This bounds E14's robustness: t_mean is insensitive to eta only while
     D_org << D_W (D-I: 1e-7 vs 1e-4; E14's -21 K reaches 1e-5.1 and already gives x0.95-0.97 with Lienhard, x1.00 with
     Price). For a much less viscous proxy it is not.
- The D_W bracket still dominates but less: Lienhard/Price x10 (MBTCA) vs x31 (D-I).
- Structure: MBTCA ends with 2 organic-rich layers (organic centre, AS layer, organic shell; secondary LLPS in the
  core, as in session 3), D-I with 1. The a92 start passes through 4-5 layers that coarsen within 100-600 s. With the
  organic mobility 1000x lower the layers stop coarsening (6-9 left at the end): the layer count is set by the organic
  mobility, the water time much less.
- tau_org (end state): MBTCA 240-290 s vs D-I 1.2e5 s (x0.002; shell log10 eta 1.7 vs 5.0).
- Checks: mass error 1.4-1.7e-6 in the four mobile MBTCA runs (plan 1e-6; layers merging), <= 1.1e-6 elsewhere.
  The Price a92 mean a_w shows a small wiggle near RH + 0.002 (layer merging), well below the 0.01 threshold.
- For D-I: one paragraph, "the water trapping time depends on the proxy through the water solubility of the organic
  phase (x2.5) and, once D_org approaches D_W, through the organic mobility; the D-I result (insensitive to eta) holds
  for D_org << D_W", supplementary figure E15_mbtca_control.png.

## Session 3k (2026-12-07): E13, tau ~ R^2/(pi^2 D_bar) with a water-based D_bar (branch e13)
- Setup: run_e13.sh, E11's settings (294.15 K, three-mobility, measured D_W, step to RH 0.30, grade 10) at wet start
  radius 20 and 30 um with the physical interface width fixed: kP = 2e-4 (10/R)^2, kS = 2e-3 (10/R)^2, n = 60 R,
  tend_s x (R/10)^2 (sph1d is nondimensional, dtmax in t0 = R0^2/D_ref scales by itself). Cases: D-I f_d 0.3 / 0.5
  (core-shell 0.92) and MBTCA (core-shell 0.80), x Lienhard / Price D_W. 10 um = runs/e11 and runs/e15 (cs80).
  D-I f_d 0.5 with Price collapsed at grade 10 for 20 / 30 um (dry-skin oscillation, as E14): that series is taken at
  grade 100 throughout (runs/e13/*_g100, 10 um = runs/e14/e14_di05_price_e0_g100); the collapsed runs are kept.
  e13_summary.py -> results/E13/scaling.csv, figures/E13_scaling.png.
- Measures: tau_fw (e-folding of f_w on 0.005-0.1), tau_aw (mean a_w excess on 0.01-0.1), t_mean (E11's measure).
  D_bar = length-weighted harmonic mean of D_W(a_w) over the radius in the snapshot nearest f_w = 0.05;
  c = tau / (R^2 / (pi^2 D_bar)). Also c_fw_end (D_W at RH) and c_perm (D_perm = harmonic mean of
  K = D_W w_W (1 - w_W)^2 / a_w divided by the capacity d(mean w_W)/d(mean a_w)).
- Size scaling holds: exponent of tau_fw vs R0 1.99-2.04, tau_aw 1.96-2.02, t_mean 1.95-2.02 for all six series;
  c per series constant to +-3 % over 10-30 um (di03 Lienhard 6.48 / 6.84 / 6.94 is the largest trend, +7 %).
- c_fw (10 / 20 / 30 um):  D-I 0.3 Lienhard 6.5-6.9, Price 4.3; D-I 0.5 Lienhard 7.3-7.4, Price 4.5;
  MBTCA Lienhard 0.77-0.79, Price 1.75-1.77. All c far above the plan's 0.1-0.2 (that value came from the organic
  D_bar of session 1, which no longer applies with the water mobility).
- Plan criterion (c constant within +-30 % across cases) fails: c_fw max/min 9.7, c_aw 13, c_fw_end 8.2, c_perm 5.8.
  Within the D-I proxy alone it is met (c_fw 4.3-7.4, x1.7; c_fw_end 2.6-3.8, x1.4; c_perm 1.5-2.3, x1.5); MBTCA
  breaks it in both directions (Lienhard 9x lower, Price 2.5x lower than D-I). Cause as E15: D_W(a_w) alone does not
  set tau; the water solubility of the organic phase and the organic mobility (MBTCA's ~ D_W) enter, and the
  permeability-based D_perm removes only part of it.
- MBTCA layer count grows with size at fixed interface width (2 / 3 / 3-4 at 10 / 20 / 30 um); D-I stays at 1.
  The water times are not affected (exponent 2.0).
- Checks: mass error <= 7.3e-7 at 20 / 30 um (2.9e-6 in E14's grade-100 10 um reference); wall 14 min - 3.5 h.
- For the paper: use tau ~ R^2 (exponent 2.0 +- 0.05 for 10-30 um) as a main result, and give c per proxy and D_W bound
  (D-I: tau_fw = (4.3-7.4) R^2 / (pi^2 D_bar), D_bar the harmonic mean of D_W at f_w 0.05), not as a universal
  constant.

## Next steps (open)
- [x] kappa_P x0.5, x2 sensitivity of L and t99 (interface width) — session 2
- [x] eta_ref convention: D*eta fixed (eta_ref 0.0086 Pa s) adopted 2026-10-20. Use `--eta_ref 0.008603994797084933`
  for any new run with eta_idx > 0. Only the eta0 runs change (`*_er`); all eta_idx 0 runs already have it.
  The own-eta_ref runs (soa_rh0.30_xi1_e1..3, and the kappa runs e3_fine*) are kept for comparison (fig6); kappa
  comparisons at eta0 1e16 are relative, so they stand.
- [ ] layer count: needs a physical interface width (kappa from sigma ~ mN/m) or report only the coarse structure
- [x] three-mobility model — session 2 (fast mode; xi_w is the dominant uncertainty)
- [x] constrain xi_w and D_W(a_w) from measured water diffusion — session 2 (`--dw_model`)
- [ ] Price 2015 ESI Table S2 (blocked for scripts; download by hand) to replace the x100 SOM bracket
- [x] redo the tau ~ R^2/(pi^2 D_bar) scaling with a water-based D_bar — session 3k (E13: tau ~ R^2 holds, c proxy-specific)
- [ ] DTAA, terpenylic acid proxies (O:C dependence)
- [x] size dependence R0 = 1, 3, 30 um — session 2 (tau ~ R^2 for 10-30 um; 1-3 um need a thinner interface)
- [ ] ramp time scan 6, 20, 60, 200 s (layer-count transition; input for follow-up #4)
- [ ] multicomponent alpha-pinene SOA via the NN surrogate (Yoo 2026b)
- [ ] 3D axisymmetric with flow (follow-up #3) to test whether the 7 layers survive capillary flow

## Prompt for the new session
"Clone SeoulTechPSE/aiomfac-dynamics (read HANDOFF.md and README.md first). Attached are m3f_bundle.zip
(paper6 data; unzip into the repository root) and the exported doc. Unzip, install the environment in HANDOFF.md, check that
`python3 analyze.py` reproduces figures/summary.csv, then continue with the next step: <the item you choose>."
