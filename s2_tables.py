"""Exchange chemical potentials (M3e convention), mixing Gibbs energy and AIOMFAC-VISC viscosity of water + SOA proxy
+ AS on a mass-fraction grid down to w_water = 0.03 (needed for drying to RH ~0.2).
  mu_P = ln a_P / M_P - ln a_w / M_w,  mu_S = (2 ln a_NH4 + ln a_SO4)/M_AS - ln a_w / M_w   (per kg, RT units)
  log10 eta = x_org log10 eta_aquorg + (1 - x_org) log10 eta_aquelec  (as m3f_visc_table.py), for several eta0.
Output: results/<NAME>/tables_<TAG>.npz (TAG = 290K for T_K 290.15, the default)"""
import warnings, time; warnings.filterwarnings("ignore")
import numpy as np
from aiomfac_py.phase_equilibrium import ExplicitLiquidModel
import aiomfac_py
from aiomfac_py.viscosity import aquelec_viscosity, aquorg_viscosity
from soa_common import *
lm = ExplicitLiquidModel(ORGS, ["NH4+", "SO4--"]); lm.set_conditions(T, np.log(0.9))
iW, iN, iS = (lm.names.index(k) for k in ("Water", "NH4+", "SO4--"))
iPs = [lm.names.index(o.name) for o in ORGS]; iP = iPs[0]
G = 193
# D-I proxies: the organic-rich phase holds 2-13 % water and almost no AS, so the grid goes to w_org 0.985 and
# w_water 0.01 (MBTCA: 0.96 and 0.03, unchanged)
WMIN_T = 0.03 if NORG == 1 else 0.01
if NORG == 1:
    wp = np.linspace(1e-6, 0.96, G); ws = np.linspace(1e-6, 0.96, G)
else:   # extra rows near w_AS = 0 (organic-rich phase: w_AS 5e-4-1e-2) and w_org = 0 (AS-rich phase: w_org < 1e-3)
    wp = np.r_[1e-6, 1e-4, 5e-4, 1e-3, 2.5e-3, np.linspace(0.005, 0.985, G - 5)]
    ws = np.r_[1e-6, 5e-4, 1e-3, 2e-3, 3e-3, np.linspace(0.004, 0.96, G - 5)]
P, S = np.meshgrid(wp, ws, indexing="ij"); Wt = 1 - P - S
ok = Wt >= WMIN_T
# viscosity sets: one compound: eta0 = VTF value, 1e12, 1e14, 1e16 Pa s; D-I proxy: Tg of every compound shifted by
# 0, -16, +16, +21, -21 K (the V error bands of E14: +-16 random-split OOF, +-21 cluster split; indices 0-3 as before),
# and index 5: dTg 0 with the mole-fraction organic mixing rule instead of G2020 (E14)
ETAS = ([eta_dict(eta0=e) for e in (ETA0, 1e12, 1e14, 1e16)] if NORG == 1
        else [eta_dict(dTg=d) for d in (0.0, -16.0, 16.0, 21.0, -21.0, 0.0)])
ETA0S = [ETA0, 1e12, 1e14, 1e16] if NORG == 1 else [0.0, -16.0, 16.0, 21.0, -21.0, 0.0]
MIXS = ["g2020"] * 4 if NORG == 1 else ["g2020"] * 5 + ["mole_fraction"]
EP, ES, AW, GG = (np.full(P.shape, np.nan) for _ in range(4)); L10 = np.full((len(ETA0S),) + P.shape, np.nan)
t0 = time.time()
for a, b in zip(*np.nonzero(ok)):
    n = np.zeros(lm.N); n[iW] = Wt[a, b] / MW; n[iN] = 2 * S[a, b] / M_AS; n[iS] = S[a, b] / M_AS
    if NORG == 1:
        n[iP] = P[a, b] / M_ORG
    else:
        for k_, i_ in enumerate(iPs):
            n[i_] = P[a, b] * Y[k_] / M_K[k_]
    la = lm.ln_a(n, T) - lm._c
    AW[a, b] = la[iW]
    if NORG == 1:
        EP[a, b] = la[iP] / M_ORG - la[iW] / MW
        GG[a, b] = n[iW] * la[iW] + n[iP] * la[iP] + n[iN] * la[iN] + n[iS] * la[iS]
    else:       # fixed-ratio pseudo-component: derivative of g along Y
        EP[a, b] = sum(Y[k_] * la[i_] / M_K[k_] for k_, i_ in enumerate(iPs)) - la[iW] / MW
        GG[a, b] = n[iW] * la[iW] + sum(n[i_] * la[i_] for i_ in iPs) + n[iN] * la[iN] + n[iS] * la[iS]
    ES[a, b] = (2 * la[iN] + la[iS]) / M_AS - la[iW] / MW
print(f"activities {time.time()-t0:.0f}s", flush=True)
step = 2
for a in range(0, G, step):
    for b in range(0, G, step):
        if not ok[a, b]: continue
        w = [Wt[a, b], P[a, b], S[a, b]]
        r = MODEL.evaluate(w if NORG == 1 else mass_fracs(*w), T, basis="mass")
        nP, nI = w[1] / M_ORG, 3 * w[2] / M_AS; xo = nP / (nP + nI)
        for k, ed in enumerate(ETAS):
            eo = aquorg_viscosity(MODEL, r, T, ed, mixing=MIXS[k]).eta_pas
            ee = aquelec_viscosity(MODEL, r, T, ed, mixing=MIXS[k]).eta_pas
            L10[k, a, b] = xo * np.log10(eo) + (1 - xo) * np.log10(ee)
    if a % 20 == 0: print(f"visc row {a} ({time.time()-t0:.0f}s)", flush=True)
np.savez(f"{OUT}/tables_{TAG}.npz", wp=wp, ws=ws, mu_P=EP, mu_S=ES, lnaw=AW, g=GG,
         visc_wp=wp[::step], visc_ws=ws[::step], log10eta=L10[:, ::step, ::step], eta0=np.array(ETA0S), eta_mixing=np.array(MIXS),
         M_PEG=M_ORG, M_AS=M_AS, MW=MW, name=NAME, Tg=TGS, T=T, Y=Y, wmin_water=WMIN_T,
         eta_sets="eta0 (Pa s)" if NORG == 1 else "dTg (K) of every organic", aiomfac_py=aiomfac_py.__version__)
print("done", np.isfinite(EP[ok]).all(), np.nanmin(L10), np.nanmax(L10))
