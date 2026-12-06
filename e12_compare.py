"""E12 of the work plan: viscosity of the organic-rich phase of the D-I proxy (E11) against V (paper_1, Table 8, Fig. 7).

Levels, each at RH (= a_w) 0.10-0.60, for f_d 0.3 (DI03) and 0.5 (DI05), C19H28O7 dimer, ML Tg, G2020:
  V      V's stored curve (paper_1/notebooks/oligomer_surrogate_results.json, 294.0 K, salt-free organic + water)
  R0     V's method re-run here (salt-free branch from dry, organic_mixture_viscosity), 294.0 K: implementation check
  R1     the same at 294.15 K (the E11 temperature)
  LLE    AIOMFAC LLE organic-rich phase with AS (m3a table, free internal ratio), mixed as the model's table:
         x_org log10 eta_aquorg + (1 - x_org) log10 eta_aquelec, x_org = organic / (organic + ions) moles
  SIM    what the drying model uses: the viscosity table (pseudo-component) at the shell nodes of the E11 runs,
         (a) the final state of the steps to RH 0.30 and 0.50 and (b) every shell node of every snapshot of step a
Context: the nine alpha-pinene SOA chamber data sets V compares with (Gervasi et al. 2020 supplement, as V Fig. 7),
the 1 h mixing line of a 200 nm particle, and V's ambient result as the dimer fraction that matches each site's median
measured viscosity at its median RH (V nb14; measured values are not public and are not used here).
Output: results/E12/e12_levels.csv, results/E12/e12_summary.json, figures/E12_viscosity.png"""
import os, json, math, re, zipfile, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.interpolate import RegularGridInterpolator
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from aiomfac_py import ActivityModel, Component
from aiomfac_py.s2as import smiles_to_components
from aiomfac_py.tgml_armeli import predict_tg_ml_smiles
import aiomfac_py
from aiomfac_py.viscosity import organic_mixture_viscosity, pure_organic_viscosity_vtf, aquorg_viscosity, aquelec_viscosity
import inspect
VER = aiomfac_py.__version__
KW = {"mixing": "g2020"} if "mixing" in inspect.signature(organic_mixture_viscosity).parameters else {}

HERE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.join(HERE, "..", "..", "paper_1", "notebooks")
RUNS = os.environ.get("E12_RUNS", os.path.join("runs", "e11"))   # E11 runs read for the SIM level
SUF = os.environ.get("E12_SUFFIX", "")    # e.g. _v130 for a run with the installed aiomfac_py 1.3.0
OUT = os.path.join(HERE, "results", "E12"); os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(HERE, "figures", f"E12_viscosity{SUF}.png")
V = json.load(open(os.path.join(P1, "oligomer_surrogate_results.json")))
VA = json.load(open(os.path.join(P1, "ambient_oligomer_results.json")))
RHV = np.array(V["rh_grid"])
DIMER = "pinonyl-pinyl ester"
SMI = {"pinonic": "CC(=O)C1CC(CC(=O)O)C1(C)C", "pinic": "CC1(C)C(CC(=O)O)CC1C(=O)O",
       "dimer": "CC1(C)C(CC1C(=O)O)CC(=O)OCC(=O)C1CC(CC(=O)O)C1(C)C"}
TG = {k: predict_tg_ml_smiles(s).tg_K for k, s in SMI.items()}
r = smiles_to_components(list(SMI.values()), water_as_component1=True)
assert not r.removed and all(n == 0 for n in r.n_unmatched_atoms)
MODEL = ActivityModel([Component(1, "Water", ((16, 1),))] +
                      [Component(k + 2, nm, c.subgroups) for k, (nm, c) in enumerate(zip(SMI, r.components[1:]))])
AS = Component(5, "AS", ((204, 2), (261, 1)))
MODEL_AS = ActivityModel(list(MODEL.mixture.components) + [AS])
W_PATH = np.concatenate([np.geomspace(1e-5, 0.05, 120), np.linspace(0.05, 0.9995, 400)[1:]])
CASES = {"DI03": 0.3, "DI05": 0.5}
RHS = np.round(np.arange(0.20, 0.601, 0.05), 2)   # the m3a phase table goes down to RH 0.20


def mvec(w, f_d):
    return np.concatenate([[w], (1 - w) * np.array([(1 - f_d) / 2, (1 - f_d) / 2, f_d])])


def aw_of(w, f_d, T):
    return float(MODEL.evaluate(mvec(w, f_d), T, basis="mass").activity[0])


def saltfree(f_d, T):
    """V's method: water content of the organic-rich branch (first crossing from dry) and log10 eta (G2020)"""
    a = np.array([aw_of(w, f_d, T) for w in W_PATH])
    e0 = {2 + i: pure_organic_viscosity_vtf(T, TG[k]) for i, k in enumerate(SMI)}
    out = {}
    for rh in RHS:
        k = np.where(a >= rh)[0][0]
        w = brentq(lambda w: aw_of(w, f_d, T) - rh, W_PATH[k - 1], W_PATH[k], xtol=1e-10)
        x = MODEL.evaluate(mvec(w, f_d), T, basis="mass").x
        out[rh] = (w, math.log10(organic_mixture_viscosity(MODEL, np.asarray(x), T, e0, **KW).eta_pas))
    return out


def table_interp(P):
    VT = np.load(os.path.join(HERE, "results", P, "tables_294K.npz"))
    L10 = np.array(VT["log10eta"][0], float); L10 = np.where(np.isfinite(L10), L10, np.nanmax(L10))
    I = RegularGridInterpolator((VT["visc_wp"], VT["visc_ws"]), L10, bounds_error=False, fill_value=None)
    gp, gs = VT["visc_wp"], VT["visc_ws"]
    return lambda p, s: I(np.c_[np.clip(p, gp[0], gp[-1]), np.clip(s, gs[0], gs[-1])]), float(VT["M_PEG"]), float(VT["M_AS"])


def shell(run, interp, snap=-1, wmin=0.9):   # organic shell nodes only (interfacial nodes excluded)
    f = os.path.join(HERE, RUNS, run + ".npz")
    if not os.path.exists(f):     # e.g. step b, not rerun: its final composition does not depend on the viscosity table
        f = os.path.join(HERE, "runs", "e11", run + ".npz")
    d = np.load(f, allow_pickle=True)
    idx = range(len(d["t"])) if snap is None else [snap]
    aw, l10 = [], []
    for i in idx:
        m = d["wP"][i] > wmin
        aw.append(d["aw"][i][m]); l10.append(interp(d["wP"][i][m], d["wS"][i][m]))
    return np.concatenate(aw), np.concatenate(l10)


rows, summ, clouds = [], {}, {}
for P, f_d in CASES.items():
    vcur = np.array(V["curves"][f"{DIMER}|tg_ml|g2020|{f_d}"]["294.0"], float)
    R0, R1 = saltfree(f_d, 294.0), saltfree(f_d, 294.15)
    m3 = pd.read_csv(os.path.join(HERE, "results", P, "m3a_peg_as_294K.csv")); m3.index = m3.RH.round(2)
    interp, MP, MAS = table_interp(P)
    for rh in RHS:
        q = m3.loc[rh]
        nP, nI = q.org_w_PEG / MP, 3 * q.org_w_AS / MAS; xo = nP / (nP + nI)
        lle = xo * math.log10(q.org_eta_aquorg) + (1 - xo) * math.log10(q.org_eta_aquelec)
        e0 = {2 + i: pure_organic_viscosity_vtf(294.15, TG[k]) for i, k in enumerate(SMI)}
        rr = MODEL_AS.evaluate([q.org_w_water, *(q.org_w_PEG * np.array([q.org_y_pinonic, q.org_y_pinic, q.org_y_dimer])),
                                q.org_w_AS], 294.15, basis="mass")
        lle_re = xo * math.log10(aquorg_viscosity(MODEL_AS, rr, 294.15, e0).eta_pas) + \
            (1 - xo) * math.log10(aquelec_viscosity(MODEL_AS, rr, 294.15, e0).eta_pas)
        tab = float(interp(np.array([q.org_w_PEG]), np.array([q.org_w_AS]))[0])
        rows.append(dict(case=P, f_d=f_d, RH=rh, V=float(np.interp(rh, RHV, vcur)), R0=R0[rh][1], R1=R1[rh][1],
                         w_water_saltfree=R1[rh][0], LLE=lle, LLE_recalc=lle_re, LLE_aquorg=math.log10(q.org_eta_aquorg),
                         w_water_LLE=q.org_w_water, w_AS_LLE=q.org_w_AS, x_org=xo, TABLE_at_LLE=tab,
                         y_pinonic=q.org_y_pinonic, y_pinic=q.org_y_pinic, y_dimer=q.org_y_dimer))
    s = {}
    for c, rh in (("a", 0.30), ("b", 0.50)):
        aw, l10 = shell(f"e11_{P.lower()}_lien_{c}", interp)
        s[f"step_{c}"] = dict(RH=rh, aw_median=float(np.median(aw)), log10eta_median=float(np.median(l10)),
                              log10eta_range=[float(l10.min()), float(l10.max())], n_nodes=int(len(aw)),
                              V_at_RH=float(np.interp(rh, RHV, vcur)))
    clouds[P] = shell(f"e11_{P.lower()}_lien_a", interp, snap=None)
    summ[P] = s
df = pd.DataFrame(rows)
for a, b in (("R0", "V"), ("R1", "R0"), ("LLE", "R1"), ("TABLE_at_LLE", "LLE"), ("LLE_recalc", "LLE"), ("LLE_recalc", "V"), ("LLE", "V"), ("TABLE_at_LLE", "V")):
    df[f"d_{a}_{b}"] = df[a] - df[b]
df.to_csv(os.path.join(OUT, f"e12_levels{SUF}.csv"), index=False, float_format="%.5g")

band = df[(df.RH >= 0.2) & (df.RH <= 0.4)]
for P in CASES:
    b = band[band.case == P]
    summ[P]["RH_0.2_0.4"] = {k: [float(b[k].min()), float(b[k].max())] for k in df.columns if k.startswith("d_")}
    cx, cy = clouds[P]; m = (cx >= 0.2) & (cx <= 0.4)
    vcur = np.array(V["curves"][f"{DIMER}|tg_ml|g2020|{CASES[P]}"]["294.0"], float)
    dv = cy[m] - np.interp(cx[m], RHV, vcur)
    summ[P]["sim_nodes_RH_0.2_0.4_minus_V"] = dict(median=float(np.median(dv)), p05=float(np.percentile(dv, 5)),
                                                   p95=float(np.percentile(dv, 95)), n=int(m.sum()))
amb = [x for x in VA["f_d_required"] if x["dimer"] == DIMER and x["mixing"] == "g2020"]
summ["ambient_f_d_required_V"] = {x["site"]: dict(rh_median=x["rh_median"], f_d=x["f_d_required"]) for x in amb}
summ["tau_1h_200nm_log10"] = V["tau_1h_200nm_log10"]
summ["Tg"] = TG; summ["aiomfac_py"] = VER
json.dump(summ, open(os.path.join(OUT, f"e12_summary{SUF}.json"), "w"), indent=1)


def parse_soa(z, name):
    pts = []
    for line in [l.strip().strip('"') for l in z.read(name).decode("utf-8-sig").splitlines()][4:]:
        p = [s for s in re.split(r"[,\t]", line) if s.strip()]
        if len(p) >= 6:
            rr, eta, _, _, yn, yp = map(float, p[:6])
            if eta > 0 and 0 < rr < 100:
                pts.append((rr / 100, math.log10(eta), yn, yp))
    return np.array(pts)


Z = zipfile.ZipFile(os.path.join(P1, "gervasi_supp.zip"))
CH = np.vstack([parse_soa(Z, n) for n in sorted(Z.namelist()) if "aPinene_SOA" in n and n.endswith(".txt")])
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
col = {"DI03": "#2b6cb0", "DI05": "#c05621"}
for ax, P in zip(axes, CASES):
    f_d = CASES[P]; d = df[df.case == P]
    ax.axvspan(0.2, 0.4, color="0.93", zorder=0)
    ax.errorbar(CH[:, 0], CH[:, 1], yerr=[CH[:, 2], CH[:, 3]], fmt="o", ms=3, color="0.6", elinewidth=0.5,
                capsize=1, alpha=0.7, zorder=1, label="α-pinene SOA, chamber (V Fig. 7)")
    cx, cy = clouds[P]
    ax.plot(cx, cy, ".", ms=1.2, color=col[P], alpha=0.15, zorder=2, label="E11 shell nodes (w_P > 0.9), all snapshots, step → 0.30")
    ax.plot(RHV, V["curves"][f"{DIMER}|tg_ml|g2020|{f_d}"]["294.0"], "k-", lw=1.8, zorder=3, label=f"V (Table 8, Fig. 7), 294.0 K")
    ax.plot(d.RH, d.R1, "s", mfc="none", mec="k", ms=5, zorder=4, label=f"V's method here (aiomfac_py {VER}), 294.15 K")
    ax.plot(d.RH, d.LLE_recalc, "D", color=col[P], ms=4.5, zorder=4, label="AIOMFAC LLE organic-rich phase (with AS)")
    for c in ("step_a", "step_b"):
        q = summ[P][c]
        ax.plot(q["aw_median"], q["log10eta_median"], "*", ms=11, mec="k", mfc="gold", zorder=5,
                label="E11 final state (steps → 0.30, 0.50)" if c == "step_a" else None)
    ax.axhline(V["tau_1h_200nm_log10"], color="k", ls=":", lw=0.7)
    ax.text(0.59, V["tau_1h_200nm_log10"] + 0.15, "mixing time 1 h (200 nm)", ha="right", fontsize=7)
    for j, (site, q) in enumerate(sorted(summ["ambient_f_d_required_V"].items(), key=lambda t: t[1]["rh_median"])):
        ax.annotate(f"{site}: $f_d$ {q['f_d']:.2f}", (q["rh_median"], 9.6 + 0.6 * j), xytext=(0.45, 9.6 + 0.6 * j),
                    fontsize=6.5, va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))
        ax.plot(q["rh_median"], 9.6 + 0.6 * j, "k|", ms=6)
    ax.set_xlim(0.1, 0.6); ax.set_ylim(0, 11.5); ax.set_xlabel("RH = a_w")
    ax.set_title(f"{P}: $f_d$ = {f_d}", loc="left", fontsize=9)
axes[0].set_ylabel(r"log$_{10}$($\eta$ / Pa s), organic-rich phase")
axes[1].legend(frameon=False, fontsize=6.3, loc="lower left")
fig.tight_layout(); fig.savefig(FIG, dpi=200); plt.close(fig)
pd.set_option("display.width", 200)
print(df[["case", "RH", "V", "R0", "R1", "LLE", "LLE_recalc", "TABLE_at_LLE", "w_water_saltfree", "w_water_LLE", "w_AS_LLE",
          "y_pinic", "y_dimer"]].round(4).to_string(index=False))
print(json.dumps(summ, indent=1))
