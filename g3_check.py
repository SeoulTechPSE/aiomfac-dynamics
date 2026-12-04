"""Gate G3 of the work plan: is the fixed-ratio pseudo-component a good stand-in for the multicomponent D-I proxy?
Reads the multicomponent AIOMFAC phase table (s1_phases.py, with the internal organic ratio y of each phase) and the
pseudo-component G_ex fit (s3_gexfit.py, tie lines at fixed ratio) and reports, per RH:
  dy_org   max |y_k - Y_k| in the organic-rich phase (fractionation between the organics)
  f_aq     fraction of the organic mass in the AS-rich phase (where y differs most)
  dtie     max deviation of the fitted tie line from the AIOMFAC one (w_org, w_AS of the organic-rich phase, w_AS of
           the AS-rich phase), the criterion of E8 (<= 0.003 for RH 0.80-0.40)
  dlnaw    ln a_w of the fit at the AIOMFAC phase compositions minus ln RH (E8: <= 0.005 down to RH 0.2)
Usage: SOA=DI03 T_K=294.15 python3 g3_check.py   -> results/<SOA>/g3_<TAG>.csv"""
import numpy as np
import pandas as pd
from soa_common import OUT, TAG, ORGS, Y, NAME

ph = pd.read_csv(f"{OUT}/m3a_peg_as_{TAG}.csv").set_index("RH")
gf = np.load(f"{OUT}/gex_fit_{TAG}.npz")
coef, I_, E_ = gf["coef"], gf["i"], gf["e"]
MP, MS, MW = float(gf["M_PEG"]), float(gf["M_AS"]), float(gf["MW"])
C0 = float(gf["c0"]) if "c0" in gf.files else 0.0


def G(p, s):
    w = 1 - p - s
    b = p ** I_ * s ** E_
    bp = np.where(I_ > 0, I_ * p ** np.maximum(I_ - 1, 0) * s ** E_, 0.0)
    bs = np.where(E_ > 0, E_ * p ** I_ * s ** np.maximum(E_ - 1, 0), 0.0)
    g = C0 + b @ coef + p * (np.log(p) - 1) / MP + 3 * s * (np.log(s) - 1) / MS + w * (np.log(w) - 1) / MW
    return g, bp @ coef + np.log(p) / MP - np.log(w) / MW, bs @ coef + 3 * np.log(s) / MS - np.log(w) / MW


def lnaw(p, s):
    g, gp, gs = G(p, s)
    return MW * (g - p * gp - s * gs)


def tie(rh, x0):
    """tie line of the fit at rh: unknowns p_org, ln s_org, ln p_aq, s_aq (the small ones in log), residuals scaled by
    the typical potential; returns (orgP, orgS, aqP, aqS) and the max scaled residual"""
    from scipy.optimize import least_squares

    def parts(p, s):
        g, gp, gs = G(np.array([p]), np.array([s]))
        return gp[0], gs[0], (g - p * gp - s * gs)[0]

    def F(z):
        po, so, pa, sa = z[0], np.exp(z[1]), np.exp(z[2]), z[3]
        A, B = parts(po, so), parts(pa, sa)
        return [(A[0] - B[0]) / 30, (A[1] - B[1]) / 10, (A[2] - B[2]) * MW, MW * A[2] - np.log(rh)]
    z0 = [x0[0], np.log(max(x0[1], 1e-6)), np.log(max(x0[2], 1e-9)), x0[3]]
    r = least_squares(F, z0, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    z = r.x
    return (z[0], np.exp(z[1]), np.exp(z[2]), z[3]), float(np.max(np.abs(r.fun)))


rows = []
for rh, r in ph.iterrows():
    if r.n_liquids != 2:
        continue
    yo = np.array([r[f"org_y_{o.name}"] for o in ORGS])
    mo, ma = r.org_mass_mg * r.org_w_PEG, r.aq_mass_mg * r.aq_w_PEG
    rec = {"RH": rh, "dy_org": float(np.max(np.abs(yo - Y))), "f_aq": ma / (mo + ma),
           "y_org": "/".join(f"{v:.3f}" for v in yo),
           "dlnaw_org": lnaw(r.org_w_PEG, max(r.org_w_AS, 1e-6)) - np.log(rh),
           "dlnaw_aq": lnaw(max(r.aq_w_PEG, 1e-7), r.aq_w_AS) - np.log(rh)}
    x0 = (r.org_w_PEG, r.org_w_AS, r.aq_w_PEG, r.aq_w_AS)
    xf, res = tie(rh, x0)
    rec.update({"fit_org": f"{xf[0]:.4f}/{xf[1]:.4f}", "fit_aq": f"{xf[2]:.2g}/{xf[3]:.4f}", "tie_resid": res,
                "dtie": float(max(abs(xf[0] - x0[0]), abs(xf[1] - x0[1]), abs(xf[3] - x0[3])))})
    rows.append(rec)
df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/g3_{TAG}.csv", index=False)
pd.set_option("display.width", 200)
print(NAME, TAG, "Y =", "/".join(f"{v:.3f}" for v in Y))
print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
m = (df.RH <= 0.80) & (df.RH >= 0.40)
print(f"G3: max dy_org {df.dy_org.max():.4f}, max f_aq {df.f_aq.max():.4f}; E8: max dtie (RH 0.80-0.40) "
      f"{df.loc[m, 'dtie'].max():.4f} (<= 0.003), max |dlnaw| (RH >= 0.2) "
      f"{np.nanmax(np.abs(df[['dlnaw_org', 'dlnaw_aq']].values)):.4f} (<= 0.005)")
