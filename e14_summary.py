"""E14 summary: viscosity error of V propagated into the drying of the D-I proxy + AS particle (run_e14.sh).
Runs: runs/e14/e14_<p>_<dw>_e<k> (k = eta_idx of the table, see run_e14.sh) and the reference k = 0 = E11 case a
(runs/e11/e11_<p>_<dw>_a). All: step RH 0.92 -> 0.30, 10 um, 294.15 K.
Per run:
  t_mean_s       volume-mean a_w within 0.01 of RH from then on, linearly interpolated at the last crossing (water
                 trapping time, main measure; e11_summary.py's snapshot value is also given, t_mean_snap_s)
  t90_s, t99_s   f_w = (R^3 - R_end^3)/(1 - R_end^3) reaches 0.10 / 0.01 (log-log interpolation, as e11_summary.py)
  tau_org_s      organic mixing time d^2/(4 pi^2 D_org) at the end state (plan): d = 2 R_end R0, D_org = D_ref * fac
                 (fac = eta_ref/eta, the model's own Stokes-Einstein organic mobility), length-weighted harmonic mean
                 over the whole particle (layers in series); tau_org_shell_s: the same with d = 2 L over the organic
                 shell only (w_P above the midpoint of the reference tie line); log10eta_shell: median of
                 log10(eta_ref/fac) over the shell nodes at the end
  layers_end, layers_max  organic-rich layers (peg_layers of the history)
  logfac_min     lowest organic mobility factor (log10) during the run
Output: results/E14/summary.csv, results/E14/table.csv (ratios to the reference), figures/E14_sensitivity.png."""
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, FIG = os.path.join(HERE, "results/E14"), os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
SETS = {0: "Tg of V, G2020 (E11)", 1: "Tg - 16 K", 2: "Tg + 16 K", 4: "Tg - 21 K", 3: "Tg + 21 K",
        5: "mole-fraction mixing"}
DTG = {0: 0, 1: -16, 2: 16, 3: 21, 4: -21, 5: 0}
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "lines.linewidth": 1.6, "legend.frameon": False,
                     "savefig.dpi": 200})


def fw(h, rinf):
    return (h.R.values ** 3 - rinf ** 3) / (1 - rinf ** 3)


def t_frac(h, rinf, f):
    t = h.t_s.values; v = fw(h, rinf); k = np.nonzero(v <= f)[0]
    if not len(k):
        return np.inf
    k = k[0]
    if k == 0:
        return t[0]
    if v[k] > 0 and t[k - 1] > 0:
        return float(np.exp(np.interp(np.log(f), [np.log(v[k]), np.log(v[k - 1])], [np.log(t[k]), np.log(t[k - 1])])))
    return float(t[k - 1] + (t[k] - t[k - 1]) * (v[k - 1] - f) / (v[k - 1] - v[k]))


def t_equil(t, y, rh, tol=0.01, interp=True):
    d = np.abs(y - rh) - tol
    bad = np.nonzero(d > 0)[0]
    if len(bad) == 0:
        return 0.0
    j = bad[-1]
    if j == len(y) - 1:
        return np.inf
    if not interp:
        return t[j + 1]
    return float(t[j] + (t[j + 1] - t[j]) * d[j] / (d[j] - d[j + 1]))


def tau_org(z, m, a):
    k = -1
    R = z["R"][k] * a["R0_um"] * 1e-6
    r = z["X"] * z["R"][k] * a["R0_um"] * 1e-6
    fac, wP = z["fac"][k], z["wP"][k]
    dr = np.gradient(r)
    D_all = a["D"] * dr.sum() / np.sum(dr / fac)
    thr = 0.5 * (m["org_ref"][0] + m["aq_ref"][0])
    aq = np.nonzero(wP < thr)[0]
    sh = slice(aq[-1] + 1, None) if len(aq) else slice(None)
    L = r[-1] - (r[aq[-1]] if len(aq) else 0.0)
    D_sh = a["D"] * dr[sh].sum() / np.sum(dr[sh] / fac[sh])
    return {"tau_org_s": (2 * R) ** 2 / (4 * np.pi ** 2 * D_all), "D_org_harm": D_all,
            "tau_org_shell_s": (2 * L) ** 2 / (4 * np.pi ** 2 * D_sh), "D_org_shell": D_sh, "L_shell_um": L * 1e6,
            "log10eta_shell": float(np.median(np.log10(a["eta_ref"] / fac[sh])))}


def load(path, tag):
    h = pd.read_csv(f"{path}/{tag}_hist.csv"); z = np.load(f"{path}/{tag}.npz")
    m = json.load(open(f"{path}/{tag}_meta.json")); a = json.loads(str(z["args"]))
    return h, z, m, a


rows, runs = [], {}
for p in ("di03", "di05"):
    for dw in ("lien", "price"):
        for k in SETS:
            path, tag = (f"{HERE}/runs/e11", f"e11_{p}_{dw}_a") if k == 0 else (f"{HERE}/runs/e14", f"e14_{p}_{dw}_e{k}")
            if not os.path.exists(f"{path}/{tag}_meta.json"):
                continue
            h, z, m, a = load(path, tag)
            assert a["eta_idx"] == k and a["rh0"] == 0.92 and a["rh"] == 0.30, tag
            runs[(p, dw, k)] = (h, z, m, a)
            rinf = h.R.iloc[-1]
            row = {"case": tag, "f_d": 0.3 if p == "di03" else 0.5, "D_W": a["dw_model"], "eta_idx": k, "set": SETS[k],
                   "dTg_K": DTG[k], "mixing": "mole_fraction" if k == 5 else "g2020",
                   "t_mean_s": t_equil(h.t_s.values, h.aw_mean.values, 0.30),
                   "t_mean_snap_s": t_equil(h.t_s.values, h.aw_mean.values, 0.30, interp=False),
                   "t90_s": t_frac(h, rinf, 0.10), "t99_s": t_frac(h, rinf, 0.01), "R_end": rinf,
                   "layers_end": int(h.peg_layers.iloc[-1]), "layers_max": int(h.peg_layers.max()),
                   "logfac_min": h.logfac_min.min(),
                   "mass_err": max(abs(h.PEG_rel - 1).max(), abs(h.AS_rel - 1).max()),
                   "steps": m["steps"], "rejected": m.get("rejected", 0), "wall_s": m.get("wall_s", np.nan)}
            row.update(tau_org(z, m, a))
            rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/summary.csv", index=False)
ref = df[df.eta_idx == 0].set_index(["f_d", "D_W"])
for c in ("t_mean_s", "t99_s", "tau_org_s", "tau_org_shell_s"):
    df[c[:-2] + "_ratio"] = [r[c] / ref.loc[(r.f_d, r.D_W), c] if (r.f_d, r.D_W) in ref.index else np.nan
                                          for _, r in df.iterrows()]
df["dlog10eta_shell"] = [r.log10eta_shell - ref.loc[(r.f_d, r.D_W), "log10eta_shell"]
                         if (r.f_d, r.D_W) in ref.index else np.nan for _, r in df.iterrows()]
tab = df[["f_d", "D_W", "set", "t_mean_s", "t_mean_ratio", "t99_s", "t99_ratio", "tau_org_s", "tau_org_ratio",
          "tau_org_shell_ratio", "dlog10eta_shell", "layers_end", "layers_max", "R_end", "mass_err"]]
tab.to_csv(f"{OUT}/table.csv", index=False)
pd.set_option("display.width", 250)
print(tab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
# f_d effect for comparison (same set, 0.5 vs 0.3)
for dw in df.D_W.unique():
    for k in sorted(df.eta_idx.unique()):
        g = df[(df.D_W == dw) & (df.eta_idx == k)].set_index("f_d")
        if {0.3, 0.5} <= set(g.index):
            print(f"f_d 0.3 -> 0.5, {dw}, {SETS[k]}: t_mean x{g.loc[0.5, 't_mean_s'] / g.loc[0.3, 't_mean_s']:.3f}, "
                  f"tau_org x{g.loc[0.5, 'tau_org_s'] / g.loc[0.3, 'tau_org_s']:.3g}")
print(f"checks: max mass error {df.mass_err.max():.2e}")

# ---- figure: ratio to the reference vs the shell viscosity shift ----
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.4))
mk = {"soa_lienhard": "o", "som_price15": "s"}
for (fd, dw), g in df.groupby(["f_d", "D_W"]):
    col = C[0] if fd == 0.3 else C[1]
    lab = f"f_d {fd}, {'Lienhard SOA' if dw == 'soa_lienhard' else 'Price 2015 SOM'}"
    g = g.sort_values("dlog10eta_shell")
    ax[0].semilogy(g.dlog10eta_shell, g.t_mean_ratio, mk[dw] + "-", color=col, ms=4, lw=0.8, label=lab)
    ax[1].semilogy(g.dlog10eta_shell, g.tau_org_ratio, mk[dw] + "-", color=col, ms=4, lw=0.8)
for j, t in enumerate(("water trapping time t_mean / reference", "organic mixing time tau_org / reference")):
    ax[j].set_title(t, fontsize=9); ax[j].set_xlabel("shift of the shell log10 eta at the end (vs Tg of V, G2020)")
    ax[j].axhline(1, color="#8a8984", lw=0.6)
ax[1].plot([-2.5, 3.5], [10 ** -2.5, 10 ** 3.5], ":", color="#8a8984", lw=0.8, label="slope 1 (tau ~ eta)")
ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{FIG}/E14_sensitivity.png"); plt.close(fig)
