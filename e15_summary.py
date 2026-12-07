"""E15 summary: MBTCA control (follow-up 1 proxy) with E11's settings vs the D-I proxy (run_e15.sh).
Runs: runs/e15/e15_mbtca_<dw>_<start> (start a92 = single phase at RH 0.92, cs80 = core-shell at RH 0.80; _mob-3: eta_ref x 1e-3, organic and AS
mobility 1000x lower; a _g100 run
replaces a collapsed grade-10 run) and the D-I references runs/e11/e11_di0x_<dw>_a (core-shell at RH 0.92). All: step
to RH 0.30, 10 um wet start radius, 294.15 K, three-mobility, measured D_W (Lienhard 2015 SOA / Price 2015 SOM).
Measures as e14_summary.py (t_mean = volume-mean a_w within 0.01 of RH, main measure; t90/t99 from f_w; tau_org at the
end state). t_mean_dry10 rescales t_mean to the end (dry) radius of DI03 case a with t ~ R^2 (E11: starts with
different dry mass are compared at equal dry size).
Output: results/E15/summary.csv, figures/E15_mbtca_control.png."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, FIG = os.path.join(HERE, "results/E15"), os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
C = {"di03": "#2a78d6", "di05": "#6250d6", "a92": "#eb6834", "cs80": "#1baf7a", "a92_mob-3": "#eb6834",
     "cs80_mob-3": "#1baf7a"}
LS = {"di03": "-", "di05": "--", "a92": "-", "cs80": "-", "a92_mob-3": ":", "cs80_mob-3": ":"}
LAB = {"di03": "D-I f_d 0.3, core-shell 0.92 (E11)", "di05": "D-I f_d 0.5, core-shell 0.92 (E11)",
       "a92": "MBTCA, single phase 0.92", "cs80": "MBTCA, core-shell 0.80",
       "a92_mob-3": "MBTCA 0.92, organic mobility x1e-3", "cs80_mob-3": "MBTCA 0.80, organic mobility x1e-3"}
MB = ("a92", "cs80", "a92_mob-3", "cs80_mob-3")
DWL = {"lien": "Lienhard 2015 SOA (lower D_W)", "price": "Price 2015 SOM (upper D_W)"}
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


def t_equil(t, y, rh, tol=0.01):
    d = np.abs(y - rh) - tol
    bad = np.nonzero(d > 0)[0]
    if len(bad) == 0:
        return 0.0
    j = bad[-1]
    if j == len(y) - 1:
        return np.inf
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
    return {"tau_org_s": (2 * R) ** 2 / (4 * np.pi ** 2 * D_all), "tau_org_shell_s": (2 * L) ** 2 / (4 * np.pi ** 2 * D_sh),
            "L_shell_um": L * 1e6, "log10eta_shell": float(np.median(np.log10(a["eta_ref"] / fac[sh])))}


def load(path, tag):
    h = pd.read_csv(f"{path}/{tag}_hist.csv"); z = np.load(f"{path}/{tag}.npz")
    m = json.load(open(f"{path}/{tag}_meta.json")); a = json.loads(str(z["args"]))
    return h, z, m, a


rows, hist = [], {}
for dw in ("lien", "price"):
    cases = [("di03", f"{HERE}/runs/e11", [f"e11_di03_{dw}_a"]), ("di05", f"{HERE}/runs/e11", [f"e11_di05_{dw}_a"])]
    cases += [(s, f"{HERE}/runs/e15", [f"e15_mbtca_{dw}_{s}", f"e15_mbtca_{dw}_{s}_g100"]) for s in MB]
    for key, path, tags in cases:
        got = [t for t in tags if os.path.exists(f"{path}/{t}_meta.json")]
        ok = [t for t in got if json.load(open(f"{path}/{t}_meta.json")).get("status") == "ok"]
        if not got:
            continue
        tag = (ok or got)[0]
        h, z, m, a = load(path, tag)
        assert a["rh"] == 0.30 and a["T"] == 294.15 and a["mob3"] == 1, tag
        rinf = h.R.iloc[-1]
        row = {"case": tag, "proxy": "MBTCA" if key in MB else "D-I", "start": key, "D_W": a["dw_model"], "eta_ref": a["eta_ref"],
               "rh0": a["rh0"], "init": a["init"], "grade": a["grade"], "status": m.get("status", ""),
               "t_end_s": h.t_s.iloc[-1], "R_end": rinf, "layers_end": int(h.peg_layers.iloc[-1]),
               "layers_max": int(h.peg_layers.max()), "logfac_min": h.logfac_min.min(),
               "mass_err": max(abs(h.PEG_rel - 1).max(), abs(h.AS_rel - 1).max()), "steps": m["steps"],
               "wall_s": m.get("wall_s", np.nan)}
        if row["status"] == "ok":
            row.update({"t_mean_s": t_equil(h.t_s.values, h.aw_mean.values, 0.30), "t90_s": t_frac(h, rinf, 0.10),
                        "t99_s": t_frac(h, rinf, 0.01)})
            row.update(tau_org(z, m, a))
        rows.append(row); hist[(dw, key)] = h
df = pd.DataFrame(rows)
for dw in ("lien", "price"):
    d = df[df.case.str.contains(f"_{dw}_")]
    ref = d[d.start == "di03"].iloc[0]
    for i in d.index:
        df.loc[i, "t_mean_dry10_s"] = df.loc[i, "t_mean_s"] * (ref.R_end / df.loc[i, "R_end"]) ** 2
        df.loc[i, "t_mean_vs_di03"] = df.loc[i, "t_mean_s"] / ref.t_mean_s
        df.loc[i, "t_mean_dry_vs_di03"] = df.loc[i, "t_mean_dry10_s"] / ref.t_mean_s
        df.loc[i, "tau_org_vs_di03"] = df.loc[i, "tau_org_s"] / ref.tau_org_s
df.to_csv(f"{OUT}/summary.csv", index=False)
pd.set_option("display.width", 250)
print(df[["case", "start", "grade", "status", "R_end", "t_mean_s", "t_mean_dry10_s", "t_mean_vs_di03",
          "t_mean_dry_vs_di03", "t99_s", "tau_org_s", "tau_org_vs_di03", "log10eta_shell", "layers_end", "layers_max",
          "logfac_min", "mass_err"]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))

# ---- figure: mean a_w excess and layer count vs time, one column per D_W bound ----
fig, ax = plt.subplots(2, 2, figsize=(8.6, 5.4), sharex="col", gridspec_kw={"height_ratios": [2.2, 1]})
for j, dw in enumerate(("lien", "price")):
    for key in ("di03", "di05") + MB:
        if (dw, key) not in hist:
            continue
        h = hist[(dw, key)]; t = h.t_s.values; ok = t > 0
        ax[0, j].loglog(t[ok], np.maximum(h.aw_mean.values[ok] - 0.30, 1e-4), color=C[key], label=LAB[key],
                        ls=LS[key])
        ax[1, j].semilogx(t[ok], h.peg_layers.values[ok], color=C[key], ls=LS[key],
                          drawstyle="steps-post")
    ax[0, j].axhline(0.01, color="#8a8984", lw=0.6, ls=":")
    ax[0, j].set_title(DWL[dw], fontsize=9); ax[0, j].set_ylim(1e-3, 1)
    ax[1, j].set_xlabel("time (s)")
ax[0, 0].set_ylabel("mean a_w - RH"); ax[1, 0].set_ylabel("organic-rich layers")
ax[0, 0].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(f"{FIG}/E15_mbtca_control.png"); plt.close(fig)
