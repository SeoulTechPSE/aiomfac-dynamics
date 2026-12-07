"""E13 summary: tau ~ R^2/(pi^2 D_bar) scaling with a water-based D_bar (run_e13.sh).
Runs (step to RH 0.30, 294.15 K, three-mobility, measured D_W, physical interface width fixed):
  10 um  runs/e11/e11_di0x_<dw>_a (D-I, core-shell 0.92), runs/e15/e15_mbtca_<dw>_cs80 (MBTCA, core-shell 0.80)
  20, 30 um  runs/e13/e13_<case>_<dw>_R<R> (kappa x (10/R)^2, n = 60 R)
  D-I f_d 0.5 with Price D_W collapses at grade 10 for 20 / 30 um (dry-skin oscillation, as E14): that series is taken
  at grade 100 throughout (runs/e13/*_g100; 10 um = runs/e14/e14_di05_price_e0_g100)
Per run:
  tau_fw_s   e-folding time of f_w = (R^3 - R_end^3)/(1 - R_end^3), fitted on 0.005 <= f_w <= 0.1 (as analyze.py)
  tau_aw_s   e-folding time of the mean a_w excess (mean a_w - RH), fitted on 0.01 <= excess <= 0.1
  t_mean_s   mean a_w within 0.01 of RH (E11's main measure)
  D_bar      D_W(a_w) (the run's own table, results/water_diffusion/dw_aw_294K.csv) as the length-weighted harmonic
             mean over 0..R (layers in series) in the snapshot closest to f_w = 0.05; D_end = D_W(RH)
  c_fw, c_aw = tau / (R^2 / (pi^2 D_bar)), R = radius of that snapshot; c_fw_end with D_end
  c_perm     the same with a permeability-based D_perm = <K>_harm / Cap: K = D_W w_W (1 - w_W)^2 / a_w (water flux per
             a_w gradient of the model's mobility, density taken constant), length-weighted harmonic mean in that
             snapshot; Cap = d(mean w_W)/d(mean a_w) fitted on the history where 0.003 < mean a_w - RH < 0.1
  exponent   slope of log tau vs log R0 over 10-30 um per case (2 = pure diffusion scaling)
Plan criterion (review item 2): c constant within +-30 % across cases and sizes, no systematic size trend.
Output: results/E13/scaling.csv, figures/E13_scaling.png."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, FIG = os.path.join(HERE, "results/E13"), os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
DW = pd.read_csv(os.path.join(HERE, "results/water_diffusion/dw_aw_294K.csv"))
CASES = {"di03": "D-I f_d 0.3", "di05": "D-I f_d 0.5", "mbtcacs80": "MBTCA (core-shell 0.80)"}
DWL = {"lien": "Lienhard 2015 SOA", "price": "Price 2015 SOM"}
C = {"di03": "#2a78d6", "di05": "#6250d6", "mbtcacs80": "#1baf7a"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "lines.linewidth": 1.6, "legend.frameon": False,
                     "savefig.dpi": 200})


G100 = {("di05", "price")}   # collapses at grade 10 for 20 / 30 um: the whole series at grade 100 (10 um = E14's reference)


def path_of(case, dw, R):
    if (case, dw) in G100:
        return (f"{HERE}/runs/e14", "e14_di05_price_e0_g100") if R == 10 else (f"{HERE}/runs/e13", f"e13_{case}_{dw}_R{R}_g100")
    if R == 10:
        return (f"{HERE}/runs/e15", f"e15_mbtca_{dw}_cs80") if case == "mbtcacs80" else (f"{HERE}/runs/e11", f"e11_{case}_{dw}_a")
    return f"{HERE}/runs/e13", f"e13_{case}_{dw}_R{R}"


def efold(t, y, lo, hi):
    k = (y >= lo) & (y <= hi) & (t > 0)
    if k.sum() < 3:
        return np.nan
    return -1.0 / np.polyfit(t[k], np.log(y[k]), 1)[0]


def t_equil(t, y, rh, tol=0.01):
    d = np.abs(y - rh) - tol
    bad = np.nonzero(d > 0)[0]
    if len(bad) == 0:
        return 0.0
    j = bad[-1]
    if j == len(y) - 1:
        return np.inf
    return float(t[j] + (t[j + 1] - t[j]) * d[j] / (d[j] - d[j + 1]))


rows = []
for case in CASES:
    for dw in DWL:
        for R0 in (10, 20, 30):
            path, tag = path_of(case, dw, R0)
            if not os.path.exists(f"{path}/{tag}_meta.json"):
                continue
            h = pd.read_csv(f"{path}/{tag}_hist.csv"); z = np.load(f"{path}/{tag}.npz")
            m = json.load(open(f"{path}/{tag}_meta.json")); a = json.loads(str(z["args"]))
            assert a["R0_um"] == R0 and a["rh"] == 0.30 and abs(a["kP"] * R0 ** 2 / 2e-2 - 1) < 1e-4, tag
            row = {"case": case, "D_W": a["dw_model"], "R0_um": R0, "run": tag, "n": a["n"], "grade": a["grade"], "status": m.get("status", "")}
            if row["status"] == "ok":
                t = h.t_s.values; rinf = h.R.iloc[-1]
                fw = (h.R.values ** 3 - rinf ** 3) / (1 - rinf ** 3)
                tau_fw = efold(t, fw, 0.005, 0.1)
                tau_aw = efold(t, h.aw_mean.values - 0.30, 0.01, 0.1)
                vz = (z["R"] ** 3 - rinf ** 3) / (1 - rinf ** 3)
                j = int(np.argmin(abs(np.log(np.maximum(vz, 1e-12)) - np.log(0.05))))
                r = z["X"] * z["R"][j] * R0 * 1e-6
                dwv = 10 ** np.interp(z["aw"][j], DW.a_w.values, np.log10(DW[a["dw_model"]].values))
                dr = np.gradient(r)
                D_bar = dr.sum() / np.sum(dr / dwv)
                aw_j, ww = z["aw"][j], 1 - z["wP"][j] - z["wS"][j]
                K = dwv * ww * (1 - ww) ** 2 / np.maximum(aw_j, 1e-3)
                kk = ((h.aw_mean - 0.30) > 0.003) & ((h.aw_mean - 0.30) < 0.1)
                cap = np.polyfit(h.aw_mean[kk], h.wW_mean[kk], 1)[0]
                D_perm = dr.sum() / np.sum(dr / K) / cap
                D_end = 10 ** np.interp(0.30, DW.a_w.values, np.log10(DW[a["dw_model"]].values))
                tR = r[-1] ** 2 / np.pi ** 2
                row.update({"R_end": rinf, "t_mean_s": t_equil(t, h.aw_mean.values, 0.30), "tau_fw_s": tau_fw,
                            "tau_aw_s": tau_aw, "t_snap_s": z["t"][j] * m["t0_s"], "fw_snap": vz[j],
                            "R_snap_um": r[-1] * 1e6, "aw_snap_mean": float(h.aw_mean.iloc[np.argmin(abs(t - z['t'][j] * m['t0_s']))]),
                            "D_bar": D_bar, "D_end": D_end, "c_fw": tau_fw / (tR / D_bar), "c_aw": tau_aw / (tR / D_bar),
                            "c_fw_end": tau_fw / (tR / D_end), "D_perm": D_perm, "cap": cap,
                            "c_perm": tau_fw / (tR / D_perm), "layers_end": int(h.peg_layers.iloc[-1]),
                            "mass_err": max(abs(h.PEG_rel - 1).max(), abs(h.AS_rel - 1).max()), "wall_s": m.get("wall_s")})
            rows.append(row)
df = pd.DataFrame(rows)
for (case, dw), g in df[df.status == "ok"].groupby(["case", "D_W"]):
    for q in ("tau_fw_s", "tau_aw_s", "t_mean_s"):
        if len(g) >= 2:
            df.loc[g.index, "exp_" + q[:-2]] = np.polyfit(np.log(g.R0_um), np.log(g[q]), 1)[0]
df.to_csv(f"{OUT}/scaling.csv", index=False)
pd.set_option("display.width", 250)
print(df.drop(columns=["run", "status", "wall_s"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
ok = df[df.status == "ok"]
for c in ("c_fw", "c_aw", "c_fw_end", "c_perm"):
    v = ok[c]
    print(f"{c}: {v.min():.3g}-{v.max():.3g}, median {v.median():.3g}, spread +-{(v.max() / v.min() - 1) * 50:.0f} % "
          f"(max/min {v.max() / v.min():.2f})")
for (case, dw), g in ok.groupby(["case", "D_W"]):
    g = g.sort_values("R0_um")
    print(f"{case:10s} {dw:13s} c_fw {' '.join(f'{x:.3g}' for x in g.c_fw)}  c_aw {' '.join(f'{x:.3g}' for x in g.c_aw)}"
          f"  exponent tau_fw {g.exp_tau_fw.iloc[0]:.3f} tau_aw {g.exp_tau_aw.iloc[0]:.3f} t_mean {g.exp_t_mean.iloc[0]:.3f}"
          if len(g) >= 2 else f"{case} {dw}: one size only")

# ---- figure: tau vs R0 (log-log) and c vs R0 ----
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.4))
mk = {"soa_lienhard": "o", "som_price15": "s"}
for (case, dw), g in ok.groupby(["case", "D_W"]):
    g = g.sort_values("R0_um")
    lab = f"{CASES[case]}, {'Lienhard' if dw == 'soa_lienhard' else 'Price'}"
    ls = "-" if dw == "soa_lienhard" else "--"
    ax[0].loglog(g.R0_um, g.tau_fw_s, mk[dw] + ls, color=C[case], ms=4, label=lab)
    ax[1].semilogy(g.R0_um, g.c_fw, mk[dw] + ls, color=C[case], ms=4)
x = np.array([10, 30])
o10 = ok[ok.R0_um == 10].tau_fw_s
for y0 in (o10.min(), o10.max()):
    ax[0].loglog(x, y0 * (x / 10) ** 2, ":", color="#8a8984", lw=0.8)
ax[0].set_xlabel("wet start radius R0 (um)"); ax[0].set_ylabel("tau_fw (s)")
ax[0].set_title("late e-folding time (dotted: slope 2)", fontsize=9)
ax[1].axhspan(0.1, 0.2, color="#8a8984", alpha=0.18, lw=0); ax[1].text(10.2, 0.13, "plan: c = 0.1-0.2", fontsize=7, color="#5a5954")
ax[1].set_ylim(0.07, 15); ax[1].set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10]); ax[1].set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10"])
ax[1].set_xlabel("wet start radius R0 (um)"); ax[1].set_ylabel("c = tau / (R^2 / pi^2 D_bar)")
ax[1].set_title("D_bar: harmonic mean of D_W(a_w) at f_w = 0.05", fontsize=9)
for a_ in ax:
    a_.set_xticks([10, 20, 30]); a_.set_xticklabels(["10", "20", "30"]); a_.minorticks_off()
ax[0].legend(fontsize=6.5, loc="upper left")
fig.tight_layout(); fig.savefig(f"{FIG}/E13_scaling.png"); plt.close(fig)
