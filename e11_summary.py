"""E11 summary: drying of the D-I proxy + AS particle (runs/e11, run_e11.sh) -> results/E11/summary.csv and figures.
Per run:
  t90_s, t99_s     f_w = (R^3 - R_end^3)/(1 - R_end^3) reaches 0.10 / 0.01 (log-log interpolation between snapshots, as
                   analyze.py). f_w is normalised by the water evaporable from the START state, so t99 is comparable
                   only between runs with the same rh0
  t_mean_s         time after which the volume-mean a_w stays within 0.01 of the final RH (main measure across starts)
  t_surf_s         the same for the surface a_w
  R_end, R_eq      final radius of the run and the AIOMFAC equilibrium radius (mass ratio^(1/3), constant density as the
                   model); dR_eq = R_end/R_eq - 1 (plan: every run reaches the equilibrium final radius)
  aw_mean_10s/100s/1000s, excess_water_*  water still held (mean w_w minus the AIOMFAC equilibrium value)
  surf_wP_*        organic mass fraction at the surface; layers_end; logfac_min (lowest mobility factor, log10)
  mass_err         max |relative mass change| of organic and AS
Checks of the plan: mass error <= 1e-6, t99 change <= 1 % on the doubled grid (e11_di03_lien_a vs _n1200), R_end = R_eq.
Figures: figures/E11_fw.png (f_w and mean a_w vs t, cases a/b, both f_d and D_W), figures/E11_ramps.png,
figures/E11_profiles.png (w_org(r) and a_w(r) at several times, DI03 Lienhard case a)."""
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RUN, OUT, FIG = (os.path.join(HERE, d) for d in ("runs/e11", "results/E11", "figures"))
RUN, OUT, FIG = (os.environ.get(k, v) for k, v in (("E11_RUN", RUN), ("E11_OUT", OUT), ("E11_FIG", FIG)))
os.makedirs(OUT, exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "lines.linewidth": 1.6, "legend.frameon": False,
                     "savefig.dpi": 200})
_PH = {}


def phases(system):
    if system not in _PH:
        _PH[system] = pd.read_csv(os.path.join(HERE, system, "m3a_peg_as_294K.csv")).set_index("RH")
    return _PH[system]


def eq_state(system, rh, rh0):
    SP = phases(system)

    def mass(r):
        return r.org_mass_mg + r.aq_mass_mg if r.n_liquids == 2 else r.single_mass_mg
    r = SP.loc[rh]
    mo, ma = (r.org_mass_mg, r.aq_mass_mg) if r.n_liquids == 2 else (r.single_mass_mg, 0.0)
    ww = (mo * r.org_w_water + ma * r.aq_w_water) / (mo + ma) if r.n_liquids == 2 else r.single_w_water
    return ww, (mass(r) / mass(SP.loc[rh0])) ** (1 / 3)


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
    bad = np.nonzero(np.abs(y - rh) > tol)[0]
    if len(bad) == 0:
        return 0.0
    return np.inf if bad[-1] == len(y) - 1 else t[bad[-1] + 1]


def at(h, col, ts):
    return float(np.interp(ts, h.t_s, h[col])) if ts <= h.t_s.iloc[-1] else np.nan


runs, rows = {}, []
for f in sorted(glob.glob(f"{RUN}/e11_*_meta.json")):
    tag = os.path.basename(f)[:-10]
    h = pd.read_csv(f"{RUN}/{tag}_hist.csv"); z = np.load(f"{RUN}/{tag}.npz"); m = json.load(open(f))
    a = json.loads(str(z["args"]))
    runs[tag] = (h, z, m, a)
    system = a["system"].rstrip("/")
    system = os.path.relpath(system, HERE) if os.path.isabs(system) else system
    ww_eq, R_eq = eq_state(system, a["rh"], a["rh0"])
    rinf = h.R.iloc[-1]
    parts = tag.split("_")
    row = {"case": tag, "proxy": os.path.basename(system), "D_W": a["dw_model"], "RH0": a["rh0"], "RH": a["rh"],
           "ramp_s": a["ramp_s"], "n": a["n"], "tend_s": a["tend_s"],
           "t90_s": t_frac(h, rinf, 0.10), "t99_s": t_frac(h, rinf, 0.01),
           "t_mean_s": t_equil(h.t_s.values, h.aw_mean.values, a["rh"]),
           "t_surf_s": t_equil(h.t_s.values, h.aw_surf.values, a["rh"]),
           "R_end": rinf, "R_eq": R_eq, "dR_eq": rinf / R_eq - 1,
           "aw_mean_end": h.aw_mean.iloc[-1], "aw_centre_end": h.aw_centre.iloc[-1]}
    for ts in (10, 100, 1000):
        row[f"aw_mean_{ts}s"] = at(h, "aw_mean", ts)
        row[f"excess_water_{ts}s"] = at(h, "wW_mean", ts) - ww_eq
        row[f"surf_wP_{ts}s"] = at(h, "wP_edge", ts)
    row.update({"layers_end": int(h.peg_layers.iloc[-1]), "logfac_min": h.logfac_min.min(),
                "logfacW_min": h.logfacW_min.min(),
                "mass_err": max(abs(h.PEG_rel - 1).max(), abs(h.AS_rel - 1).max()),
                "steps": m["steps"], "rejected": m.get("rejected", 0), "wall_s": m.get("wall_s", np.nan),
                "status": m.get("status", "")})
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/summary.csv", index=False)
pd.set_option("display.width", 220)
cols = ["case", "t90_s", "t99_s", "t_mean_s", "t_surf_s", "R_end", "R_eq", "dR_eq", "aw_mean_100s", "excess_water_100s",
        "surf_wP_100s", "layers_end", "logfac_min", "mass_err", "wall_s"]
print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
print(f"checks: max mass error {df.mass_err.max():.2e} (<= 1e-6); max |R_end/R_eq - 1| {abs(df.dR_eq).max():.2e}")
g = df.set_index("case")
if {"e11_di03_lien_a", "e11_di03_lien_a_n1200"} <= set(g.index):
    t1, t2 = g.loc["e11_di03_lien_a", "t99_s"], g.loc["e11_di03_lien_a_n1200", "t99_s"]
    m1, m2 = g.loc["e11_di03_lien_a", "t_mean_s"], g.loc["e11_di03_lien_a_n1200", "t_mean_s"]
    print(f"grid check (n 600 -> 1200): t99 {t1:.4g} -> {t2:.4g} s ({(t2 / t1 - 1) * 100:+.2f} %, <= 1 %); "
          f"t_mean {m1:.4g} -> {m2:.4g} s")
    # the two grids end at slightly different radii (interfacial water: R_end differs by ~2e-4); with a common end
    # radius the trajectories give the same t99, i.e. the difference is in the end state, not in the drying path
    rc = runs["e11_di03_lien_a_n1200"][0].R.iloc[-1]
    c1, c2 = (t_frac(runs[k][0], rc, 0.01) for k in ("e11_di03_lien_a", "e11_di03_lien_a_n1200"))
    print(f"  with the common end radius {rc:.6f}: t99 {c1:.4g} -> {c2:.4g} s ({(c2 / c1 - 1) * 100:+.2f} %)")

# ---- figures ----
LBL = {"soa_lienhard": "Lienhard SOA (lower D_W)", "som_price": "Price SOM x100", "som_price15": "Price 2015 SOM (upper D_W)"}
fig, ax = plt.subplots(2, 2, figsize=(8.6, 6.0), sharex="col")
for j, case in enumerate(("a", "b")):
    k = 0
    for p in ("di03", "di05"):
        for dw in ("lien", "price"):
            tag = f"e11_{p}_{dw}_{case}"
            if tag not in runs:
                continue
            h, z, m, a = runs[tag]
            ls = "-" if p == "di03" else "--"
            lab = f"f_d {0.3 if p == 'di03' else 0.5}, {LBL[a['dw_model']]}"
            col = C[0] if dw == "lien" else C[1]
            ax[0, j].loglog(h.t_s[1:], np.maximum(fw(h, h.R.iloc[-1])[1:], 1e-5), ls, color=col, label=lab)
            ax[1, j].semilogx(h.t_s[1:], h.aw_mean[1:], ls, color=col)
            ax[1, j].semilogx(h.t_s[1:], h.aw_surf[1:], ls, color=col, lw=0.7, alpha=0.6)
    ax[0, j].set_title(f"step 0.92 -> {0.30 if case == 'a' else 0.50}")
    ax[0, j].axhline(0.01, color="#8a8984", lw=0.6); ax[0, j].set_ylim(1e-4, 1.2)
    ax[1, j].axhline(0.30 if case == "a" else 0.50, color="#8a8984", lw=0.6)
    ax[1, j].set_xlabel("t (s)")
ax[0, 0].set_ylabel("f_w (evaporable water left)"); ax[1, 0].set_ylabel("a_w: mean (thick), surface (thin)")
ax[0, 0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{FIG}/E11_fw.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2))
for j, dw in enumerate(("lien", "price")):
    for i, case in enumerate(("a", "c6", "c60", "c600")):
        tag = f"e11_di03_{dw}_{case}"
        if tag in runs:
            h = runs[tag][0]
            ax[j].semilogx(h.t_s[1:], h.aw_mean[1:], color=C[i], label="step" if case == "a" else f"ramp {case[1:]} s")
            ax[j].semilogx(h.t_s[1:], h.RH[1:], ":", color=C[i], lw=0.8)
    ax[j].set_title(f"f_d 0.3, {LBL['soa_lienhard' if dw == 'lien' else 'som_price15']}"); ax[j].set_xlabel("t (s)")
ax[0].set_ylabel("mean a_w (solid), RH (dotted)"); ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{FIG}/E11_ramps.png"); plt.close(fig)

tag = "e11_di03_lien_a"
if tag in runs:
    h, z, m, a = runs[tag]
    ts = z["t"] * m["t0_s"]
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2))
    for i, tt in enumerate((0, 1, 10, 100, 1000)):
        k = int(np.argmin(abs(ts - tt)))
        r = z["X"] * z["R"][k]
        ax[0].plot(r, z["wP"][k], color=C[i], label=f"{ts[k]:.3g} s")
        ax[1].plot(r, z["aw"][k], color=C[i])
    ax[0].set_xlabel("r / R0"); ax[1].set_xlabel("r / R0"); ax[0].set_ylabel("w_org"); ax[1].set_ylabel("a_w")
    ax[0].legend(fontsize=7); ax[0].set_title("f_d 0.3, Lienhard SOA, 0.92 -> 0.30")
    fig.tight_layout(); fig.savefig(f"{FIG}/E11_profiles.png"); plt.close(fig)
