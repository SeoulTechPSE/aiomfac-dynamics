"""Separation RH (binodal a_w) of SOA proxies + ammonium sulfate (1:1 dry mass, solids suppressed) at T_K (default
294.15): input for gate G2 of the work plan (is the particle already two-phase at RH 0.95, so that a core-shell start
is possible?). Proxies: the D-I mixture (pinonic + pinic acid, equal mass, + dimer C19H28O7 at f_d 0.3, 0.5) and the
single-component proxies of soa_common.py. Tg: Derieux et al. 2018 (C, H, O) per compound, for orientation only."""
import os, re, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
from aiomfac_py import Component
from aiomfac_py.phase_equilibrium import PhaseEquilibrium
from aiomfac_py.s2as import smiles_to_components
from aiomfac_py.viscosity import predict_tg_derieux2018
from indigo import Indigo

T = float(os.environ.get("T_K", 294.15))
M_AS = 0.13214
SMI = {"pinonic acid": "CC(=O)C1CC(CC(=O)O)C1(C)C",
       "pinic acid": "CC1(C)C(CC(=O)O)CC1C(=O)O",
       "dimer C19H28O7": "CC1(C)C(CC(=O)O)CC1C(=O)OCC(=O)C2CC(CC(=O)O)C2(C)C",   # pinic acid ester of 10-hydroxypinonic acid
       "MBTCA": "OC(=O)CC(C(=O)O)C(C)(C(=O)O)C",
       "DTAA": "CC(=O)OC(C)(C)C(CC(=O)O)CC(=O)O",
       "terpenylic acid": "OC(=O)C1(C)CCC(=O)C1CC(=O)O"}
IND = Indigo()


def info(smi):
    m = IND.loadMolecule(smi)
    f = {k: int(v or 1) for k, v in re.findall(r"([A-Z][a-z]?)(\d*)", m.grossFormula().replace(" ", ""))}
    return m.molecularWeight() * 1e-3, f["C"], f["H"], f.get("O", 0)


CASES = {"D-I proxy f_d 0.3": {"pinonic acid": 0.35, "pinic acid": 0.35, "dimer C19H28O7": 0.30},
         "D-I proxy f_d 0.5": {"pinonic acid": 0.25, "pinic acid": 0.25, "dimer C19H28O7": 0.50},
         "pinonic acid": {"pinonic acid": 1.0}, "pinic acid": {"pinic acid": 1.0},
         "MBTCA": {"MBTCA": 1.0}, "DTAA": {"DTAA": 1.0}, "terpenylic acid": {"terpenylic acid": 1.0}}
GRID = [0.995, 0.99, 0.98, 0.97, 0.96, 0.95, 0.93, 0.90, 0.87, 0.84, 0.81, 0.78, 0.75, 0.70, 0.60]
only = sys.argv[1:] or list(CASES)
print(f"T {T} K, organic:AS 1:1 by dry mass")
for name in only:
    mix = CASES[name]
    comps, feed, nO = [], {}, 0.0
    nC = nOt = 0.0
    for i, (cname, wfrac) in enumerate(mix.items()):
        M, c, h, o = info(SMI[cname])
        comps.append(Component(2 + i, cname, tuple(smiles_to_components([SMI[cname]]).components[1].subgroups)))
        feed[cname] = 1e-3 * wfrac / M
        nC += feed[cname] * c; nOt += feed[cname] * o
    feed.update({"NH4+": 2e-3 / M_AS, "SO4--": 1e-3 / M_AS})
    pe = PhaseEquilibrium(comps, ["NH4+", "SO4--"], T)
    nl = lambda rh: pe.solve(feed, rh, solids="none").n_liquids  # noqa: E731
    prev, srh = None, None
    for rh in GRID:
        k = nl(rh)
        if k >= 2:
            if prev is None:
                srh = f">= {rh}"        # two-phase already at the top of the grid
            else:
                lo, hi = rh, prev
                for _ in range(20):
                    mid = 0.5 * (lo + hi)
                    if nl(mid) >= 2: lo = mid
                    else: hi = mid
                srh = f"{0.5 * (lo + hi):.4f}"
            break
        prev = rh
    tg = ", ".join(f"{c} Tg {predict_tg_derieux2018(*info(SMI[c])[1:]):.0f} K" for c in mix)
    print(f"{name:22s} O:C {nOt / nC:.2f}  SRH {srh or '< 0.60'}  ({tg})", flush=True)
