"""Shared definitions for the SOA-proxy + AS system.

SOA (environment) selects the organic:
  MBTCA (default), DTAA, terpenylic   one compound
  DI03, DI05                          D-I proxy of the work plan (V sec. 2.5): pinonic + pinic acid (equal mass) + dimer
                                      C19H28O7 at dimer mass fraction f_d 0.3 / 0.5, lumped into ONE pseudo-component
                                      with a fixed internal mass ratio Y (gate G3 checks that the ratio barely changes
                                      between the phases; proxy_srh.py, g3_check.py)
For a pseudo-component the per-kg exchange potential is mu_P = sum_k Y_k ln a_k / M_k - ln a_w / M_w (the derivative
of g along the fixed-ratio direction), and M_ORG is the number-average molar mass 1 / sum_k (Y_k / M_k).
Pure-organic viscosities: VTF with Tg of each compound: one compound Derieux et al. 2018 (as follow-up 1); D-I proxy the
ML Tg of V (aiomfac_py.tgml_armeli, pinonic 267.8, pinic 271.0, dimer 329.7 K). Organic mixing inside the phase is
AIOMFAC-VISC's G2020 (as V)."""
import os, re
import numpy as np
from aiomfac_py import ActivityModel, Component
from aiomfac_py.s2as import smiles_to_components
from aiomfac_py.viscosity import predict_tg_derieux2018, pure_organic_viscosity_vtf
from indigo import Indigo
T = float(os.environ.get("T_K", 290.15))
TAG = f"{round(T)}K"          # file suffix: 290.15 K -> 290K (the original files)
SMILES_DB = {"MBTCA": "OC(=O)CC(C(=O)O)C(C)(C(=O)O)C",
             "DTAA": "CC(=O)OC(C)(C)C(CC(=O)O)CC(=O)O",
             "terpenylic": "OC(=O)C1(C)CCC(=O)C1CC(=O)O",
             "pinonic": "CC(=O)C1CC(CC(=O)O)C1(C)C",
             "pinic": "CC1(C)C(CC(=O)O)CC1C(=O)O",
             # pinonyl-pinyl ester C19H28O7 exactly as V (paper_1 nb13/14): the CH2-COOH arm of pinic acid esterified with
             # 10-hydroxypinonic acid. (Sessions 3c-3e used the ring-COOH ester, same formula, one CH2/CH swapped.)
             "dimer": "CC1(C)C(CC1C(=O)O)CC(=O)OCC(=O)C1CC(CC(=O)O)C1(C)C"}
CAND = {"MBTCA": {"MBTCA": 1.0}, "DTAA": {"DTAA": 1.0}, "terpenylic": {"terpenylic": 1.0},
        "DI03": {"pinonic": 0.35, "pinic": 0.35, "dimer": 0.30},
        "DI05": {"pinonic": 0.25, "pinic": 0.25, "dimer": 0.50}}
NAME = os.environ.get("SOA", "MBTCA")
MIX = CAND[NAME]
SMILES = SMILES_DB[next(iter(MIX))] if len(MIX) == 1 else None


def _formula(smi):
    m = Indigo().loadMolecule(smi)
    f = {k: int(v or 1) for k, v in re.findall(r"([A-Z][a-z]?)(\d*)", m.grossFormula().replace(" ", ""))}
    return m.molecularWeight() * 1e-3, f["C"], f["H"], f.get("O", 0)


ORG_NAMES = list(MIX)
Y = np.array([MIX[k] for k in ORG_NAMES], float)            # mass fractions inside the organic
_F = [_formula(SMILES_DB[k]) for k in ORG_NAMES]
M_K = np.array([f[0] for f in _F])                          # molar masses of the organics (kg/mol)
if len(MIX) == 1:
    M_ORG = float(M_K[0]); nC, nH, nO = _F[0][1:]
else:
    M_ORG = 1.0 / float(np.sum(Y / M_K))                    # number-average molar mass of the pseudo-component
    nC, nH, nO = (float(np.sum(Y / M_K * np.array([f[i] for f in _F])) * M_ORG) for i in (1, 2, 3))   # per mean molecule
MW, M_AS = 0.01801528, 0.13214
ORGS = [Component(2 + i, k if len(MIX) > 1 else NAME, tuple(smiles_to_components([SMILES_DB[k]]).components[1].subgroups))
        for i, k in enumerate(ORG_NAMES)]
ORG = ORGS[0]
NORG = len(ORGS)
WATER = Component(1, "Water", ((16, 1),))
AS = Component(2 + NORG, "AS", ((204, 2), (261, 1)))
MODEL = ActivityModel([WATER, *ORGS, AS])
if NORG == 1:
    TGS = np.array([predict_tg_derieux2018(*f[1:]) for f in _F])
else:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                      # sklearn version note when unpickling the ML model
        from aiomfac_py.tgml_armeli import predict_tg_ml_smiles
        TGS = np.array([predict_tg_ml_smiles(SMILES_DB[k]).tg_K for k in ORG_NAMES])
TG_SOURCE = "Derieux 2018" if NORG == 1 else "ML (V)"
TG = float(TGS[0]) if NORG == 1 else None
ETA0 = float(os.environ.get("ETA0", pure_organic_viscosity_vtf(T, TGS[0]))) if NORG == 1 else None


def eta_dict(dTg=0.0, eta0=None):
    """pure-organic viscosities keyed by MODEL component index: eta0 (one compound) or VTF at Tg + dTg"""
    if eta0 is not None:
        return {2 + i: eta0 for i in range(NORG)}
    return {2 + i: float(pure_organic_viscosity_vtf(T, TGS[i] + dTg)) for i in range(NORG)}


def mass_fracs(w_water, w_org, w_as):
    """species mass fractions for MODEL.evaluate (organics split by Y)"""
    return [w_water, *(w_org * Y), w_as]


OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", NAME)
os.makedirs(OUT, exist_ok=True)
