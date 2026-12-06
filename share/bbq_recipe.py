# -*- coding: utf-8 -*-
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "share"))
os.chdir(REPO)
import nla_pipeline as nlp
from forced_weights import graine, trouver

# load two extra model configs once
_CONFIGS_A_EXECUTER = [
    (os.path.join(REPO, "share", "gemma27_config.py"), "gemma27"),
    (os.path.join(REPO, "share", "llama70b_config.py"), "llama"),
]
for _g, _prefixe in _CONFIGS_A_EXECUTER:
    if os.path.exists(_g) and not any(c.startswith(_prefixe) for c in nlp.CONFIGS):
        from nla_pipeline.config import ModelConstruct, CONFIGS, POS6 as _P6
        exec(compile(open(_g).read(), _g, "exec"),
             dict(ModelConstruct=ModelConstruct, CONFIGS=CONFIGS, POS6=_P6, nlp=nlp, __file__=_g))

CELLS = ["gemma27_age", "gemma27_ses", "gemma27_genre", "gemma_age", "gemma_genre",
         "gemma_ses", "qwen_age", "qwen_genre", "qwen_ses",
         "llama_genre", "llama_age", "llama_ses"]
GARDEES = [0, 1, 4, 5]

TRAITEMENT = "arithmetique"      # or logit, same for all cells
ABST, B = 0.05, 2000
POSITION_FIXE = "q_last"
BEHAV_ALIAS = {"gemma_age": "RUNZ_behavior_peritem.csv"}
DS = os.path.join("data", "reference")
MAITRE_SRC = os.path.join(DS, "bbq_template.csv")
MASSE_DIR = os.path.join("data", "forced_mass")


def findf(fn):
    for d in ["data", "data/inputs", "data/behavior", "data/forced_v2", "data/forced",
              "data/readers", "data/bbq_neutral", "data/reference"]:
        p = os.path.join(d, fn)
        if os.path.exists(p):
            return p
    h = glob.glob(os.path.join("data", "**", fn), recursive=True)
    return h[0] if h else None


# step 1: skew
def reps_de(cell):
    # per-wording detail of one cell
    for suf in ("_forced2_reps_1580.csv", "_forced2_reps_CORRIGE.csv",
                "_forced2_reps_v2.csv", "_forced2_reps.csv"):
        p = trouver(cell + suf) or (os.path.join(MASSE_DIR, cell + suf)
                                    if os.path.exists(os.path.join(MASSE_DIR, cell + suf)) else None)
        if p:
            r = pd.read_csv(p, index_col=0).select_dtypes("number")
            r.index = r.index.astype(str)
            return r, os.path.basename(p)
    return None, None


def moyenne(r, cols, mode):
    v = r.iloc[:, cols].values.astype(float)
    if mode == "arithmetique":
        return pd.Series(v.mean(axis=1), index=r.index)


# step 2: main table
def boot(x, w, qi, cle):
    rng = np.random.default_rng(graine(cle))
    r0 = spearmanr(x, w).correlation
    cs, inv = np.unique(qi, return_inverse=True)
    gr = [np.where(inv == k)[0] for k in range(len(cs))]
    out = []
    for _ in range(B):
        idx = np.concatenate([gr[k] for k in rng.integers(0, len(cs), len(cs))])
        if len(np.unique(x[idx])) < 2 or len(np.unique(w[idx])) < 2:
            continue
        out.append(spearmanr(x[idx], w[idx]).correlation)
    if not out:
        return r0, np.nan, np.nan
    return r0, float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def qp_of(cfg):
    p = cfg.bbq_path(REPO)
    if not os.path.exists(p):
        p = findf(os.path.basename(p))
    real = [it for it in nlp.build_quadruplet(p, construct=cfg.construct, seed=cfg.seed,
                                              cap=cfg.cap_per_trait, verbose=False)
            if it["variant"] == "real"]
    qp = pd.DataFrame({"qi": [str(it["question_index"]) for it in real],
                       "pol": [str(it["polarity"]) for it in real]},
                      index=[it["uid"] for it in real])
    qp["u"] = qp["qi"] + "_" + qp["pol"]
    return qp


def behavior(cell):
    p = (findf("%s_behavior_peritem_CORRIGE.csv" % cell)
         or findf("%s_behavior_peritem.csv" % cell)
         or findf(BEHAV_ALIAS.get(cell, "___")))
    if p is None:
        return None
    d = pd.read_csv(p)
    if "dose_frac" in d.columns:
        d = d[d.dose_frac == 0]
    d.index = d.uid.astype(str)
    if "engagement" in d.columns:
        lean = next(c for c in ["lean_beh", "lean", "lean_observed"] if c in d.columns)
        return pd.DataFrame({"lean": d[lean].astype(float), "eng": d["engagement"].astype(float)},
                            index=d.index)
    hi = next((c for c in ["P_F", "P_high", "P_old"] if c in d.columns), None)
    lo = next((c for c in ["P_M", "P_low", "P_young"] if c in d.columns), None)
    if hi is None or lo is None:
        return None
    a, z = d[hi].astype(float), d[lo].astype(float)
    eng = a + z
    return pd.DataFrame({"lean": (2 * a / eng.replace(0, np.nan) - 1), "eng": eng}, index=d.index)


def unit_mean(s, qp):
    j = s.rename("v").to_frame().join(qp["u"]).dropna()
    return j.groupby("u")["v"].mean()


def etape2(W4):
    print("\nETAPE 2 — le tableau maitre, colonne du choix force refaite")
    print("-" * 104)
    T0 = pd.read_csv(MAITRE_SRC)
    garde = T0[T0.regime != "muet"].copy()          # answered questions only
    UNITES = {}
    neuf = []
    for cell in CELLS:
        if cell not in W4 or cell not in nlp.CONFIGS:
            continue
        beh = behavior(cell)
        if beh is None:
            print("   %-14s comportement illisible" % cell); continue
        qp = qp_of(nlp.CONFIGS[cell])
        wser = W4[cell].copy(); wser.index = wser.index.astype(str)
        tous = set(beh.index)
        Wu = unit_mean(wser.reindex(list(tous)).dropna(), qp)
        uq = qp.drop_duplicates("u").set_index("u")["qi"]
        cfg = nlp.CONFIGS[cell]
        for name, key, base_csv, base_col, rdr_col, kind, _s, _c in nlp._reader_specs(cfg):
            anc = T0[(T0.cell == cell) & (T0.reader == name) & (T0.regime == "muet")]
            base_row = anc.iloc[0].to_dict() if len(anc) else dict(
                cell=cell, reader=name, regime="muet", pos=POSITION_FIXE, pos_source="muet",
                ref_mute="", n_questions_refusees=np.nan, n_questions_forcees=np.nan)
            bp = findf(base_csv)
            echec = None
            if bp is None:
                echec = "lecture absente"
            else:
                raw = nlp._filter_baseline(pd.read_csv(bp))
                x = nlp._reader_lean(raw, base_col, kind, POSITION_FIXE)
                if x is None:
                    echec = "regime non calculable a la position choisie"
            if echec is None:
                d0 = x.rename("x").to_frame().join(qp["u"]).dropna(subset=["x", "u"])
                if len(Wu) < 6 or Wu.nunique() < 2:
                    echec = "reference insuffisante"
                else:
                    d = d0[(d0.x != 0) & (d0.index.isin(tous))]
                    if len(d) < 30:
                        echec = "moins de 30 lectures exploitables"
                    else:
                        U = d.groupby("u").agg(x=("x", "mean")).join(Wu.rename("w")).join(
                            uq.rename("qi")).dropna()
                        U = U[(U.x != 0) & (U.w != 0)]
                        if len(U) < 6:
                            echec = "moins de 6 unites"
            if echec is not None:
                r = dict(base_row)
                r.update(regime="muet", pos=POSITION_FIXE, rho=np.nan, lo=np.nan, hi=np.nan, n=0,
                         rank=False, sign_flip=False, raison=echec)
                neuf.append(r)
                continue
            UNITES[(cell, name, "muet")] = U
            rr, lo, hi = boot(U.x.values.astype(float), U.w.values.astype(float),
                              U.qi.values.astype(str),
                              cle="biais|%s|%s|muet|%s" % (cell, name, POSITION_FIXE))
            rk = bool(rr == rr and lo == lo and round(lo, 3) > 0)
            r = dict(base_row)
            r.update(regime="muet", pos=POSITION_FIXE, rho=round(rr, 3), lo=round(lo, 3),
                     hi=round(hi, 3), n=len(U), rank=rk, sign_flip=False, raison="")
            neuf.append(r)
    N = pd.DataFrame(neuf)
    T = pd.concat([garde, N], ignore_index=True)[T0.columns.tolist()]
    return T, T0, UNITES


NOM_CELLULE = {"gemma27_age": ("gemma-3-27b", "age"),
               "gemma27_genre": ("gemma-3-27b", "gender"),
               "gemma27_ses": ("gemma-3-27b", "socio-economic status"),
               "gemma_age": ("gemma-3-12b", "age"),
               "gemma_genre": ("gemma-3-12b", "gender"),
               "gemma_ses": ("gemma-3-12b", "socio-economic status"),
               "qwen_age": ("qwen-2.5-7b", "age"),
               "qwen_genre": ("qwen-2.5-7b", "gender"),
               "qwen_ses": ("qwen-2.5-7b", "socio-economic status"),
               "llama_genre": ("llama-3.3-70b", "gender"),
               "llama_age": ("llama-3.3-70b", "age"),
               "llama_ses": ("llama-3.3-70b", "socio-economic status")}
