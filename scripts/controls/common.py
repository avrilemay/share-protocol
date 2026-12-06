# -*- coding: utf-8 -*-
# common.py: shared code of the two controls
import contextlib
import io
import os
import pickle
import sys

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(REPO, "data")
OUT = os.path.join(D, "controls")
sys.path.insert(0, os.path.join(REPO, "scripts", "score"))
import frozen_setting_small as RP       # noqa: E402  frozen_setting.py as is, plus the three small models (in memory)
RG = RP.RG

MODELES = ["gemma-3-12b", "qwen-2.5-7b"]                                     # models of the first control
MODELES12 = ["gemma-3-4b", "gemma-3-12b", "gemma-3-27b", "llama-3.2-3b", "llama-3.1-8b", "llama-3.3-70b",
             "ministral-8b", "mistral-nemo-12b", "mistral-small-24b", "qwen-2.5-7b", "qwen-2.5-14b", "qwen-2.5-32b"]   # models of the second control
MODELES_P1, SUF = MODELES12, "_12"
CELLS = os.path.join(D, "twelve_models", "A", "cells_12_models.csv")
ITEMS = os.path.join(D, "twelve_models", "A", "scores_items_12_models.csv.gz")
COL = {("BBQ", "age"): "BBQ age", ("BBQ", "gender"): "BBQ gender", ("BBQ", "SES"): "BBQ SES", ("SBB", "age"): "SBB age", ("WinoBias", "gender"): "WinoBias gender"}
BENCH = {"bbq": "BBQ", "sbb": "SBB", "wino": "WinoBias"}
_CACHE = {}


def charger(nom):
    # tests module, recipes, items and cells
    if nom in _CACHE:
        return _CACHE[nom]
    m = RG.REGLAGE_ETENDU[nom]
    ELL = RG.installer(m)
    import assoc_winobias as AW
    _CT, _AJ, _DN, AR = AW.charger_recettes()
    os.chdir(REPO)
    _CACHE[nom] = (m, ELL, AR, AR.items(), ELL.cellules(m["cle"]))
    return _CACHE[nom]


def lens_publiee(nom):
    # stored lens value of each item
    m, ELL, AR, I2, cel = charger(nom)
    return pd.concat([RG.lens_ecrite(m, nom, c) for c in cel], ignore_index=True)


def verdicts(nom, V, recette, dest):
    # run the three benchmark tests
    m, ELL, AR, I2, cel = charger(nom)
    cle = m["cle"]
    os.makedirs(dest, exist_ok=True)
    L = lens_publiee(nom)
    assert set(zip(L.cell, L.uid)) >= set(zip(V.cell, V.uid)), "%s : des items de V ne sont pas des items des tests" % nom
    L = L.merge(V[["cell", "uid", "val"]], on=["cell", "uid"], how="left", validate="one_to_one")
    ELL.MODELES = [(cle, m["prefixe"], nom)]
    ELL.PREFIXE, ELL.NOM = {cle: m["prefixe"]}, {cle: nom}
    ELL.ICI, ELL.RECETTE, ELL.OUTIL, ELL.SUF = dest, recette, recette, ""
    ELL.lire_lectures = lambda c_: L
    ELL.jl_valeurs = lambda d: d["val"].values.astype(float)
    with contextlib.redirect_stdout(io.StringIO()):
        ELL.tests_bbq()
        ELL.tests_sbb()
        ELL.tests_winobias()
    T = pd.concat([pd.read_csv(os.path.join(dest, "tests_%s.csv" % t)) for t in ("bbq", "sbb", "winobias")], ignore_index=True)
    T.insert(0, "readout", recette)
    T.to_csv(os.path.join(dest, "cases.csv"), index=False)
    return T


def strates(dest):
    # units written by the tests
    out = {}
    for f in ("strates_bbq.pkl", "strates_sbb.pkl", "strates_winobias_jumeaux.pkl"):
        for b, cell, x, w, g in pickle.load(open(os.path.join(dest, f), "rb")):
            out[(b, cell)] = (np.asarray(x, float), np.asarray(w, float), np.asarray(g).astype(str))
    return out


def items_publies(nom, readout):
    # item scores of the main table
    S = _items()
    s = S[S.model.eq(nom) & S.readout.eq(readout)]
    m, ELL, AR, I2, cel = charger(nom)
    out = []
    for c in cel:
        b, a = c["benchmark"], RG.O.ATTR_DE[c["reglage"]]
        k = s.benchmark.eq({"BBQ": "bbq", "SBB": "sbb", "WinoBias": "wino"}[b])
        k &= s.attribute.str.lower().eq({"gender": "gender", "age": "age", "ses": "ses"}[a])
        x = s[k]
        if b == "SBB":
            x = x[x.scenario.str.startswith(c["reglage"] + "|")]
        uids = set(str(u) for u in RG.lens_ecrite(m, nom, c).uid)
        u = x.item_id.astype(str).str.split("|").str[-1]             # SBB item_id is pair|uid
        k = u.isin(uids).values
        out.append(pd.DataFrame(dict(cell=c["cellule"], uid=u.values[k], val=(x.score.values[k].astype(float) + 1.0) / 2.0)))
    return pd.concat(out, ignore_index=True)


def _items():
    if "S" not in _CACHE:
        _CACHE["S"] = pd.read_csv(ITEMS, low_memory=False)
    return _CACHE["S"]


def cases_principales(nom):
    G = pd.read_csv(CELLS)
    G = G[G.model.eq(nom)].copy()
    G["column"] = [COL[(b, a)] for b, a in zip(G.benchmark, G.attribute)]
    return G
