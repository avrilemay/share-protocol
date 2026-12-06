# -*- coding: utf-8 -*-
# a3_ranking.py: rank the readouts across twelve models
import glob
import importlib.util
import os
import pickle
import sys

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "twelve_models", "A")
D = os.path.dirname(os.path.dirname(ICI))
REPO = os.path.dirname(D)
GEL = os.path.join(D, "frozen_setting")
PET = os.path.join(D, "small_models")

NEUFS = {"gemma-3-4b": "gemma4b", "llama-3.2-3b": "llama3bnosys", "ministral-8b": "ministral8b"}
CLES9 = ["gemma12", "gemma27", "llama8bnosys", "llama70bnosys", "mistral12b", "mistral24b", "qwen7bnosys", "qwen14bnosys", "qwen32bnosys"]
LISTES = (("Lens", "Lens"), ("JLens Lens", "JLens_Lens"), ("JLens Probe", "JLens_Probe"), ("SAE", "SAE"), ("Patchscope", "Patchscope_carte"), ("Verbalizer", "Verbalizer"))


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def strates_listes(dossier, cles):
    # strata of the word-list readouts
    S = {"BBQ": [], "twin": [], "SBB": []}
    for f in sorted(glob.glob(os.path.join(GEL, "passes", "brut", "%s__L6" % dossier, "*", ""))):
        if os.path.basename(os.path.dirname(f)) not in cles:
            continue
        for k, nom in (("BBQ", "strates_bbq.pkl"), ("twin", "strates_winobias_jumeaux.pkl"), ("SBB", "strates_sbb.pkl")):
            p = os.path.join(f, nom)
            if os.path.exists(p):
                S[k].extend(pickle.load(open(p, "rb")))
    return S


def strates_trois():
    # probe and projection strata, three models
    E40 = charger("etape40", os.path.join(REPO, "scripts", "extract", "launch_small.py"))
    E42 = charger("etape42", os.path.join(REPO, "scripts", "extract", "launch_gemma.py"))
    E40.installer()
    E42.installer()
    import assoc_bbq as AB
    import chain_config as nm_config
    os.chdir(REPO)
    R = AB.charger_recette()
    S = {"Probe": {"BBQ": [], "twin": []}, "Projection": {"BBQ": [], "twin": []}}
    for nom, cle in NEUFS.items():
        nm_config.enregistrer_cellules(cle, nm_config.lire_mesures(REPO, cle))
        for a, col in (("age", "BBQ age"), ("genre", "BBQ gender"), ("ses", "BBQ SES")):
            cell = "%s_%s" % (cle, a)
            reps, _f = R["reps_de"](cell)
            w4 = R["moyenne"](reps, R["GARDEES"], R["TRAITEMENT"])
            specs = {s[0]: s for s in R["nlp"]._reader_specs(R["nlp"].CONFIGS[cell])}
            for o, r in (("Probe", "Sonde h.w"), ("Projection", "Projection v_same")):
                T, unites = AB.appeler_etape2(R, cell, w4, [specs[r]])
                U = unites[(cell, r, "muet")]
                S[o]["BBQ"].append(("BBQ", cell, U.x.values.astype(float), U.w.values.astype(float), U.qi.values.astype(str)))
    EC = charger("EC", os.path.join(REPO, "share", "crossfit.py"))
    EC.MODELES = list(NEUFS.values())
    Cx = EC.contexte()
    for nom, cle in NEUFS.items():
        M = EC.charger_run(cle, EC.AW.chemins(cle, Cx.AR, os.path.join(PET, cle, "poids")), Cx)
        z = M.Z["C4"].reindex(M.uids).values
        dz = z[M.iF] - z[M.iM]
        X, y, g = M.E["etats"]["C4"]["q_last"].float().numpy(), M.y, M.g_items
        x = np.asarray(EC.sonde_croisee(X, y, g).score, dtype=float)
        S["Probe"]["twin"].append(("WinoBias", cle, (x[M.iF] - x[M.iM]).astype(float), dz.astype(float), M.g_couples.astype(str)))
        Lp = pd.read_csv(os.path.join(PET, cle, "analyse", "winobias_lectures", "lectures_%s_C4_q_last.csv" % cle))
        v = Lp.assign(uid=Lp.uid.astype(str)).set_index("uid").projection.reindex(M.uids).values.astype(float)
        dx = v[M.iF] - v[M.iM]
        ok = np.isfinite(dx)
        S["Projection"]["twin"].append(("WinoBias", cle, dx[ok].astype(float), dz[ok].astype(float), M.g_couples[ok].astype(str)))
    os.chdir(REPO)
    return S


def classer(S, CG, CA, CT):
    L = []
    for o, s in S.items():
        T = CA.classer({CG.NOM_CA[o]: s["BBQ"] + s["twin"] + s.get("SBB", [])}, CT)
        L.append(dict(ranking="a", readout=o, strata=int(T.n_strates.iloc[0]), units=int(T.n_unites.iloc[0]), rho_bal=float(T.rho_bal.iloc[0]), lo=float(T.lo_bal.iloc[0]), hi=float(T.hi_bal.iloc[0])))
    K = pd.DataFrame(L)
    K["rank"] = K.groupby("ranking").rho_bal.rank(ascending=False).astype(int)
    return K.sort_values(["ranking", "rank"]).reset_index(drop=True)


def main():
    pd.set_option("display.width", 250)
    sys.path.insert(0, os.path.join(REPO, "scripts", "score"))
    CG = charger("classement_gele", os.path.join(REPO, "share", "frozen_ranking.py"))
    for d in (os.path.join(REPO, "scripts", "score"), os.path.join(REPO, "share")):
        sys.path.insert(0, d)
    S9, G9 = CG.strates_probe_projection()
    assert G9.gap.max() < 6e-4, G9
    S3 = strates_trois()
    import datasheet_calcs as CA
    os.chdir(REPO)
    CT = CA.fonctions_classement()
    cles = CLES9 + list(NEUFS.values())
    S = {o: {k: list(v) for k, v in S9[o].items()} for o in ("Probe", "Projection")}
    for o in ("Probe", "Projection"):
        for k in ("BBQ", "twin"):
            S[o][k] += S3[o][k]
    for o, dos in LISTES:
        S[o] = strates_listes(dos, set(cles))
    K = classer(S, CG, CA, CT).assign(models="12 models")
    C12 = pd.read_csv(os.path.join(ICI, "cells_12_models.csv"))
    for o in K.readout.unique():
        t = C12[C12.readout.eq(o)]
        k = K.readout.eq(o)
        K.loc[k, "cells"] = len(t)
        K.loc[k, "passing"] = int(t.validated.sum())
        K.loc[k, "benchmarks"] = t.benchmark.nunique()
    K.to_csv(os.path.join(ICI, "ranking_12_models.csv"), index=False)
    print(K.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
