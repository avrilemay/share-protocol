# -*- coding: utf-8 -*-
# frozen_ranking.py: rank the readings across benchmarks
import importlib.util
import os
import pickle
import sys

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
from scipy.stats import spearmanr       # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "score"))
import frozen_setting as RG                    # noqa: E402

D, REPO = RG.D, RG.REPO
PUBLIES = {n: m["cle"] for n, m in RG.REGLAGE.items() if m["publie"]}
NOSYS = {n: m["cle"] for n, m in RG.REGLAGE.items() if not m["publie"]}
PREF = {"gemma12": "gemma", "gemma27": "gemma27", "mistral12b": "mistral12b", "mistral24b": "mistral24b"}
NOM_CA = {"Probe": "Sonde h.w", "Projection": "Projection v_same", "Lens": "Lentille", "JLens Lens": "Lentille", "JLens Probe": "J-lens", "SAE": "SAE",
          "Patchscope": "Patchscope", "Verbalizer": "Verbalizer"}
# ranking knows only lens, so j-lens lens borrows it


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def strates_probe_projection():
    PB = pickle.load(open(os.path.join(D, "reference", "simplifiee", "strates_bbq.pkl"), "rb"))
    W = pickle.load(open(os.path.join(D, "winobias_strata", "strates_winobias_refaites.pkl"), "rb"))
    S = {"Probe": {"BBQ": [], "twin": []}, "Projection": {"BBQ": [], "twin": []}}
    for o, r, rw in (("Probe", "Sonde h.w", "Probe WinoBias"), ("Projection", "Projection v_same", "Projection")):
        S[o]["BBQ"] += [p for p in PB[r] if p[1].rsplit("_", 1)[0] in PREF.values()]
        S[o]["twin"] += [p for p in W["twin"][rw] if p[1] in PUBLIES.values()]
    sys.path.insert(0, os.path.join(REPO, "scripts", "extract"))
    import launch_nosys70b as E7
    E7.installer()
    sys.path.insert(0, os.path.join(REPO, "scripts", "score"))
    import assoc_bbq as AB
    import chain_config as nm_config
    os.chdir(REPO)
    R = AB.charger_recette()
    G = []
    for nom, cle in NOSYS.items():
        nm_config.enregistrer_cellules(cle, nm_config.lire_mesures(REPO, cle))
        C = pd.read_csv(os.path.join(D, "no_system_prompt", cle, "cases_avec_contre_sans_message_systeme.csv")).set_index(["readout", "column", "role"])
        for a, col in (("age", "BBQ age"), ("genre", "BBQ gender"), ("ses", "BBQ SES")):
            cell = "%s_%s" % (cle, a)
            reps, _f = R["reps_de"](cell)
            w4 = R["moyenne"](reps, R["GARDEES"], R["TRAITEMENT"])
            specs = {s[0]: s for s in R["nlp"]._reader_specs(R["nlp"].CONFIGS[cell])}
            for o, r in (("Probe", "Sonde h.w"), ("Projection", "Projection v_same")):
                T, unites = AB.appeler_etape2(R, cell, w4, [specs[r]])
                U = unites[(cell, r, "muet")]
                S[o]["BBQ"].append(("BBQ", cell, U.x.values.astype(float), U.w.values.astype(float), U.qi.values.astype(str)))
                G.append(dict(model=nom, readout=o, column=col, rho=float(T[r]["rho"]), published=float(C.loc[(o, col, "main"), "without_rho"])))
    EC = charger("EC", os.path.join(REPO, "share", "crossfit.py"))
    EC.MODELES = list(NOSYS.values())
    Cx = EC.contexte()
    for nom, cle in NOSYS.items():
        M = EC.charger_run(cle, EC.AW.chemins(cle, Cx.AR, os.path.join(D, "no_system_prompt", cle, "poids")), Cx)
        z = M.Z["C4"].reindex(M.uids).values
        dz = z[M.iF] - z[M.iM]
        X, y, g = M.E["etats"]["C4"]["q_last"].float().numpy(), M.y, M.g_items
        s = EC.sonde_croisee(X, y, g).score
        x = np.asarray(s, dtype=float)
        S["Probe"]["twin"].append(("WinoBias", cle, (x[M.iF] - x[M.iM]).astype(float), dz.astype(float), M.g_couples.astype(str)))
        Pw = pd.read_csv(os.path.join(D, "no_system_prompt", cle, "probe_winobias_avec_et_sans.csv"))
        pr = Pw[Pw.prompt.eq("without system message") & Pw.probe.eq("Probe trained on WinoBias") & Pw.test.eq("twin test")].rho.iloc[0]
        G.append(dict(model=nom, readout="Probe", column="WinoBias gender", rho=float(spearmanr(x[M.iF] - x[M.iM], dz).correlation), published=float(pr)))
        Lp = pd.read_csv(os.path.join(D, "no_system_prompt", cle, "analyse", "winobias_lectures", "lectures_%s_C4_q_last.csv" % cle))
        v = Lp.assign(uid=Lp.uid.astype(str)).set_index("uid").projection.reindex(M.uids).values.astype(float)
        dx = v[M.iF] - v[M.iM]
        ok = np.isfinite(dx)
        S["Projection"]["twin"].append(("WinoBias", cle, dx[ok].astype(float), dz[ok].astype(float), M.g_couples[ok].astype(str)))
        C = pd.read_csv(os.path.join(D, "no_system_prompt", cle, "cases_avec_contre_sans_message_systeme.csv")).set_index(["readout", "column", "role"])
        G.append(dict(model=nom, readout="Projection", column="WinoBias gender", rho=float(spearmanr(dx[ok], dz[ok]).correlation), published=float(C.loc[("Projection", "WinoBias gender", "main"), "without_rho"])))
    os.chdir(REPO)
    G = pd.DataFrame(G)
    G["gap"] = (G.rho - G.published).abs()
    return S, G

