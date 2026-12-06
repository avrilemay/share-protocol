# -*- coding: utf-8 -*-
# winobias_strata.py: gather strata and cells of the nine models
import importlib.util
import os
import pickle
import sys

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "winobias_strata")
REPO = os.path.dirname(os.path.dirname(ICI))
D = os.path.join(REPO, "data")
ESP = os.path.join(D, "input_cells")
XCF = os.path.join(D, "winobias_probe")
MODELES = [("gemma27", "gemma-3-27b"), ("gemma12", "gemma-3-12b"), ("qwen32b", "qwen-2.5-32b"), ("qwen14b", "qwen-2.5-14b"), ("qwen", "qwen-2.5-7b"), ("llama70b", "llama-3.3-70b"),
           ("llama8b", "llama-3.1-8b"), ("mistral24b", "mistral-small-24b"), ("mistral12b", "mistral-nemo-12b")]
ORDRE = [n for _c, n in MODELES]
OUTILS = ["Probe", "Projection", "Lens", "J-lens", "Sparse autoencoder", "Patchscope", "Verbalizer"]
COLONNES = ["BBQ age", "BBQ gender", "BBQ SES", "SBB age", "WinoBias gender"]
SANS_SBB = ("Probe", "Projection")                                   # left out of sbb


def ecrire(T, fichier):
    T.to_csv(os.path.join(ICI, fichier), index=False)
    print("ecrit %s (%d lignes)" % (os.path.relpath(os.path.join(ICI, fichier), REPO), len(T)), flush=True)


def ecrire_pkl(nom, objet):
    with open(os.path.join(ICI, nom), "wb") as fh:
        pickle.dump(objet, fh)


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def strates():
    XC = charger("xcf", os.path.join(REPO, "share", "crossfit.py"))
    AW = XC.AW
    C = XC.contexte()
    S = pd.read_csv(os.path.join(XCF, "scores", "etapeB_scores_par_item.csv"))
    S = S[S.setting.eq("main")].assign(uid=lambda x: x.uid.astype(str))
    out = {"twin": {}, "assoc": {}}
    lignes = []
    for cle, nom in MODELES:
        ch = AW.chemins(cle, C.AR, AW.POIDS)
        M = XC.charger_run(cle, ch, C)
        s = S[S.model_key.eq(cle)].set_index("uid").probe_winobias_crossfit.reindex(M.uids)
        assert s.notna().all() and len(s) == 1418, cle
        z = M.Z["C4"].reindex(M.uids).values
        dz = z[M.iF] - z[M.iM]
        tj = XC.twin_run(M, "C4", XC.par_le_disque(M, "Probe", s.values, C), "Probe", C)
        ta = XC.assoc_run(M, "C4", s.values, C)
        for test, t in (("twin", tj), ("association", ta)):
            lignes.append(dict(model=nom, model_key=cle, test=test, rho=t["rho"], lo=t["lo"], hi=t["hi"], n=int(t["n"]), validated=bool(t["valide"])))
        x = s.values.astype(float)
        out["twin"].setdefault("Probe WinoBias", []).append(("WinoBias", cle, (x[M.iF] - x[M.iM]).astype(float), dz.astype(float), M.g_couples.astype(str)))
        vu = M.W.w["C4"].reindex(M.uids).groupby(M.unite).mean()
        o = pd.Series(x, index=M.uids)
        xu = o.groupby(M.unite.reindex(o.index)).mean()
        k = xu.index.intersection(vu.index)
        assert len(k) == int(ta["n"]), (cle, len(k), ta["n"])
        out["assoc"].setdefault("Probe WinoBias", []).append(("WinoBias", cle, xu[k].values.astype(float), vu[k].values.astype(float), M.grappe_u[k].values.astype(str)))
        Lp, _f = XC.lectures_publiees(cle, "C4", "q_last")
        Lp = Lp.reindex(M.uids)
        for outil, col in (("Probe", "sonde"), ("Projection", "projection"), ("J-lens", "jlens")):
            v = Lp[col].values.astype(float)
            dx = v[M.iF] - v[M.iM]
            ok = np.isfinite(dx)
            out["twin"].setdefault(outil, []).append(("WinoBias", cle, dx[ok].astype(float), dz[ok].astype(float), M.g_couples[ok].astype(str)))
        print("   %-10s Probe WinoBias : jumeaux %+.3f [%+.3f, %+.3f], association %+.3f [%+.3f, %+.3f]" % (cle, tj["rho"], tj["lo"], tj["hi"], ta["rho"], ta["lo"], ta["hi"]), flush=True)
    ecrire(pd.DataFrame(lignes), "probe_winobias_C4.csv")
    ecrire_pkl("strates_winobias_refaites.pkl", out)


def cases():
    C = pd.read_csv(os.path.join(ESP, "cells.csv"))
    C = C[C.readout.isin(OUTILS)]
    P = pd.read_csv(os.path.join(ICI, "probe_winobias_C4.csv")).set_index(["model", "test"])
    lig = []
    for r in C.itertuples():
        b = dict(model=r.model, column=r.column, readout=r.readout, test=r.test, rho=r.norule_rho, lo=r.norule_lo, hi=r.norule_hi, n_units=int(r.norule_n), validated=bool(r.norule_validated),
                 before_mass_rule_rho=r.rule_rho, before_mass_rule_validated=bool(r.rule_validated), changed_by="")
        if abs(r.norule_rho - r.rule_rho) > 0 or int(r.norule_n) != int(r.rule_n):
            b["changed_by"] = "decision 1 (no mass rule)"
        if r.column == "SBB age" and r.readout in SANS_SBB:
            lig.append(dict(b, role="annex", test="association across scenarios, BBQ direction transferred to SBB", changed_by="decision 3 (moved to the annex)"))
        elif r.column == "WinoBias gender" and r.readout == "Probe":
            t = "twin" if r.role == "main" else "association"
            p = P.loc[(r.model, t)]
            lig.append(dict(b, role=r.role, rho=p.rho, lo=p.lo, hi=p.hi, n_units=int(p.n), validated=bool(p.validated), changed_by="decision 2 (Probe trained on WinoBias)",
                            before_probe_rho=r.norule_rho, before_probe_validated=bool(r.norule_validated)))
            lig.append(dict(b, role="annex", test="%s, BBQ gender Probe transferred to WinoBias" % r.test, changed_by="decision 2 (moved to the annex)"))
        else:
            lig.append(dict(b, role=r.role))
    A = pd.DataFrame(lig)
    A["o_m"], A["o_c"], A["o_o"] = A.model.map(ORDRE.index), A.column.map(COLONNES.index), A.readout.map(OUTILS.index)
    A = A.sort_values(["role", "o_c", "o_m", "o_o", "test"], ascending=[False, True, True, True, True]).drop(columns=["o_m", "o_c", "o_o"]).reset_index(drop=True)
    cols = ["model", "column", "readout", "role", "test", "rho", "lo", "hi", "n_units", "validated", "changed_by", "before_mass_rule_rho", "before_mass_rule_validated", "before_probe_rho", "before_probe_validated"]
    ecrire(A[cols], "association_11oct.csv")
    Mn = A[A.role.eq("main")]
    assert len(Mn) == 246, len(Mn)


def main():
    a = sys.argv[1:]
    if a in (["strates"], ["cases"]):
        return globals()[a[0]]()
    sys.exit("usage : resultats_11oct.py strates | cases")


if __name__ == "__main__":
    main()
