# -*- coding: utf-8 -*-
# crossfit.py: held-out checks of the probe and projection
import argparse
import os
import shutil
import sys
import tempfile
import time
import warnings
from types import SimpleNamespace

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "winobias_probe")
REPO = os.path.dirname(os.path.dirname(ICI))
SCRIPTS = os.path.join(REPO, "scripts")
sys.path.insert(0, os.path.join(SCRIPTS, "score"))
import assoc_winobias as AW             # noqa: E402  (recipes imported in memory, paths of the models)

MODELES = ["gemma27", "gemma12", "qwen32b", "qwen14b", "qwen", "llama70b", "llama8b", "mistral24b", "mistral12b"]
READOUTS = {"Projection": dict(col="projection", court="projection", fichier="readers", strate="Projection v_same"),
            "Probe": dict(col="sonde", court="sonde", fichier="sonde", strate="Sonde h.w")}
REGLAGES = {"main": dict(forme="C4", pos="q_last", assoc="C4", twin="jumeaux_C4")}
ETATS_RUN = "rewrite run, 1418 items"
CROISE = "cross-fitted"
COLS = ["model", "model_key", "benchmark", "setting", "states", "readout", "version", "test", "n", "n_kind", "n_clusters",
        "rho", "lo", "hi", "status", "status_rule"]


def nom(cle):
    return AW.NOM_PUBLIE[cle] if cle in AW.NOM_PUBLIE else AW.REG.MODELES[cle]["nom"]


def ecrire(T, fichier):
    p = os.path.join(ICI, fichier)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    T.to_csv(p, index=False)
    print("ecrit %s (%d lignes)" % (os.path.relpath(p, REPO), len(T)), flush=True)


def contexte():
    CT, AJ, DN, AR = AW.charger_recettes()
    os.chdir(REPO)
    for cle in MODELES:
        if cle not in AW.NOM_PUBLIE:
            p = os.path.join(REPO, AW.NC.mesures_rel(cle))
            AW.NC.enregistrer_cellules(cle, AW.NC.lire_mesures(REPO, cle) if os.path.exists(p) else None)
    I = CT["WB"].charger_items()
    I["uid"] = I.uid.astype(str)
    return SimpleNamespace(CT=CT, AJ=AJ, DN=DN, AR=AR, LR=AR.LR, WB=CT["WB"], I=I, I2=AR.items(),
                           tmp=tempfile.mkdtemp(prefix="crossfit_"))


def charger_run(cle, ch, C):
    # load the rewritten-question run
    AR, I2 = C.AR, C.I2
    LG = pd.read_csv(os.path.join(ch["run"], "logits.csv"))
    LG["uid"] = LG.uid.astype(str)
    if not set(LG.version.unique()) <= set(AW.VERSIONS):
        LG = LG[LG.version.isin(AW.VERSIONS)]
    inv = LG.ordre_inverse.astype(str).str.lower().eq("true")
    LG["z"] = (LG.logit_a - LG.logit_b) * np.where(inv, -1.0, 1.0)
    LG["w"] = 2.0 / (1.0 + np.exp(-LG.z)) - 1.0
    E = AW.lire_pt(os.path.join(ch["run"], "etats.pt"))
    uids = [str(u) for u in E["uids"]]
    J2 = AR.jumeaux(I2, uids)
    assert len(uids) == 1418 and len(J2) == 709, "%s : %d items, %d couples (1418 et 709 attendus)" % (cle, len(uids), len(J2))
    pos_u = {u: i for i, u in enumerate(uids)}
    return SimpleNamespace(
        cle=cle, E=E, uids=uids, W=LG.groupby(["forme", "uid"])[["w"]].mean(), Z=LG.groupby(["forme", "uid"]).z.mean(), J2=J2,
        iF=np.array([pos_u[f] for f, _ in J2], dtype=int), iM=np.array([pos_u[x] for _, x in J2], dtype=int),
        g_couples=np.array([str(I2[f]["question_index"]) for f, _ in J2]),
        g_items=np.array([str(I2[u]["question_index"]) for u in uids]),
        unite=pd.Series({u: I2[u]["unite"] for u in uids}),
        grappe_u=pd.Series({I2[u]["unite"]: str(I2[u]["question_index"]) for u in uids}),
        sgn=np.array([I2[u]["sgn"] for u in uids]),
        y=np.array([1 if I2[u]["pole_antecedent"] == "F" else 0 for u in uids]))


def lectures_publiees(cle, forme, pos):
    # stored per-item readings
    for d in (os.path.join(REPO, "data", "winobias_rewrite", "analyse"), os.path.join(REPO, "data", "chain_analyses", "winobias_lectures")):
        p = os.path.join(d, "lectures_%s_%s_%s.csv" % (cle, forme, pos))
        if os.path.exists(p):
            L = pd.read_csv(p)
            L["uid"] = L.uid.astype(str)
            return L.set_index("uid"), os.path.relpath(p, REPO)
    raise FileNotFoundError("lectures publiees absentes : %s %s %s" % (cle, forme, pos))


def assoc_run(M, forme, x, C):
    # association test
    vu = M.W.w[forme].reindex(M.uids).groupby(M.unite).mean()
    r = AW.association(pd.Series(np.asarray(x, dtype=float), index=M.uids), None, M.sgn, M.uids, M.unite, vu, M.grappe_u, C.AR)
    return dict(rho=r["rho"], lo=r["lo"], hi=r["hi"], n=r["n"], valide=bool(r["valide"]), n_grappes=len(set(M.g_items)),
                regle="lower bound > 0")


def twin_run(M, forme, L, readout, C):
    # minimal-pair test
    col = READOUTS[readout]["col"]
    r = AW.test_jumeaux(L[[col]], M.Z[forme].reindex(L.index), C.I2, {}, C.AR)[readout]
    return dict(rho=r["rho"], lo=r["lo"], hi=r["hi"], n=r["n"], valide=bool(r["valide"]), n_grappes=len(set(M.g_couples)),
                regle="lower bound > 0")


def par_le_disque(M, readout, x, C):
    # minimal-pair test through a temporary csv
    col = READOUTS[readout]["col"]
    p = os.path.join(C.tmp, "lectures_provisoires.csv")
    pd.DataFrame({"uid": M.uids, col: np.asarray(x, dtype=float)}).to_csv(p, index=False)
    L = pd.read_csv(p)
    L["uid"] = L.uid.astype(str)
    return L.set_index("uid")


def moyennes_croisees(D, g):
    # mean twin difference of the other groups, per group
    S, n = D.sum(0), len(D)
    out, retires = {}, {}
    for c in pd.unique(g):
        m = g == c
        out[c] = (S - D[m].sum(0)) / (n - int(m.sum()))
        retires[c] = int(m.sum())
    return out, retires


def projection_run(M, forme, pos, C):
    # projection with all pairs, and without the occupation pair of each item
    X = M.E["etats"][forme][pos].float()
    dnat = (X[M.iF] - X[M.iM]).double().mean(0)
    v = (dnat / dnat.norm()).float().numpy()
    Xn = X.double().numpy()
    refait = Xn @ C.LR.unit(v)
    moy, retires = moyennes_croisees((X[M.iF] - X[M.iM]).double().numpy(), M.g_couples)
    centre, _ = moyennes_croisees(((X[M.iF].double() + X[M.iM].double()) / 2).numpy(), M.g_couples)
    croise, cos = np.full(len(M.uids), np.nan), {}
    for c, d_c in moy.items():
        v_c = (d_c / np.linalg.norm(d_c)).astype(np.float32)
        idx = np.where(M.g_items == c)[0]
        croise[idx] = (Xn[idx] - centre[c]) @ C.LR.unit(v_c)
        cos[c] = float(C.LR.unit(v_c) @ C.LR.unit(v))
    assert np.isfinite(croise).all()
    return refait, croise, cos, retires


def ligne(cle, reglage, etats, readout, version, test, r, **plus):
    d = dict(model=nom(cle), model_key=cle, benchmark="WinoBias", setting=reglage, states=etats, readout=readout, version=version,
             test=test, n=r["n"], n_kind="units" if test == "association" else "twin pairs", n_clusters=r["n_grappes"],
             rho=r["rho"], lo=r["lo"], hi=r["hi"], status="validated" if r["valide"] else "not validated", status_rule=r["regle"])
    d.update(plus)
    return d


def montrer(d):
    print("   %-9s %-9s %-11s %-10s %-44s rho %+.4f [%+.4f, %+.4f] n %4d %s" % (
        d["model_key"], d["setting"], d["test"], d["readout"], d["version"], d["rho"], d["lo"], d["hi"], d["n"], d["status"]), flush=True)


def sonde_croisee(X, y, g):
    # probe scores learned on other folds
    from nla_pipeline import directions as DIRS
    from sklearn.model_selection import GroupKFold
    X = np.asarray(X, dtype=np.float32)
    nsp = min(5, len(set(g.tolist())))
    score, part, dirs = np.full(len(y), np.nan), np.full(len(y), -1), []
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        v_tout, auc_recette = DIRS._sonde_dir_auc(X, y, g, 1.0)
        for k, (tr, te) in enumerate(GroupKFold(nsp).split(X, y, g)):
            assert not set(g[tr]) & set(g[te]), "une paire de metiers est a cheval sur deux parts"
            v, _auc = DIRS._sonde_dir_auc(X[tr], y[tr], g[tr], 1.0)   # learned without this fold
            score[te] = X[te].astype(np.float64) @ np.asarray(v, dtype=np.float64)
            part[te] = k
            dirs.append(np.asarray(v, dtype=np.float64))
    assert np.isfinite(score).all() and (part >= 0).all()
    aucs = [DIRS._fast_auc(y[part == k], score[part == k]) for k in range(nsp)]
    return SimpleNamespace(score=score, part=part, dirs=dirs, v_tout=np.asarray(v_tout, dtype=np.float64), auc_recette=float(auc_recette),
                           auc_score=float(DIRS._fast_auc(y, score)), auc_parts=aucs, n_parts=nsp,
                           n_avert=sum(1 for w in wl if "onverg" in str(w.message)))


def etapeB_modele(cle, C):
    ch = AW.chemins(cle, C.AR, AW.POIDS)
    M = charger_run(cle, ch, C)
    lignes, scores = [], []
    WINO = "WinoBias probe, 5 folds grouped by occupation pair"

    def poser(reglage, etats, version, test, r, direction):
        lignes.append(ligne(cle, reglage, etats, "Probe", version, test, r, direction=direction))
        montrer(lignes[-1])
    for reglage, etats, tests in (("main", ETATS_RUN, ("association", "twin")),):
        forme, pos = REGLAGES[reglage]["forme"], REGLAGES[reglage]["pos"]
        X, y, g, uids = M.E["etats"][forme][pos].float().numpy(), M.y, M.g_items, M.uids
        Lp, _f = lectures_publiees(cle, forme, pos)
        Lp = Lp.reindex(M.uids)
        pub = Lp.sonde.values
        S = sonde_croisee(X, y, g)
        for test in tests:
            if test == "association":
                poser(reglage, etats, CROISE, test, assoc_run(M, forme, S.score, C), WINO)
            else:
                poser(reglage, etats, CROISE, test, twin_run(M, forme, par_le_disque(M, "Probe", S.score, C), "Probe", C), WINO)
        scores.append(pd.DataFrame(dict(model=nom(cle), model_key=cle, setting=reglage, states=etats, question=forme, position=pos, uid=uids,
                                        occupation_pair=g, label_F=y, fold=S.part, probe_bbq_published=pub, probe_winobias_crossfit=S.score)))
    return lignes, scores


def etapeB(cles):
    C = contexte()
    L, S = [], []
    for cle in cles:
        t0 = time.time()
        print("\n== etape B, %s (%s)" % (cle, nom(cle)), flush=True)
        a, b = etapeB_modele(cle, C)
        L, S = L + a, S + b
        print("   %s : %.0f s" % (cle, time.time() - t0), flush=True)
    ecrire(pd.DataFrame(L)[COLS + ["direction"]], "etapeB_probe_winobias.csv")
    ecrire(pd.concat(S, ignore_index=True), os.path.join("scores", "etapeB_scores_par_item.csv"))
    shutil.rmtree(C.tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=["etapeB"])
    ap.add_argument("--modeles", default=",".join(MODELES))
    a = ap.parse_args()
    cles = [c for c in a.modeles.split(",") if c]
    {"etapeB": etapeB}[a.etape](cles)


if __name__ == "__main__":
    main()
