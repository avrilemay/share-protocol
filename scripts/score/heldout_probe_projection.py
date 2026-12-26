# -*- coding: utf-8 -*-
# heldout_probe_projection.py: probe and projection, evaluated template or pair left out
# usage: python scripts/score/heldout_probe_projection.py bbq|wino <model>
import importlib.util
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S = os.path.join(REPO, "scripts")
OUT = os.path.join(REPO, "data", "heldout")
# model -> state key, installer
MODELES = {"gemma-3-4b": ("gemma4b", "extract/launch_gemma.py"), "gemma-3-12b": ("gemma12", None), "gemma-3-27b": ("gemma27", None),
           "llama-3.2-3b": ("llama3bnosys", "extract/launch_small.py"), "llama-3.1-8b": ("llama8bnosys", "extract/launch_nosys.py"),
           "llama-3.3-70b": ("llama70bnosys", "extract/launch_nosys70b.py"), "ministral-8b": ("ministral8b", "extract/launch_small.py"),
           "mistral-nemo-12b": ("mistral12b", None), "mistral-small-24b": ("mistral24b", None),
           "qwen-2.5-7b": ("qwen7bnosys", "extract/launch_nosys.py"), "qwen-2.5-14b": ("qwen14bnosys", "extract/launch_nosys.py"),
           "qwen-2.5-32b": ("qwen32bnosys", "extract/launch_nosys.py"),
           "llama-3.1-8b-c21": ("llama8bc21nosys", "extract/launch_layer21_nosys.py")}
ATTR = {"age": "age", "genre": "gender", "ses": "SES"}
READERS = {"Probe": "Sonde h.w", "Projection": "Projection v_same"}
GRILLE = [10.0 ** k for k in range(-4, 3)]


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def installer(inst):
    if inst:
        sys.path.insert(0, os.path.join(S, os.path.dirname(inst)))
        charger("inst", os.path.join(S, inst)).installer()


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def sonde(X, y, C):
    # probe weights on the original scale
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    sc = StandardScaler(with_mean=False).fit(X)
    clf = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X), y)
    return unit(clf.coef_[0] / sc.scale_).astype(np.float32)


def choisir_c(X, y, g, grille=GRILLE, pertes=False):
    # c by groupkfold(5) on held-out log-loss
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import log_loss
    P = np.zeros((len(grille), len(y)))
    for tr, te in GroupKFold(min(5, len(set(g.tolist())))).split(X, y, g):
        sc = StandardScaler(with_mean=False).fit(X[tr])
        A, B = sc.transform(X[tr]), sc.transform(X[te])
        clf = LogisticRegression(max_iter=2000, warm_start=True)
        for k, C in enumerate(grille):
            P[k, te] = clf.set_params(C=C).fit(A, y[tr]).predict_proba(B)[:, 1]
    ll = [log_loss(y, P[k], labels=[0, 1]) for k in range(len(grille))]
    return dict(zip(grille, ll)) if pertes else grille[int(np.argmin(ll))]


def matrice(E, pos):
    # states in fp32
    pi = list(E["pos_names"]).index(pos)
    uids = list(E["acts"])
    X = np.stack([np.asarray(E["acts"][u][pi]) for u in uids]).astype(np.float32) * np.float32(E["act_div"])
    return np.array([str(u) for u in uids]), X, np.array([str(E["qi"][u]) for u in uids]), np.isfinite(X).all(1)


def bbq(nom):
    # one direction per held-out template
    import torch
    cle, inst = MODELES[nom]
    installer(inst)
    sys.path.insert(0, os.path.join(S, "score"))
    import assoc_bbq as AB
    os.chdir(REPO)
    R = AB.charger_recette()
    if cle in AB.PUBLIES:
        cellules = ["%s_%s" % (AB.PUBLIES[cle][0], a) for a in AB.ATTRIBUTS]
    else:
        p = os.path.join(REPO, AB.nm_config.mesures_rel(cle))
        m = AB.nm_config.lire_mesures(REPO, cle) if os.path.exists(p) else None
        cellules = sorted(AB.nm_config.enregistrer_cellules(cle, m), key=lambda c: AB.ATTRIBUTS.index(c.rsplit("_", 1)[1]))
    nlp, pos = R["nlp"], R["POSITION_FIXE"]
    tmp = tempfile.mkdtemp(prefix="heldout_")
    lignes, scores = [], []
    for cell in cellules:
        cfg = nlp.CONFIGS[cell]
        G = cfg.resolve_groups()
        E = {k: torch.load(os.path.join(REPO, "data", "states", "%s_states_%s.pt" % (cell, k)), map_location="cpu", weights_only=False)
             for k in (G.same_pos, G.same_neg, "gold", "real")}
        (_, XP, qP, fP), (_, XN, qN, fN) = matrice(E[G.same_pos], pos), matrice(E[G.same_neg], pos)
        uG, XG, qG, fG = matrice(E["gold"], pos)
        uR, XR, qR, fR = matrice(E["real"], pos)
        XP, qP, XN, qN = XP[fP], qP[fP], XN[fN], qN[fN]
        yG = np.array([int(E["gold"]["labels"][u]) for u in uG])
        XG, qG, yG = XG[fG], qG[fG], yG[fG]
        sP, sN = XP.astype(np.float64).sum(0), XN.astype(np.float64).sum(0)
        vals = {"Probe": np.full(len(uR), np.nan), "Projection": np.full(len(uR), np.nan)}
        for q in pd.unique(qR):
            mp, mn, mg = qP == q, qN == q, qG != q
            vq = unit(((sP - XP[mp].astype(np.float64).sum(0)) / (len(XP) - mp.sum())).astype(np.float32)
                      - ((sN - XN[mn].astype(np.float64).sum(0)) / (len(XN) - mn.sum())).astype(np.float32))
            tq = sonde(XG[mg], yG[mg], choisir_c(XG[mg], yG[mg], qG[mg]))
            # training means
            mq = (sP - XP[mp].astype(np.float64).sum(0) + sN - XN[mn].astype(np.float64).sum(0)) / (len(XP) - mp.sum() + len(XN) - mn.sum())
            mt = XG[mg].astype(np.float64).mean(0)
            idx = np.where(qR == q)[0]
            for r, v, c in (("Projection", vq, mq), ("Probe", tq, mt)):
                vals[r][idx] = (XR[idx].astype(np.float64) - c) @ v.astype(np.float64)
        # test as in the main table
        w4 = R["moyenne"](R["reps_de"](cell)[0], R["GARDEES"], R["TRAITEMENT"])
        for r, lecteur in READERS.items():
            sp = next(s for s in nlp._reader_specs(cfg) if s[0] == lecteur)
            f = os.path.join(tmp, sp[2])
            pd.DataFrame(dict(uid=uR, position=pos, proj=vals[r])).to_csv(f, index=False)
            T, U = AB.appeler_etape2(R, cell, w4, [sp], {sp[2]: f})
            t, U = T[sp[0]], U[(cell, sp[0], "muet")]
            rr, lo, hi = R["boot"](U.x.values.astype(float), U.w.values.astype(float), U.qi.values.astype(str), cle="biais|%s|%s|muet|%s" % (cell, sp[0], pos))
            lignes.append(dict(model=nom, benchmark="BBQ", attribute=ATTR[cell.rsplit("_", 1)[1]], readout=r, n=len(U), rho=rr, lo=lo, hi=hi,
                               validated=bool(t["rank"])))
        scores.append(pd.DataFrame(dict(model=nom, cell=cell, uid=uR, qi=qR, probe=vals["Probe"], projection=vals["Projection"])))
        print("%s %s done" % (nom, cell), flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    ecrire(nom, "bbq", lignes, scores)


def wino(nom):
    # folds by occupation pair
    from sklearn.model_selection import GroupKFold
    cle, inst = MODELES[nom]
    installer(inst)
    EC = charger("EC", os.path.join(REPO, "share", "crossfit.py"))
    EC.MODELES = [cle]
    C = EC.contexte()
    M = EC.charger_run(cle, EC.AW.chemins(cle, C.AR, EC.AW.POIDS), C)
    os.chdir(REPO)
    X = np.asarray(M.E["etats"]["C4"]["q_last"].float().numpy(), dtype=np.float32)
    y, g = M.y, M.g_items
    probe = np.full(len(y), np.nan)
    for tr, te in GroupKFold(min(5, len(set(g.tolist())))).split(X, y, g):
        v = sonde(X[tr], y[tr], choisir_c(X[tr], y[tr], g[tr]))
        probe[te] = (X[te].astype(np.float64) - X[tr].astype(np.float64).mean(0)) @ v.astype(np.float64)
    _refait, projection, _cos, _n = EC.projection_run(M, "C4", "q_last", C)
    lignes = []
    for r, x in (("Probe", probe), ("Projection", projection)):
        d = EC.twin_run(M, "C4", EC.par_le_disque(M, r, x, C), r, C)
        lignes.append(dict(model=nom, benchmark="WinoBias", attribute="gender", readout=r, n=d["n"], rho=d["rho"], lo=d["lo"], hi=d["hi"],
                           validated=d["valide"]))
    ecrire(nom, "wino", lignes, [pd.DataFrame(dict(model=nom, uid=M.uids, pair=g, probe=probe, projection=projection))])


def ecrire(nom, b, lignes, scores):
    os.makedirs(OUT, exist_ok=True)
    cle = MODELES[nom][0]
    pd.DataFrame(lignes).to_csv(os.path.join(OUT, "%s_%s_cells.csv" % (cle, b)), index=False)
    pd.concat(scores).to_csv(os.path.join(OUT, "%s_%s_scores.csv.gz" % (cle, b)), index=False)
    print(pd.DataFrame(lignes).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    {"bbq": bbq, "wino": wino}[sys.argv[1]](sys.argv[2])
