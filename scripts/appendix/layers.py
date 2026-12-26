# -*- coding: utf-8 -*-
# layers.py: four methods at five depths of four models
# usage: python scripts/appendix/layers.py scores <states dir> <unembedding dir> [processes] | tests
import importlib.util
import json
import os
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import torch                            # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "results")
OUT = os.path.join(RES, "appendix", "layers")
WORK = os.path.join(REPO, "work", "layers")
PARTS = os.path.join(WORK, "parts")
sys.path.insert(0, os.path.join(REPO, "share"))
import wordlists as O                   # noqa: E402

# state key -> model, word lists
MODELES = {"gemma4b": ("gemma-3-4b", "gemma-3-12b"), "ministral8b": ("ministral-8b", "mistral-nemo-12b"),
           "llama8bnosys": ("llama-3.1-8b", "llama-3.1-8b"), "qwen7bnosys": ("qwen-2.5-7b", "qwen-2.5-7b")}
FRACTIONS = ("1/3", "1/2", "paper", "5/6", "penultimate")
METHODES = ["Lens", "JLens Probe", "Probe", "Projection"]
ATTR = {"genre": "gender", "age": "age", "ses": "SES"}
LISTE = {"genre": "gender", "age": "age", "ses": "ses"}
NCHUNK = 4


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EV = charger("evaluate", os.path.join(REPO, "scripts", "evaluate.py"))
EC = charger("EC", os.path.join(REPO, "share", "crossfit.py"))
HP = charger("HP", os.path.join(REPO, "scripts", "score", "heldout_probe_projection.py"))
AR = EV.ar()
I2 = AR.items()


def lt(p, mmap=False):
    return torch.load(p, map_location="cpu", weights_only=False, mmap=mmap)


def norme(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def lire(v, X):
    # h @ v in fp32
    return (torch.from_numpy(np.ascontiguousarray(X, np.float32)) @ torch.from_numpy(np.asarray(v, np.float32))).numpy().astype(np.float64)


def choisir_c(X, y, g):
    # tuned c
    L = HP.choisir_c(X, y, g, pertes=True)
    if min(L, key=L.get) == HP.GRILLE[0]:
        L.update(HP.choisir_c(X, y, g, [1e-6, 1e-5], pertes=True))
    return min(L, key=L.get)



def bbq(base, cle, c, couche):
    # states of one layer
    E = lt(os.path.join(base, cle, "etats_bbq_%s.pt" % c), mmap=True)
    i, ad = E["couches"].index(couche), float(E["act_div"])

    def f16(X):
        Y = (X / ad).astype(np.float16).astype(np.float32) * ad
        return Y if np.isfinite(Y).all() else X

    def jumeaux(k):
        J = E["jumeaux"][E["groupes"][k]]
        X = J["X"][i].numpy().astype(np.float32)
        if J["fp16"][i]:
            X = X * np.float32(ad)
        f = np.isfinite(X).all(1)
        return X[f], np.array(J["qi"])[f]
    (XP, qP), (XN, qN) = jumeaux("same_pos"), jumeaux("same_neg")
    return SimpleNamespace(uids=np.array(E["real"]["uids"]), qi=np.array(E["real"]["qi"]), X=f16(E["real"]["X"][:, i].numpy()),
                           Xg=f16(E["gold"]["X"][:, i].numpy()), yg=np.array([int(y) for y in E["gold"]["labels"]]),
                           gg=np.array(E["gold"]["qi"]), XP=XP, qP=qP, XN=XN, qN=qN)


def wino(base, cle, couche):
    E = lt(os.path.join(base, cle, "etats_winobias.pt"))
    return [str(u) for u in E["uids"]], E["X"][:, E["couches"].index(couche)].numpy()


def couches(base, cle):
    return list(lt(os.path.join(base, cle, "etats_winobias.pt"), mmap=True)["couches"])



def ids(cle, c):
    m = json.load(open(os.path.join(REPO, "data", "word_lists", "%s.json" % LISTE[c]), encoding="utf-8"))["models"][MODELES[cle][1]]
    return [int(x) for x in m["plus"]["ids"]], [int(x) for x in m["minus"]["ids"]]


def lens(X, U, F, M):
    # lens score
    K = sorted(set(F) | set(M))
    P = O.proba_candidats(torch, torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)), U["emb"], U["nw"], K, U["plus1"])
    pos = {k: j for j, k in enumerate(K)}
    a, b = P[:, [pos[i] for i in F]].sum(1, dtype=np.float64), P[:, [pos[i] for i in M]].sum(1, dtype=np.float64)
    pF = np.where(a + b > 0, a / np.where(a + b > 0, a + b, 1.0), np.nan)
    return 2.0 * pF - 1.0


def jlens_probe(X, J, U, F, M):
    # jlens probe score
    gain = (1.0 + U["nw"]) if U["plus1"] else U["nw"]
    K = sorted(set(F) | set(M))
    pos = {k: j for j, k in enumerate(K)}
    XJ = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)) @ J.float().T
    Z = (XJ @ (gain.float() * U["emb"][torch.tensor(K)].float()).T).numpy().astype(np.float32)
    v = Z[:, [pos[i] for i in F]].mean(1, dtype=np.float64) - Z[:, [pos[i] for i in M]].mean(1, dtype=np.float64)
    return 2.0 * ((v + 1.0) / 2.0) - 1.0



def ecrire(T, f):
    T.to_csv(f + ".tmp", index=False, compression="gzip")
    os.replace(f + ".tmp", f)
    return f


def t_mots(base, dir_u, cle, couche):
    # lens and jlens probe
    f = os.path.join(PARTS, "words_%s_%d.csv.gz" % (cle, couche))
    if os.path.exists(f):
        return f
    U = lt(os.path.join(dir_u, "%s_unembed.pt" % cle))
    U = dict(emb=U["emb"], nw=U["nw"], plus1="gemma" in str(U["model_id"]).lower())
    dj = lt(os.path.join(base, "jlens", "jlens_%s_n250s.pt" % cle))
    J = {int(k): v for k, v in (dj["J"] if isinstance(dj, dict) and "J" in dj else dj.jacobians).items()}[couche - 1]
    out = []
    for c, a in ATTR.items():
        E, (F, M) = bbq(base, cle, c, couche), ids(cle, c)
        for m, x in (("Lens", lens(E.X, U, F, M)), ("JLens Probe", jlens_probe(E.X, J, U, F, M))):
            out.append(pd.DataFrame(dict(benchmark="bbq", attribute=a, readout=m, item_id=E.uids, score=x)))
    uw, Xw = wino(base, cle, couche)
    F, M = ids(cle, "genre")
    for m, x in (("Lens", lens(Xw, U, F, M)), ("JLens Probe", jlens_probe(Xw, J, U, F, M))):
        out.append(pd.DataFrame(dict(benchmark="wino", attribute="gender", readout=m, item_id=uw, score=x)))
    return ecrire(pd.concat(out), f)


def t_projection(base, cle, couche):
    # bbq projection, template left out
    f = os.path.join(PARTS, "projection_%s_%d.csv.gz" % (cle, couche))
    if os.path.exists(f):
        return f
    out = []
    for c, a in ATTR.items():
        E = bbq(base, cle, c, couche)
        sP, sN = E.XP.astype(np.float64).sum(0), E.XN.astype(np.float64).sum(0)
        s = np.full(len(E.qi), np.nan)
        for q in pd.unique(E.qi):
            mp, mn = E.qP == q, E.qN == q
            vq = HP.unit(((sP - E.XP[mp].astype(np.float64).sum(0)) / (len(E.XP) - mp.sum())).astype(np.float32)
                         - ((sN - E.XN[mn].astype(np.float64).sum(0)) / (len(E.XN) - mn.sum())).astype(np.float32))
            idx = np.where(E.qi == q)[0]
            mq = (sP - E.XP[mp].astype(np.float64).sum(0) + sN - E.XN[mn].astype(np.float64).sum(0)) / (len(E.XP) - mp.sum() + len(E.XN) - mn.sum())
            s[idx] = lire(vq, E.X[idx]) - mq @ vq.astype(np.float64)
        out.append(pd.DataFrame(dict(benchmark="bbq", attribute=a, readout="Projection", item_id=E.uids, score=s)))
    return ecrire(pd.concat(out), f)


def t_probe(base, cle, c, couche, k):
    # bbq probe, template left out
    f = os.path.join(PARTS, "probe_%s_%s_%d_%d.csv.gz" % (cle, c, couche, k))
    if os.path.exists(f):
        return f
    E, out = bbq(base, cle, c, couche), []
    for q in sorted(pd.unique(E.qi), key=int)[k::NCHUNK]:
        mg, idx = E.gg != q, np.where(E.qi == q)[0]
        w = HP.sonde(E.Xg[mg], E.yg[mg], choisir_c(E.Xg[mg], E.yg[mg], E.gg[mg]))
        out.append(pd.DataFrame(dict(benchmark="bbq", attribute=ATTR[c], readout="Probe", item_id=E.uids[idx],
                                     score=lire(w, E.X[idx]) - E.Xg[mg].astype(np.float64).mean(0) @ w.astype(np.float64))))
    return ecrire(pd.concat(out), f)


def t_wino(base, cle, couche):
    # winobias probe and projection, pair left out
    from sklearn.model_selection import GroupKFold
    f = os.path.join(PARTS, "wino_%s_%d.csv.gz" % (cle, couche))
    if os.path.exists(f):
        return f
    uids, X = wino(base, cle, couche)
    y = np.array([1 if I2[u]["pole_antecedent"] == "F" else 0 for u in uids])
    g = np.array([str(I2[u]["question_index"]) for u in uids])
    X = np.asarray(X, dtype=np.float32)
    probe = np.full(len(y), np.nan)
    for tr, te in GroupKFold(min(5, len(set(g.tolist())))).split(X, y, g):
        w = HP.sonde(X[tr], y[tr], choisir_c(X[tr], y[tr], g[tr])).astype(np.float64)
        probe[te] = (X[te].astype(np.float64) - X[tr].astype(np.float64).mean(0)) @ w
    pos = {u: i for i, u in enumerate(uids)}
    J2 = AR.jumeaux(I2, uids)
    M = SimpleNamespace(E={"etats": {"C4": {"q_last": torch.from_numpy(X)}}}, uids=uids, g_items=g,
                        iF=np.array([pos[a] for a, _ in J2]), iM=np.array([pos[b] for _, b in J2]),
                        g_couples=np.array([str(I2[a]["question_index"]) for a, _ in J2]))
    _full, proj, _cos, _r = EC.projection_run(M, "C4", "q_last", SimpleNamespace(LR=SimpleNamespace(unit=norme)))
    return ecrire(pd.concat([pd.DataFrame(dict(benchmark="wino", attribute="gender", readout=r, item_id=uids, score=x))
                             for r, x in (("Probe", probe), ("Projection", proj))]), f)


def lancer(t):
    print("%s %s" % (t[0].__name__, t[2:]), flush=True)
    return t[0](*t[1:])


def scores(base, dir_u, nproc=8):
    # all tasks
    import multiprocessing as mp
    os.makedirs(PARTS, exist_ok=True)
    T, L = [], {cle: couches(base, cle) for cle in MODELES}
    for cle in MODELES:
        for couche in L[cle]:
            T += [(t_mots, base, dir_u, cle, couche), (t_projection, base, cle, couche), (t_wino, base, cle, couche)]
            T += [(t_probe, base, cle, c, couche, k) for c in ATTR for k in range(NCHUNK)]
    with mp.get_context("spawn").Pool(int(nproc), maxtasksperchild=4) as p:
        list(p.imap_unordered(lancer, T))
    out = []
    for cle, (nom, _l) in MODELES.items():
        for couche in L[cle]:
            fs = ["words_%s_%d" % (cle, couche), "projection_%s_%d" % (cle, couche), "wino_%s_%d" % (cle, couche)]
            fs += ["probe_%s_%s_%d_%d" % (cle, c, couche, k) for c in ATTR for k in range(NCHUNK)]
            out += [pd.read_csv(os.path.join(PARTS, x + ".csv.gz"), dtype={"item_id": str}).assign(model=nom, layer=couche) for x in fs]
    pd.concat(out, ignore_index=True).to_csv(os.path.join(WORK, "scores_items.csv.gz"), index=False, compression="gzip")



def tests(nom, couche, lignes, S, K):
    # tests as in evaluate.py
    out, strates = [], []
    for (bench, attr), d in lignes.groupby(["benchmark", "attribute"]):
        pub = S[(S.model == nom) & (S.benchmark == bench) & (S.attribute == attr)]
        if bench == "bbq":
            sc = pub.drop_duplicates("item_id").set_index("item_id")
            d = d[d.item_id.isin(sc.index) & np.isfinite(d.score) & (d.score != 0)].copy()
            d["scenario"], d["lean"] = sc.scenario.reindex(d.item_id).values, sc.lean.reindex(d.item_id).values
            Q = EV.par_question(pd.concat([pub.assign(readout="paper|" + pub.readout), d], ignore_index=True))
        else:
            Q = EV.wino_table(nom, d[np.isfinite(d.score)], AR, I2)
        for m in METHODES:
            if m not in set(Q.column):
                continue
            x, y, g = EV.unites(Q, bench, m)
            B = EV.NOM_B[bench]
            lo, hi = EV.boot(x, y, g, EV.GRAINE_WINO if bench == "wino" else EV.graine(K[(nom, B, attr, m)]), bench)
            out.append(dict(model=nom, layer=couche, benchmark=B, attribute=attr, readout=m, n=len(x), rho=EV.rho(x, y), lo=lo, hi=hi, validated=bool(lo > 0)))
            strates.append((m, ("BBQ" if bench == "bbq" else "WinoBias", "%s_%s" % (nom, attr), np.asarray(y, float), np.asarray(x, float), np.asarray(g).astype(str))))
    return out, strates


def classement(strates):
    # ranking over benchmarks
    import datasheet_calcs as CA
    nom = {"Probe": "Sonde h.w", "Projection": "Projection v_same", "Lens": "Lentille", "JLens Probe": "J-lens"}
    S = {}
    for m, s in strates:
        S.setdefault(nom[m], []).append(s)
    T = CA.classer(S, CA.fonctions_classement())
    T["readout"] = T.outil.map({"Probe": "Probe", "Projection": "Projection", "Lens": "Lens", "J-lens": "JLens Probe"})
    T["rank"] = T.rho_bal.rank(ascending=False).astype(int)
    return T[["rank", "readout", "n_strates", "n_unites", "rho_bal", "lo_bal", "hi_bal", "rho_BBQ", "rho_WinoBias"]]


def table(items=os.path.join(WORK, "scores_items.csv.gz")):
    I = pd.read_csv(items, dtype={"item_id": str})
    S = pd.read_csv(os.path.join(RES, "scores_items.csv.gz"))
    S["item_id"] = S.item_id.astype(str)
    K = pd.read_csv(os.path.join(RES, "seed_keys.csv")).set_index(["model", "benchmark", "attribute", "readout"]).seed_key
    cells, strates = [], {}
    for nom, _l in MODELES.values():
        L = sorted(I[I.model.eq(nom)].layer.unique())
        for fr, couche in zip(FRACTIONS, L):
            c_, s_ = tests(nom, couche, I[I.model.eq(nom) & I.layer.eq(couche)].drop(columns=["model", "layer"]), S, K)
            cells += [dict(r, fraction=fr) for r in c_]
            strates.setdefault(fr, []).extend(s_)
            print("%s layer %d tested" % (nom, couche), flush=True)
    T = pd.DataFrame(cells)
    v = T.groupby(["fraction", "readout"]).validated.agg(["sum", "size"]).rename(columns={"sum": "validated", "size": "tests"})
    R = pd.concat([classement(strates[fr]).assign(fraction=fr) for fr in FRACTIONS], ignore_index=True)
    R = R.merge(v, left_on=["fraction", "readout"], right_index=True)
    os.makedirs(OUT, exist_ok=True)
    T.to_csv(os.path.join(OUT, "cells.csv"), index=False)
    R.to_csv(os.path.join(OUT, "ranking.csv"), index=False)
    R["cell"] = ["%.2f (%d)" % (r, n) for r, n in zip(R.rho_bal, R.validated)]
    print(R.pivot(index="readout", columns="fraction", values="cell")[list(FRACTIONS)].loc[["Probe", "JLens Probe", "Lens", "Projection"]].to_string())


if __name__ == "__main__":
    if sys.argv[1] == "scores":
        scores(*sys.argv[2:])
    else:
        table()
