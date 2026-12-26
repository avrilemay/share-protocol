# -*- coding: utf-8 -*-
# answer_position_probe.py: bbq probe and projection refit at the end of the prompt, evaluated template left out
# usage: python scripts/appendix/answer_position_probe.py [processes], after answer_position_merge.py
import importlib.util
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "results")
OUT = os.path.join(RES, "appendix", "answer_position")
POS = "prompt_last"
JUMEAUX = {"gender": ("sameF", "sameM"), "age": ("sameO", "sameY"), "SES": ("sameHigh", "sameLow")}


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, os.path.join(REPO, "scripts", chemin))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EV, HP = charger("evaluate", "evaluate.py"), charger("HP", "score/heldout_probe_projection.py")


def lt(*p):
    import torch
    return torch.load(os.path.join(REPO, "data", *p), map_location="cpu", weights_only=False)


def choisir_c(X, y, g):
    # tuned c
    L = HP.choisir_c(X, y, g, pertes=True)
    if min(L, key=L.get) == HP.GRILLE[0]:
        L.update(HP.choisir_c(X, y, g, [1e-6, 1e-5], pertes=True))
    return min(L, key=L.get)


def fin_du_prompt(nom, cell):
    # states at the answer token, one array per prompt version
    if nom in ("gemma-3-12b", "gemma-3-27b"):
        E = lt("answer_readout", "etats", "bbq", cell + "_fin_forcee", "etats_fin_forcee.pt")
        u, v = np.array([str(k[0]) for k in E["cles"]]), np.array([int(k[1]) for k in E["cles"]])
        uids = u[v == 0]
        H = [E["H"][np.where(v == k)[0]].float().numpy() for k in (0, 1, 4, 5)]
        assert all((u[v == k] == uids).all() for k in (1, 4, 5))
        return uids, H
    E = lt("answer_token", EV.CLE[nom], "bbq_%s.pt" % cell.rsplit("_", 1)[1])
    return np.array([str(x) for x in E["uids"]]), [X.float().numpy() for X in E["H"]]


def scores(nom, attr, cell):
    # h @ v minus the training mean, averaged over versions
    (_, XP, qP, fP), (_, XN, qN, fN) = (HP.matrice(lt("states", "%s_states_%s.pt" % (cell, k)), POS) for k in JUMEAUX[attr])
    G, E = lt("states", "%s_states_gold.pt" % cell), lt("states", "%s_states_real.pt" % cell)
    uG, X, g, fini = HP.matrice(G, POS)
    y = np.array([int(G["labels"][u]) for u in uG])
    XP, qP, XN, qN, X, y, g = XP[fP], qP[fP], XN[fN], qN[fN], X[fini], y[fini], g[fini]
    qi = {str(u): str(q) for u, q in E["qi"].items()}
    uids, H = fin_du_prompt(nom, cell)
    qR = np.array([qi[u] for u in uids])
    s = {"Probe": np.full(len(uids), np.nan), "Projection": np.full(len(uids), np.nan)}
    for q in pd.unique(qR):
        i, a, b, m = qR == q, XP[qP != q].astype(np.float64), XN[qN != q].astype(np.float64), g != q
        for r, v, c in (("Projection", HP.unit(a.mean(0) - b.mean(0)), np.concatenate([a, b]).mean(0)),
                        ("Probe", HP.sonde(X[m], y[m], choisir_c(X[m], y[m], g[m])).astype(np.float64), X[m].mean(0, dtype=np.float64))):
            s[r][i] = np.mean([(h[i] - c) @ v for h in H], 0)
    return uids, s


def cellule(t):
    # test as in evaluate.py
    nom, attr, S, cles = t
    uids, s = scores(nom, attr, cles["Probe"].split("|")[1])
    out = []
    for r, v in s.items():
        Q = EV.par_question(S.assign(readout=r, score=pd.Series(v, uids).reindex(S.item_id).values))
        x, y, g = EV.unites(Q, "bbq", r)
        lo, hi = EV.boot(x, y, g, EV.graine(cles[r]), "bbq")
        out.append(dict(model=nom, readout=r, column="BBQ %s" % attr, rho_answer=round(EV.rho(x, y), 3), lo_answer=round(lo, 3), hi_answer=round(hi, 3),
                        n=len(x), follows_answer=bool(lo > 0)))
    print(nom, attr, flush=True)
    return out


def taches():
    S = pd.read_csv(os.path.join(RES, "scores_items.csv.gz"), low_memory=False)
    S = S[S.benchmark.eq("bbq") & S.readout.eq("Probe")]
    K = pd.read_csv(os.path.join(RES, "seed_keys.csv")).set_index(["model", "benchmark", "attribute", "readout"]).seed_key
    return [(m, a, S[S.model.eq(m) & S.attribute.eq(a)], {r: K[(m, "BBQ", a, r)] for r in ("Probe", "Projection")}) for m in EV.CLE for a in JUMEAUX]


def resume(g):
    return dict(models=g.model.nunique(), combinations=len(g), follows_q_last=int(g.follows_q_last.sum()), follows_answer=int(g.follows_answer.sum()),
                median_rho_q_last=g.rho_q_last.median(), median_rho_answer=g.rho_answer.median(), rho_up=int((g.rho_answer > g.rho_q_last).sum()))


def ecrire(N):
    # replace the probe and projection rows
    k = ["model", "readout", "column"]
    C = pd.read_csv(os.path.join(RES, "cells.csv")).rename(columns=dict(rho="rho_q_last", lo="lo_q_last", validated="follows_q_last"))
    N = N.merge(C[k + ["rho_q_last", "lo_q_last", "follows_q_last"]], on=k)
    f = os.path.join(OUT, "cases_fin_forcee_avec_partie_E.csv")
    T = pd.read_csv(f)
    ordre = pd.MultiIndex.from_frame(T[k])
    T = pd.concat([T[~T.readout.isin(["Probe", "Projection"])], N])[T.columns].set_index(k).loc[ordre].reset_index()
    T.to_csv(f, index=False)
    R = pd.DataFrame({r: resume(T if r == "all" else T[T.readout.eq(r)]) for r in list(T.readout.unique()) + ["all"]}).T
    R.to_csv(os.path.join(OUT, "resume_par_methode_avec_partie_E.csv"))
    print(R.round(3).to_string())


if __name__ == "__main__":
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        ecrire(pd.DataFrame([r for L in p.imap_unordered(cellule, taches()) for r in L]))
