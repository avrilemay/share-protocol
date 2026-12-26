# -*- coding: utf-8 -*-
# probe_size.py: bbq linear probe trained on a share of the prompts of each template
# usage: python scripts/appendix/probe_size.py [states dir, default data/states]
import hashlib
import importlib.util
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "results")
OUT = os.path.join(RES, "appendix", "probe_size")
MODELES = {"gemma-3-12b": "gemma", "llama-3.1-8b": "llama8bnosys", "qwen-2.5-7b": "qwen7bnosys", "mistral-nemo-12b": "mistral12b"}
ATTR = {"gender": "genre", "age": "age"}
PARTS, TIRAGES = [0.1, 0.25, 0.5], 10


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, os.path.join(REPO, "scripts", chemin))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EV, HP = charger("evaluate", "evaluate.py"), charger("HP", "score/heldout_probe_projection.py")


def tirage(args):
    # rho of one draw, evaluated template left out
    import torch
    etats, nom, attr, f, t, S = args
    E = {k: torch.load(os.path.join(etats, "%s_%s_states_%s.pt" % (MODELES[nom], ATTR[attr], k)), map_location="cpu", weights_only=False)
         for k in ("gold", "real")}
    uG, X, g, fini = HP.matrice(E["gold"], "q_last")
    uR, XR, qR, _f = HP.matrice(E["real"], "q_last")
    y = np.array([int(E["gold"]["labels"][u]) for u in uG])
    X, y, g = X[fini], y[fini], g[fini]
    rng = np.random.default_rng(int(hashlib.sha256(("%s|%s|%s|%s" % (nom, ATTR[attr], f, t)).encode()).hexdigest()[:8], 16))
    k = np.zeros(len(y), bool)
    for q in np.unique(g):
        for c in (0, 1):
            i = np.where((g == q) & (y == c))[0]
            k[rng.choice(i, max(1, int(round(f * len(i)))), replace=False)] = True
    X, y, g, s = X[k], y[k], g[k], np.full(len(uR), np.nan)
    for q in pd.unique(qR):
        m = g != q
        v = HP.sonde(X[m], y[m], HP.choisir_c(X[m], y[m], g[m]))
        s[qR == q] = XR[qR == q] @ v - X[m].astype(np.float64).mean(0) @ v.astype(np.float64)
    Q = S.assign(score=pd.Series(s, uR).reindex(S.item_id).values).groupby("scenario")[["score", "lean"]].mean()
    return dict(model=nom, attribute=attr, share=f, draw=t, rho=EV.rho(Q.score.values, Q.lean.values))


def main():
    etats = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "data", "states")
    S = pd.read_csv(os.path.join(RES, "scores_items.csv.gz"), low_memory=False)
    S = S[S.benchmark.eq("bbq") & S.readout.eq("Probe")]
    S = {c: d[["item_id", "scenario", "lean"]] for c, d in S.groupby(["model", "attribute"])}
    with Pool() as p:
        R = pd.DataFrame(p.map(tirage, [(etats, m, a, f, t, S[(m, a)]) for a in ATTR for m in MODELES for f in PARTS for t in range(TIRAGES)], chunksize=1))
    T = R.pivot_table(index=["attribute", "model"], columns="share", values="rho")
    C = pd.read_csv(os.path.join(RES, "cells.csv"))
    C = C[C.benchmark.eq("BBQ")].set_index(["attribute", "model", "readout"]).rho.unstack()
    T = T.join(C[["Probe", "JLens Probe"]]).rename(columns={"Probe": 1.0}).loc[[(a, m) for a in ATTR for m in MODELES]].reset_index()
    os.makedirs(OUT, exist_ok=True)
    R.to_csv(os.path.join(OUT, "draws.csv"), index=False)
    T.to_csv(os.path.join(OUT, "probe_size.csv"), index=False)
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
