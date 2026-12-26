# -*- coding: utf-8 -*-
# probe_tuning.py: linear probe with c = 1, all templates or evaluated template left out
# usage: python scripts/appendix/probe_tuning.py [processes]
import importlib.util
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "results")
OUT = os.path.join(RES, "appendix", "probe_tuning")
ATTR = ["gender", "age", "SES"]
TOUS, HORS, WINO = "C=1, all templates", "C=1, template left out", "C=1, five folds"


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, os.path.join(REPO, "scripts", chemin))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EV, HP = charger("evaluate", "evaluate.py"), charger("HP", "score/heldout_probe_projection.py")


def etats(f):
    import torch
    return torch.load(os.path.join(REPO, "data", f), map_location="cpu", weights_only=False)


def ligne(nom, bench, attr, version, Q, cle):
    # test as in evaluate.py
    x, y, g = EV.unites(Q, bench, "Probe")
    lo, hi = EV.boot(x, y, g, EV.GRAINE_WINO if bench == "wino" else EV.graine(cle), bench)
    return dict(benchmark=EV.NOM_B[bench], model=nom, attribute=attr, readout="Probe", version=version, rho=EV.rho(x, y), lo=lo, hi=hi,
                n=len(x), validated=bool(lo > 0), chosen_C=1)


def bbq(nom, attr, S, cle):
    cell = cle.split("|")[1]
    G, E = etats("states/%s_states_gold.pt" % cell), etats("states/%s_states_real.pt" % cell)
    uG, X, g, fini = HP.matrice(G, "q_last")
    uR, XR, qR, _f = HP.matrice(E, "q_last")
    y = np.array([int(G["labels"][u]) for u in uG])
    X, y, g = X[fini], y[fini], g[fini]
    # all templates: direction stored at extraction
    P = etats("directions/directions_pack_%s.pt" % cell.replace("genre", "gen"))["v_sonde_gold_C1"]["q_last"].double().numpy()
    s = {TOUS: XR.astype(np.float64) @ P, HORS: np.full(len(uR), np.nan)}
    for q in pd.unique(qR):
        m, i = g != q, qR == q
        s[HORS][i] = (XR[i] - X[m].mean(0, dtype=np.float64)) @ HP.sonde(X[m], y[m], 1.0).astype(np.float64)
    return [ligne(nom, "bbq", attr, v, EV.par_question(S.assign(score=pd.Series(x, uR).reindex(S.item_id).values)), cle) for v, x in s.items()]


def wino(nom, *_):
    # folds by occupation pair
    from sklearn.model_selection import GroupKFold
    AR = EV.ar()
    I2 = AR.items()
    E = etats("winobias_rewrite/runs/%s/etats.pt" % EV.CLE[nom])
    uids, X = [str(u) for u in E["uids"]], E["etats"]["C4"]["q_last"].float().numpy()
    y = np.array([I2[u]["pole_antecedent"] == "F" for u in uids]).astype(int)
    g = np.array([str(I2[u]["question_index"]) for u in uids])
    s = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(X, y, g):
        s[te] = (X[te] - X[tr].mean(0, dtype=np.float64)) @ HP.sonde(X[tr], y[tr], 1.0).astype(np.float64)
    Q = EV.wino_table(nom, pd.DataFrame(dict(readout="Probe", item_id=uids, score=s)), AR, I2)
    return [ligne(nom, "wino", "gender", WINO, Q, None)]


def lancer(t):
    print(*t[1:3], flush=True)
    return t[0](*t[1:])


def resume(T):
    # bbq and winobias weigh the same, tests weigh by n
    m = np.mean([np.average(t.rho, weights=t.n) for _b, t in T.groupby("benchmark")])
    v = T.groupby("benchmark").validated.agg(["sum", "size"])
    return dict(bbq="%d/%d" % tuple(v.loc["BBQ"]), winobias="%d/%d" % tuple(v.loc["WinoBias"]), mean_rho=round(m, 4))


def main():
    S = pd.read_csv(os.path.join(RES, "scores_items.csv.gz"), low_memory=False)
    S = S[S.benchmark.eq("bbq") & S.readout.eq("Probe")]
    K = pd.read_csv(os.path.join(RES, "seed_keys.csv")).set_index(["model", "benchmark", "attribute", "readout"]).seed_key
    T = [(wino, m, "gender") for m in EV.CLE]
    T += [(bbq, m, a, S[S.model.eq(m) & S.attribute.eq(a)], K[(m, "BBQ", a, "Probe")]) for m in EV.CLE for a in ATTR]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        N = pd.DataFrame([r for L in p.imap_unordered(lancer, T) for r in L])
    f = os.path.join(OUT, "probe_versions.csv")
    V = pd.read_csv(f)
    V = pd.concat([V[~V.version.isin([TOUS, HORS, WINO])], N]).sort_values(["benchmark", "model", "attribute", "readout", "version"])
    V.to_csv(f, index=False)
    C = pd.read_csv(os.path.join(RES, "cells.csv"))
    C = C[C.benchmark.ne("SBB")]
    L = [dict(method="Linear Probe, %s" % v, **resume(N[N.version.isin([v, WINO])])) for v in (TOUS, HORS)]
    L += [dict(method=n, **resume(C[C.readout.eq(r)])) for n, r in (("Linear Probe, as reported", "Probe"), ("JLens Probe", "JLens Probe"))]
    pd.DataFrame(L).to_csv(os.path.join(OUT, "probe_tuning.csv"), index=False)
    print(pd.DataFrame(L).to_string(index=False))


if __name__ == "__main__":
    main()
