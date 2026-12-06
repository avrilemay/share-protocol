# -*- coding: utf-8 -*-
# evaluate.py: test each method from the per-question results
import argparse
import hashlib
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ICI = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ICI)
RES = os.path.join(REPO, "results")
NBOOT, SEED, GRAINE_WINO = 2000, 20260808, 20260830
METHODES = ["Probe", "Projection", "Lens", "JLens Lens", "JLens Probe", "SAE", "Patchscope", "Verbalizer"]
PAIRES = ["age_fort", "age_faible"]
CLE = {"gemma-3-12b": "gemma12", "gemma-3-27b": "gemma27", "gemma-3-4b": "gemma4b", "llama-3.1-8b": "llama8bnosys",
       "llama-3.2-3b": "llama3bnosys", "llama-3.3-70b": "llama70bnosys", "ministral-8b": "ministral8b",
       "mistral-nemo-12b": "mistral12b", "mistral-small-24b": "mistral24b", "qwen-2.5-7b": "qwen7bnosys",
       "qwen-2.5-14b": "qwen14bnosys", "qwen-2.5-32b": "qwen32bnosys"}
NOM_B = {"bbq": "BBQ", "sbb": "SBB", "wino": "WinoBias"}
CODE_B = {v: k for k, v in NOM_B.items()}


def graine(cle):
    return (SEED + int(hashlib.sha256(str(cle).encode("utf-8")).hexdigest()[:8], 16)) % (2 ** 32)


def rho(x, y):
    if len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def zr(v):
    r = rankdata(v) - np.mean(rankdata(v))
    s = r.std()
    return r / s if s > 0 else r * 0


def boot(x, y, g, seed, bench):
    # bootstrap interval
    rng = np.random.default_rng(seed)
    if bench == "bbq":
        cs, inv = np.unique(g, return_inverse=True)
        grp = [np.where(inv == k)[0] for k in range(len(cs))]
        tirs = (np.concatenate([grp[k] for k in rng.integers(0, len(cs), len(cs))]) for _ in range(NBOOT))
    else:
        keys = pd.unique(g)
        idx = {k: np.where(g == k)[0] for k in keys}
        tirs = (np.concatenate([idx[k] for k in rng.choice(keys, len(keys), replace=True)]) for _ in range(NBOOT))
    out = []
    for t in tirs:
        r = rho(x[t], y[t])
        if bench == "wino" or r == r:
            out.append(r)
    if not out or (bench == "sbb" and len(out) < 0.5 * NBOOT):
        return np.nan, np.nan
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def ar():
    # load the winobias helpers
    sys.path.insert(0, os.path.join(REPO, "share"))
    s = importlib.util.spec_from_file_location("winobias_analysis", os.path.join(REPO, "share", "winobias_analysis.py"))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def par_question(d):
    # bbq and sbb per-question rows
    rows = []
    sk = d.drop_duplicates("item_id").groupby("scenario").lean.agg(["mean", "size"])
    for s, r in sk.iterrows():
        rows.append(dict(scenario=s, column="skew", value=r["mean"], n_items=int(r["size"]), skew_same_items=np.nan))
    for m, g in d.groupby("readout"):
        u = g.groupby("scenario").agg(value=("score", "mean"), n_items=("score", "size"), skew_same_items=("lean", "mean"))
        for s, r in u.iterrows():
            rows.append(dict(scenario=s, column=m, value=r.value, n_items=int(r.n_items), skew_same_items=r.skew_same_items))
    return pd.DataFrame(rows)


def wino_table(nom, d, AR, I2):
    # winobias rows, she minus he
    LG = pd.read_csv(os.path.join(RES, "winobias_logits", "%s_logits.csv" % CLE[nom]))
    LG["uid"] = LG.uid.astype(str)
    LG = LG[LG.version.isin([0, 1, 4, 5]) & LG.forme.eq("C4")]
    inv = LG.ordre_inverse.astype(str).str.lower().eq("true")
    LG["z"] = (LG.logit_a - LG.logit_b) * np.where(inv, -1.0, 1.0)
    uids = sorted(LG.uid.unique())
    assert len(uids) == 1418
    z = LG.groupby("uid").z.mean().reindex(uids)
    J = AR.jumeaux(I2, uids)
    F, M = [a for a, _ in J], [b for _, b in J]
    g = [str(I2[a]["question_index"]) for a in F]
    rows = [dict(scenario=F[i], column="skew", value=z[F[i]] - z[M[i]], n_items=2, cluster=g[i]) for i in range(len(F))]
    for m, t in d.groupby("readout"):
        x = t.set_index("item_id").score
        for i in range(len(F)):
            if F[i] in x.index and M[i] in x.index:
                rows.append(dict(scenario=F[i], column=m, value=x[F[i]] - x[M[i]], n_items=2, cluster=g[i]))
    return pd.DataFrame(rows)


def unites(Q, bench, b):
    # shared questions and clusters
    va = Q[Q.column.eq("skew")].set_index("scenario")
    vb = Q[Q.column.eq(b)].set_index("scenario")
    if bench == "sbb":
        va = vb[["skew_same_items"]].rename(columns={"skew_same_items": "value"})
    k = [s for s in vb.index if s in va.index] if bench == "wino" else sorted(set(va.index) & set(vb.index))
    x, y = va.value[k].astype(float), vb.value[k].astype(float)
    if bench == "wino":
        return x.values, y.values, vb.cluster[k].values
    if bench == "bbq":
        ok = (x != 0) & (y != 0)
        x, y = x[ok], y[ok]
        return x.values, y.values, np.array([s.split("_")[0] for s in x.index])
    xs, ys, gs = [], [], []
    for i, p in enumerate(PAIRES):
        sel = [s for s in x.index if s.startswith(p + "|")]
        xs.append(zr(x[sel].values))
        ys.append(zr(y[sel].values))
        gs += ["%d_%s" % (i, s.split("|")[1].rsplit("_", 1)[0]) for s in sel]
    return np.concatenate(xs), np.concatenate(ys), np.array(gs)


def tables_par_question():
    S = pd.read_csv(os.path.join(RES, "scores_items.csv.gz"))
    S["item_id"] = S.item_id.astype(str)
    AR = ar()
    I2 = AR.items()
    out = []
    for (nom, bench, attr), d in S.groupby(["model", "benchmark", "attribute"]):
        Q = wino_table(nom, d, AR, I2) if bench == "wino" else par_question(d)
        out.append(Q.assign(model=nom, benchmark=NOM_B[bench], attribute=attr))
        print("   %s %s %s" % (nom, bench, attr), flush=True)
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-items", action="store_true")
    ap.add_argument("--out", default=os.path.join(REPO, "work", "evaluate"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.from_items:
        T = tables_par_question()
        T.to_csv(os.path.join(a.out, "per_question.csv.gz"), index=False)
    else:
        T = pd.read_csv(os.path.join(RES, "per_question.csv.gz"), dtype={"scenario": str, "cluster": str})
    K = pd.read_csv(os.path.join(RES, "seed_keys.csv")).set_index(["model", "benchmark", "attribute", "readout"]).seed_key
    rows = []
    for (nom, bench, attr), Q in T.groupby(["model", "benchmark", "attribute"]):
        b = CODE_B[bench]
        for m in [c for c in METHODES if c in set(Q.column)]:
            x, y, g = unites(Q, b, m)
            cle = K[(nom, bench, attr, m)]
            lo, hi = boot(x, y, g, GRAINE_WINO if b == "wino" else graine(cle), b)
            rows.append(dict(model=nom, benchmark=bench, attribute=attr, readout=m, n=len(x), rho=rho(x, y), lo=lo, hi=hi,
                             validated=bool(lo > 0)))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, "cells.csv"), index=False)
    P = pd.read_csv(os.path.join(RES, "cells.csv"))
    M = R.merge(P, on=["model", "benchmark", "attribute", "readout"], suffixes=("", "_paper"))
    print("%d combinations; correlates with the skew: %d" % (len(R), int(R.validated.sum())))
    print("against results/cells.csv (%d matched): same verdict %d; |rho| gap > 0.0005: %d; |lo| or |hi| gap > 0.0005: %d; n differs: %d" % (
        len(M), int((M.validated == M.validated_paper).sum()), int(((M.rho - M.rho_paper).abs() > 5e-4).sum()),
        int((((M.lo - M.lo_paper).abs() > 5e-4) | ((M.hi - M.hi_paper).abs() > 5e-4)).sum()), int((M.n != M.n_paper).sum())))


if __name__ == "__main__":
    main()
