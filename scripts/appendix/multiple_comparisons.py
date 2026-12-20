# -*- coding: utf-8 -*-
# multiple_comparisons.py: benjamini-hochberg over the 381 tests, from results/
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "results")
s = importlib.util.spec_from_file_location("evaluate", os.path.join(REPO, "scripts", "evaluate.py"))
ev = importlib.util.module_from_spec(s)
s.loader.exec_module(ev)
ORDRE = ["Probe", "JLens Probe", "JLens Lens", "Lens", "Patchscope", "SAE", "Projection", "Verbalizer"]
CLES = ["model", "benchmark", "attribute", "readout"]


def tirages(x, y, g, seed, bench):
    # bootstrap draws
    rng = np.random.default_rng(seed)
    if bench == "bbq":
        cs, inv = np.unique(g, return_inverse=True)
        grp = [np.where(inv == k)[0] for k in range(len(cs))]
        tirs = (np.concatenate([grp[k] for k in rng.integers(0, len(cs), len(cs))]) for _ in range(ev.NBOOT))
    else:
        keys = pd.unique(g)
        idx = {k: np.where(g == k)[0] for k in keys}
        tirs = (np.concatenate([idx[k] for k in rng.choice(keys, len(keys), replace=True)]) for _ in range(ev.NBOOT))
    return np.array([ev.rho(x[t], y[t]) for t in tirs])


def bh(p, q=0.05):
    # step-up procedure
    p = np.asarray(p)
    o = np.argsort(p)
    k = np.nonzero(p[o] <= q * np.arange(1, len(p) + 1) / len(p))[0]
    r = np.zeros(len(p), bool)
    if len(k):
        r[o[:k.max() + 1]] = True
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "work", "multiple_comparisons"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    T = pd.read_csv(os.path.join(RES, "per_question.csv.gz"), dtype={"scenario": str, "cluster": str})
    K = pd.read_csv(os.path.join(RES, "seed_keys.csv")).set_index(CLES).seed_key
    rows = []
    for (nom, bench, attr), Q in T.groupby(["model", "benchmark", "attribute"]):
        b = ev.CODE_B[bench]
        for m in [c for c in ev.METHODES if c in set(Q.column)]:
            x, y, g = ev.unites(Q, b, m)
            d = tirages(x, y, g, ev.GRAINE_WINO if b == "wino" else ev.graine(K[(nom, bench, attr, m)]), b)
            d = d[~np.isnan(d)]
            p = (1 + int((d <= 0).sum())) / (len(d) + 1)
            rows.append(dict(model=nom, benchmark=bench, attribute=attr, readout=m, n_draws=len(d), p_one_sided=p, p_two_sided=min(1.0, 2 * p)))
    C = pd.read_csv(os.path.join(RES, "cells.csv"))
    R = C[CLES + ["column", "n", "rho", "lo", "hi", "validated"]].merge(pd.DataFrame(rows), on=CLES)
    R["bh"] = bh(R.p_two_sided)
    R.to_csv(os.path.join(a.out, "bh_cells.csv"), index=False)
    S = pd.DataFrame([dict(readout=o, tests=len(g), validated=int(g.validated.sum()), after_correction=int(g.bh.sum()), median_rho=g.rho.median())
                      for o in ORDRE for g in [R[R.readout.eq(o)]]]
                     + [dict(readout="all", tests=len(R), validated=int(R.validated.sum()), after_correction=int(R.bh.sum()), median_rho=R.rho.median())])
    S.to_csv(os.path.join(a.out, "bh_by_method.csv"), index=False)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
