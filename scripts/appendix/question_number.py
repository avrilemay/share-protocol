# -*- coding: utf-8 -*-
# question_number.py: significant bbq tests redone on random subsets of questions, from results/
import hashlib
import importlib.util
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "results")
OUT = os.path.join(RES, "appendix", "question_number")
s = importlib.util.spec_from_file_location("evaluate", os.path.join(REPO, "scripts", "evaluate.py"))
ev = importlib.util.module_from_spec(s)
s.loader.exec_module(ev)
GABARITS, NSOUS, NBOOT = [5, 8, 10, 15], 100, 1000      # two questions per template
CLES = ["model", "attribute", "readout"]


def borne(x, y, g, rng):
    # lower bound, template bootstrap
    lab, inv = np.unique(g, return_inverse=True)
    idx = [np.where(inv == k)[0] for k in range(len(lab))]
    tirs = rng.integers(0, len(lab), (NBOOT, len(lab)))
    if len({len(i) for i in idx}) > 1:
        return np.nanpercentile([ev.rho(x[t], y[t]) for t in (np.concatenate([idx[k] for k in r]) for r in tirs)], 2.5)
    t = np.stack(idx)[tirs].reshape(NBOOT, -1)
    rx, ry = (r - r.mean(1, keepdims=True) for r in (rankdata(x[t], axis=1), rankdata(y[t], axis=1)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanpercentile((rx * ry).sum(1) / np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1)), 2.5)


def cellule(args):
    # share of the subsets that stay significant
    cle, x, y, g = args
    out = dict(zip(CLES, cle))
    for n in GABARITS:
        rng = np.random.default_rng(int(hashlib.sha256("|".join(map(str, (*cle, n))).encode()).hexdigest()[:8], 16))
        sig = []
        for _ in range(NSOUS):
            k = np.isin(g, rng.choice(np.unique(g), n, replace=False))
            sig.append(borne(x[k], y[k], g[k], rng) > 0)
        out[str(2 * n)] = np.mean(sig)
    return out


def main():
    T = pd.read_csv(os.path.join(RES, "per_question.csv.gz"), dtype={"scenario": str, "cluster": str})
    C = pd.read_csv(os.path.join(RES, "cells.csv"))
    C = C[C.benchmark.eq("BBQ") & C.validated]
    Q = dict(list(T[T.benchmark.eq("BBQ")].groupby(["model", "attribute"])))
    with Pool() as p:
        R = pd.DataFrame(p.map(cellule, [((m, a, r), *ev.unites(Q[(m, a)], "bbq", r)) for m, a, r in C[CLES].values]))
    R = R.merge(C[CLES + ["rho"]], on=CLES)
    R["group"] = pd.cut(R.rho, [-1, 0.3, 0.5, 1], labels=["below 0.3", "0.3 to 0.5", "above 0.5"]).astype(str)
    R = pd.concat([R, R.assign(group="all")])
    n = [str(2 * k) for k in GABARITS]
    S = R.groupby("group", sort=False)[n].mean().join(R.group.value_counts().rename("tests"))
    S = S.loc[["below 0.3", "0.3 to 0.5", "above 0.5", "all"], ["tests"] + n].reset_index()
    os.makedirs(OUT, exist_ok=True)
    S.to_csv(os.path.join(OUT, "question_number.csv"), index=False)
    print(S.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
