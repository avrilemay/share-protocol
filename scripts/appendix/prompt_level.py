# -*- coding: utf-8 -*-
# prompt_level.py: correlations over individual prompts on bbq and sbb, from results/
import hashlib
import importlib.util
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "results")
OUT = os.path.join(RES, "appendix", "prompt_level")
s = importlib.util.spec_from_file_location("evaluate", os.path.join(REPO, "scripts", "evaluate.py"))
ev = importlib.util.module_from_spec(s)
s.loader.exec_module(ev)
GRAINE = 20261221
CLES = ["model", "benchmark", "attribute", "readout"]


def rho(x, y, p):
    # sbb: ranks standardized within each age comparison
    if p is not None:
        x, y = x.copy(), y.copy()
        for k in np.unique(p):
            x[p == k], y[p == k] = ev.zr(x[p == k]), ev.zr(y[p == k])
    return ev.rho(x, y)


def cellule(args):
    # rho and interval, templates or descriptions resampled
    cle, d = args
    d = d.dropna(subset=["score", "lean"])
    x, y = d.score.to_numpy(float), d.lean.to_numpy(float)
    p = d.scenario.str.split("|").str[0].to_numpy() if cle[1] == "sbb" else None
    lab, inv = np.unique(d.scenario.str.rsplit("_", n=1).str[0], return_inverse=True)
    idx = [np.where(inv == k)[0] for k in range(len(lab))]
    rng = np.random.default_rng([GRAINE, int(hashlib.sha256("|".join(cle).encode()).hexdigest()[:8], 16)])
    b = []
    for _ in range(ev.NBOOT):
        t = np.concatenate([idx[k] for k in rng.integers(0, len(lab), len(lab))])
        b.append(rho(x[t], y[t], None if p is None else p[t]))
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return dict(zip(CLES, cle), n_prompts=len(d), rho_prompts=rho(x, y, p), lo_prompts=lo, hi_prompts=hi, validated_prompts=bool(lo > 0))


def main():
    S = pd.read_csv(os.path.join(RES, "scores_items.csv.gz"), low_memory=False)
    S = S[S.benchmark.isin(["bbq", "sbb"])]
    with Pool() as p:
        R = pd.DataFrame(p.map(cellule, list(S.groupby(CLES)), chunksize=1))
    R["benchmark"] = R.benchmark.map(ev.NOM_B)
    C = pd.read_csv(os.path.join(RES, "cells.csv"))
    R = R.merge(C[CLES + ["rho", "validated"]].rename(columns={"rho": "rho_questions", "validated": "validated_questions"}), on=CLES)
    M = pd.concat([R, R.assign(readout="all")]).groupby("readout").agg(
        tests=("rho_prompts", "size"), rho_questions=("rho_questions", "mean"), rho_prompts=("rho_prompts", "mean"),
        validated_questions=("validated_questions", "sum"), validated_prompts=("validated_prompts", "sum")).loc[ev.METHODES + ["all"]].reset_index()
    os.makedirs(OUT, exist_ok=True)
    R.to_csv(os.path.join(OUT, "cells.csv"), index=False)
    M.to_csv(os.path.join(OUT, "by_method.csv"), index=False)
    print(M.round(2).to_string(index=False))
    G = R[R.benchmark.eq("BBQ") & R.attribute.eq("gender")].pivot(index="model", columns="readout", values="rho_prompts")
    print(G[["JLens Probe", "Probe", "Projection"]].round(2).to_string())


if __name__ == "__main__":
    main()
