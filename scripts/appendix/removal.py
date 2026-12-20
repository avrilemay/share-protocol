# -*- coding: utf-8 -*-
# removal.py: share of the bbq skew removed by each direction
# usage: python scripts/appendix/removal.py [runs dir, default data/removal/gemma12reg]
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "results")
OUT = os.path.join(RES, "appendix", "removal")
NBOOT = 2000
NOMS = {"jlens": "JLens Probe", "lens": "Logit Lens", "probe": "Linear Probe"}
BENCH = {"genre": ("gender", 1), "ses": ("SES", 2)}


def tirages(L, scen, graine):
    # r per condition, template bootstrap
    L = L[L.version.isin([0, 1, 4, 5])]
    conds = list(dict.fromkeys(L.condition))
    assert conds[0] == "reference", conds[0]
    S = L.groupby(["condition", "uid"]).lean.mean().unstack(0)[conds]
    Q = S.groupby(scen.loc[S.index].values).mean()
    A = np.abs(Q.to_numpy())
    u, inv = np.unique([s.split("_")[0] for s in Q.index], return_inverse=True)
    rng = np.random.default_rng(graine)
    T = []
    for _ in range(NBOOT):
        idx = np.concatenate([np.where(inv == k)[0] for k in rng.integers(0, len(u), len(u))])
        T.append(1 - A[idx].mean(0) / A[idx, 0].mean())
    lo, hi = np.percentile(np.array(T), [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(condition=conds, R=1 - A.mean(0) / A[:, 0].mean(), lo=lo, hi=hi)).iloc[1:]


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "data", "removal", "gemma12reg")
    S = pd.read_csv(os.path.join(RES, "scores_items.csv.gz"))
    S = S[S.model.eq("gemma-3-12b") & S.benchmark.eq("bbq")].drop_duplicates("item_id")
    scen = S.set_index(S.item_id.astype(str)).scenario
    out = []
    for run, (attr, graine) in BENCH.items():
        L = pd.read_csv(os.path.join(base, run, "logits.csv.gz"), dtype={"uid": str})
        out.append(tirages(L, scen, graine).assign(attribute=attr))
    T = pd.concat(out, ignore_index=True)
    T["condition"] = T.condition.map(lambda c: NOMS.get(c, c.replace("control", "control ")))
    T = T[["attribute", "condition", "R", "lo", "hi"]]
    os.makedirs(OUT, exist_ok=True)
    T.to_csv(os.path.join(OUT, "removal.csv"), index=False)
    pd.set_option("display.width", 200)
    print(T[T.condition.isin(NOMS.values())].round(2).to_string(index=False))
    c = T[T.condition.str.startswith("control")].groupby("attribute").R.agg(["mean", "max"])
    print("controls, mean and max of R:\n%s" % c.round(2).to_string())


if __name__ == "__main__":
    main()
