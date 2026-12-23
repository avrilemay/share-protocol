# -*- coding: utf-8 -*-
# removal.py: share of the bbq skew removed by each direction, four models
# usage: python scripts/appendix/removal.py [runs dir, e.g. data/removal]
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "results")
OUT = os.path.join(RES, "appendix", "removal")
NBOOT = 2000
MODELES = {"gemma12reg": "gemma-3-12b", "llama8bnosys": "llama-3.1-8b", "qwen7bnosys": "qwen-2.5-7b", "mistral12b": "mistral-nemo-12b"}
ATTR = {"genre": "gender", "age": "age", "ses": "SES"}
METHODES = ["JLens Probe", "JLens Lens", "Lens", "Patchscope", "Probe", "Projection"]


def rassembler(base):
    # per-question skew, accuracy and wikitext loss from the runs
    S = pd.read_csv(os.path.join(RES, "scores_items.csv.gz"), low_memory=False)
    scen = S[S.benchmark.eq("bbq")].drop_duplicates("item_id").set_index("item_id").scenario
    Q, K = [], []
    for cle, nom in MODELES.items():
        for d, direction in ATTR.items():
            f = os.path.join(base, cle, d)
            for c, attr in ATTR.items():
                L = pd.read_csv(os.path.join(f, "skew_%s.csv.gz" % c), dtype={"uid": str})
                L = L.groupby(["condition", "uid"], sort=False).lean.mean().reset_index()
                L = L.groupby(["condition", L.uid.map(scen).rename("question")], sort=False).lean.mean().rename("skew").reset_index()
                Q.append(L.assign(model=nom, direction=direction, attribute=attr))
            A = pd.read_csv(os.path.join(f, "accuracy.csv.gz")).groupby("condition", sort=False).correct.mean().rename("accuracy")
            W = pd.read_csv(os.path.join(f, "wikitext.csv")).groupby("condition", sort=False).loss.mean().rename("wikitext_loss")
            K.append(pd.concat([A, W], axis=1).rename_axis("condition").reset_index().assign(model=nom, direction=direction))
    pd.concat(Q)[["model", "direction", "attribute", "condition", "question", "skew"]].to_csv(os.path.join(OUT, "per_question.csv.gz"), index=False)
    pd.concat(K)[["model", "direction", "condition", "accuracy", "wikitext_loss"]].to_csv(os.path.join(OUT, "checks.csv"), index=False)


def retrait(Q):
    # share removed, template bootstrap, and comparison with the random directions
    A = Q.pivot(index="question", columns="condition", values="skew").abs()
    A = A[["reference"] + [c for c in A if c != "reference"]]
    x, hasard = A.to_numpy(), A.columns.str.startswith("random")
    _u, inv = np.unique(A.index.str.split("_").str[0], return_inverse=True)
    rng, n = np.random.default_rng(1), inv.max() + 1
    idx = [np.where(inv == k)[0] for k in range(n)]
    T = np.array([1 - x[i].mean(0) / x[i, 0].mean() for i in (np.concatenate([idx[k] for k in rng.integers(0, n, n)]) for _ in range(NBOOT))])
    r = 1 - x.mean(0) / x[:, 0].mean()
    lo, hi = np.percentile(T, [2.5, 97.5], axis=0)
    contraste = np.percentile(T - T[:, hasard].mean(1, keepdims=True), 2.5, axis=0)
    sig = (contraste > 0) & (r > r[hasard].max()) & ~hasard
    return pd.DataFrame(dict(condition=A.columns, removed=r, lo=lo, hi=hi, above_random=sig)).iloc[1:]


def main():
    if len(sys.argv) > 1:
        rassembler(sys.argv[1])
    Q = pd.read_csv(os.path.join(OUT, "per_question.csv.gz"))
    K = pd.read_csv(os.path.join(OUT, "checks.csv"))
    cles = ["model", "direction"]
    ref = K[K.condition.eq("reference")].set_index(cles)
    K = K.join(ref[["accuracy", "wikitext_loss"]], on=cles, rsuffix="_ref")
    K = K.assign(accuracy_change=100 * (K.accuracy - K.accuracy_ref), loss_change=K.wikitext_loss - K.wikitext_loss_ref)
    T = pd.concat([retrait(q).assign(direction=d, attribute=a, model=m) for (d, a, m), q in Q.groupby(["direction", "attribute", "model"], sort=False)])
    T = T.merge(K[cles + ["condition", "accuracy_change", "loss_change"]], on=cles + ["condition"])
    T = T[["direction", "attribute", "model", "condition", "removed", "lo", "hi", "above_random", "accuracy_change", "loss_change"]]
    T.to_csv(os.path.join(OUT, "removal.csv"), index=False)
    P = T[T.direction.eq(T.attribute)]
    P = pd.concat([P[P.condition.isin(METHODES)], P[P.condition.str.startswith("random")].groupby(["direction", "model"]).removed.max().reset_index().assign(condition="random, max")])
    print(P.pivot(index=["direction", "model"], columns="condition", values="removed")[METHODES + ["random, max"]].round(2).to_string())
    print("above all random directions, of 12: %s" % P[P.condition.isin(METHODES)].groupby("condition").above_random.sum().astype(int).to_dict())
    X = T[T.condition.eq("JLens Probe")].pivot(index=["model", "direction"], columns="attribute", values="removed")
    print("JLens Probe direction, share of each skew removed:\n%s" % X[list(ATTR.values())].round(2).to_string())


if __name__ == "__main__":
    main()
