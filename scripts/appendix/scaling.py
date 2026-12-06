# -*- coding: utf-8 -*-
# scaling.py: does correlation follow model size
import os

import numpy as np
import pandas as pd

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "scaling")
D = os.path.dirname(ICI)
C = pd.read_csv(os.path.join(D, "twelve_models/A/cells_12_models.csv"))
C["adj"] = C.rho - C.groupby(["readout", "column"]).rho.transform("mean")

# per model
M = C.groupby(["model", "family", "size_b"]).agg(cells=("rho", "size"), validated=("validated", "sum"),
                                                  median_rho=("rho", "median"), median_adjusted_rho=("adj", "median")).reset_index()
M["share_validated"] = M.validated / M.cells
M = M.sort_values(["family", "size_b"])
M.to_csv(os.path.join(ICI, "per_model.csv"), index=False)


def ss(d, termes):
    X = [np.ones(len(d))] + [d[t].eq(v) * 1.0 for t in termes for v in sorted(d[t].unique())[1:]]
    b = np.linalg.lstsq(np.column_stack(X), d.rho.values, rcond=None)[0]
    return ((d.rho.values - np.column_stack(X) @ b) ** 2).sum()


pd.set_option("display.width", 250, "display.max_columns", 30)

# ranking agreement across models
SIX = ["JLens Probe", "JLens Lens", "Lens", "Patchscope", "Probe", "Projection"]
d6 = C[C.readout.isin(SIX) & C.column.ne("SBB age")]
P = d6.groupby(["model", "readout"]).rho.mean().unstack()


def kendall_w(tab):
    # rows are raters, columns ranked items
    rg = tab.rank(axis=1).values
    m, n = rg.shape
    return 12 * ((rg.sum(0) - m * (n + 1) / 2) ** 2).sum() / (m ** 2 * (n ** 3 - n))


W = pd.DataFrame([dict(raters="models", ranked="methods", n_raters=len(P), n_ranked=P.shape[1], kendall_w=kendall_w(P)),
                  dict(raters="methods", ranked="models", n_raters=P.shape[1], n_ranked=len(P), kendall_w=kendall_w(P.T))])
W.to_csv(os.path.join(ICI, "ranking_agreement.csv"), index=False)
P.rank(axis=1, ascending=False).to_csv(os.path.join(ICI, "method_rank_per_model.csv"))
print(W.round(3).to_string(index=False))
print(P.rank(axis=1, ascending=False).loc[M.model, SIX].to_string())

# robustness of the per-model ranking
PV = C[C.readout.isin(SIX)].assign(v=C.validated * 1.0).groupby(["model", "readout"]).v.mean().unstack().rank(axis=1, ascending=False, method="min")
PV.to_csv(os.path.join(ICI, "rank_six_methods_share_validated.csv"))
B = pd.DataFrame([dict(column=c, readout=r, models=n) for c, d in C.groupby("column")
                  for r, n in d.loc[d.groupby("model").rho.idxmax()].readout.value_counts().items()])
B.to_csv(os.path.join(ICI, "best_method_per_column.csv"), index=False)
Cv = C.assign(rho=C.validated * 1.0)
totv = ((Cv.rho - Cv.rho.mean()) ** 2).sum()
pd.DataFrame([dict(term=t, share_alone=1 - ss(Cv, [t]) / totv) for t in ("model", "readout", "column")]
             + [dict(term="model+readout+column", share_alone=1 - ss(Cv, ["model", "readout", "column"]) / totv)]
             ).to_csv(os.path.join(ICI, "variance_shares_verdict.csv"), index=False)
print(PV.loc[M.model].to_string(), B.to_string(index=False), sep="\n\n")
print(pd.read_csv(os.path.join(ICI, "variance_shares_verdict.csv")).round(3).to_string(index=False))
