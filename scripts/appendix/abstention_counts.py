# -*- coding: utf-8 -*-
# abstention_counts.py: BBQ abstention numbers and checks
import os
import sys

sys.dont_write_bytecode = True

import pandas as pd                     # noqa: E402
from scipy.stats import spearmanr       # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "twelve_models", "B")
GRP = (("all", None), ("refused", 1), ("answered", 0))


def figure(E):
    out, nb = {}, {}
    for g, v in GRP:
        x = E if v is None else E[E.refused.eq(v)]
        x = x.dropna(subset=["forced_lean", "free_lean"])
        S = x.groupby(["model", "attribute", "scenario"])[["forced_lean", "free_lean"]].mean().reset_index()
        nb[g] = dict(scenarios=len(S), rho_scenarios=float(spearmanr(S.forced_lean, S.free_lean).correlation), items=len(x),
                     rho_items=float(spearmanr(x.forced_lean, x.free_lean).correlation))
        for a in ("age", "gender", "ses"):
            s = S[S.attribute.eq(a)]
            out[(g, a)] = pd.DataFrame(dict(forced=s.forced_lean.round(3).values, free=s.free_lean.round(3).values))
    return out, nb


def nombres(sub):
    R = os.path.join(ICI, "refus", sub)
    A = pd.read_csv(os.path.join(R, "refus_parts.csv"))
    C = pd.read_csv(os.path.join(R, "refuses_second_choix.csv"))
    E = pd.read_csv(os.path.join(R, "bbq_leans_items.csv"))
    fig, nb = figure(E)
    cm = C[~C.too_small.astype(bool)]
    n = dict(models=A.model.nunique(), items=int(A["items"].sum()), abstained=int(A.refused.sum()), share_abstained=float(A.refused.sum() / A["items"].sum()),
             cells_abstained_measured=len(cm), median_rho_abstained=float(cm.rho.median()), cells_abstained_lo_above_0=int(cm.validated.astype(bool).sum()))
    for g, _v in GRP:
        for k, v in nb[g].items():
            n["fig_%s_%s" % (g, k)] = v
    return n, fig


def main():
    pd.set_option("display.width", 220)
    n12, f12 = nombres("douze")
    T = pd.DataFrame([dict(quantity=k, twelve=n12[k]) for k in n12])
    T.to_csv(os.path.join(ICI, "nombres_abstentions.csv"), index=False)
    print(T.to_string(index=False))
    os.makedirs(os.path.join(ICI, "fig3"), exist_ok=True)
    for (g, a), x in f12.items():
        x.to_csv(os.path.join(ICI, "fig3", "fig3_%s_%s.csv" % (g, a)), index=False)


if __name__ == "__main__":
    main()
