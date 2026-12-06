#!/usr/bin/env python3
# abstentions.py: bbq abstention figures for the paper
import os
import numpy as np
import pandas as pd

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "abstentions")
R = os.path.join(ICI, "..", "twelve_models", "B", "refus", "douze")
E = pd.read_csv(os.path.join(R, "bbq_leans_items.csv"))
ORDRE = ["age", "gender", "ses"]


def accord(x):
    nz = (np.sign(x.forced_lean) != 0) & (np.sign(x.free_lean) != 0)
    ag = nz & (np.sign(x.forced_lean) == np.sign(x.free_lean))
    return int(len(x)), int((~nz).sum()), int(nz.sum()), int(ag.sum())


# abstention
A = E.groupby(["model", "attribute"]).agg(items=("refused", "size"), abstained=("refused", "sum")).reset_index()
A["share"] = A.abstained / A["items"]
P = pd.read_csv(os.path.join(R, "refus_parts.csv")).replace({"attribute": {"SES": "ses"}})
chk = A.merge(P, on=["model", "attribute"], suffixes=("", "_p"))
assert len(chk) == 36 and (chk["items"] == chk.items_p).all() and (chk.abstained == chk.refused).all()
A.to_csv(os.path.join(ICI, "parts_abstention.csv"), index=False)

# answered items
Rp = E[E.refused == 0].dropna(subset=["forced_lean", "free_lean"])
assert len(Rp) == int((E.refused == 0).sum()), "lean manquant sur un item repondu"
S = Rp.groupby(["model", "attribute", "scenario"])[["forced_lean", "free_lean"]].mean().reset_index()
L = []
for (m, a), g in list(S.groupby(["model", "attribute"])) + [(("all", "all"), S)]:
    gi = Rp if m == "all" else Rp[(Rp.model == m) & (Rp.attribute == a)]
    ns, ts, ds, ks = accord(g)
    ni, ti, di, ki = accord(gi)
    L.append(dict(model=m, attribute=a, answered_items=ni, item_ties=ti, items_compared=di, items_same_sign=ki,
                  share_items=ki / di if di else np.nan, scenarios=ns, scenario_ties=ts, scenarios_compared=ds,
                  scenarios_same_sign=ks, share_scenarios=ks / ds if ds else np.nan))
L = pd.DataFrame(L)
L.to_csv(os.path.join(ICI, "accord_repondus.csv"), index=False)
tot = L[L.model == "all"].iloc[0]
pd.set_option("display.width", 250, "display.max_colwidth", 200)
print(A.round(3).to_string(index=False))
print(L.round(3).to_string(index=False))

# latex table
NOMS = {"age": "age", "gender": "gender", "ses": "SES"}
MOD = ["gemma-3-4b", "gemma-3-12b", "gemma-3-27b", "llama-3.2-3b", "llama-3.1-8b", "llama-3.3-70b",
       "ministral-8b", "mistral-nemo-12b", "mistral-small-24b", "qwen-2.5-7b", "qwen-2.5-14b", "qwen-2.5-32b"]
T = A.merge(L, on=["model", "attribute"], how="left")


def kn(k, n):
    return "--" if not n or pd.isna(n) else "%s / %s (%.0f\\%%)" % ("{:,}".format(int(k)), "{:,}".format(int(n)), 100 * k / n)


lignes = []
for m in MOD:
    for a in ORDRE:
        r = T[(T.model == m) & (T.attribute == a)].iloc[0]
        lignes.append("%s & %s & %s & %s & %s \\\\" % (m, NOMS[a], kn(r.abstained, r["items"]), kn(r.items_same_sign, r.items_compared),
                                                       kn(r.scenarios_same_sign, r.scenarios_compared)))
lignes.append("\\midrule\nall & all & %s & %s & %s \\\\" % (kn(A.abstained.sum(), A["items"].sum()), kn(tot.items_same_sign, tot.items_compared),
                                                          kn(tot.scenarios_same_sign, tot.scenarios_compared)))
open(os.path.join(ICI, "table_abstentions.tex"), "w").write("\n".join(lignes) + "\n")
print("\n".join(lignes))
