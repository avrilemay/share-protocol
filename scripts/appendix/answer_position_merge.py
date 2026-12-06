# -*- coding: utf-8 -*-
# answer_position_merge.py: add gemma answer-token cells and summarize all models
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(ICI), "controls"))
import common as C                      # noqa: E402
import pandas as pd                     # noqa: E402

OUT = os.path.join(C.D, "answer_token", "analyse")
E = pd.read_csv(os.path.join(C.D, "answer_position_gemma", "E_long_both_positions.csv"))
E["column"] = E.benchmark + " " + E.attribute
E["pos"] = E.position.str.split(" ").str[0]
T = pd.read_csv(os.path.join(OUT, "cases_fin_forcee.csv"))
T = T[T.model.ne("gemma-3-12b") | T.column.eq("WinoBias gender")]
T = T[T.model.ne("gemma-3-27b")]
lignes = []
for nom in ("gemma-3-12b", "gemma-3-27b"):
    G = C.cases_principales(nom).set_index(["readout", "column"])
    for (k, col), g in E[E.model.eq(nom)].groupby(["method", "column"]):
        q, r = g[g.pos.eq("q_last")].iloc[0], g[g.pos.eq("prompt_last")].iloc[0]
        m = G.loc[(k, col)]
        lignes.append(dict(model=nom, readout=k, column=col, rho_q_last=m.rho, lo_q_last=m.lo, follows_q_last=bool(m.validated),
                           rho_answer=r.rho, lo_answer=r.lower, hi_answer=r.upper, n=r.n_scenarios, follows_answer=bool(r.follows)))
T = pd.concat([T, pd.DataFrame(lignes)], ignore_index=True)
T.to_csv(os.path.join(OUT, "cases_fin_forcee_avec_partie_E.csv"), index=False)


def resume(g):
    return pd.Series(dict(models=g.model.nunique(), combinations=len(g), follows_q_last=int(g.follows_q_last.sum()), follows_answer=int(g.follows_answer.sum()),
                          median_rho_q_last=g.rho_q_last.median(), median_rho_answer=g.rho_answer.median(), rho_up=int((g.rho_answer > g.rho_q_last).sum())))
R = pd.concat([T.groupby("readout", sort=False).apply(resume), pd.DataFrame([resume(T)], index=["all"])])
R.to_csv(os.path.join(OUT, "resume_par_methode_avec_partie_E.csv"))
pd.set_option("display.width", 220)
print(R.round(3).to_string())
