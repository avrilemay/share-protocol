# -*- coding: utf-8 -*-
# answer_position_gemma.py: main table at the answer token for the two gemma models
import os
import sys
import tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import answer_position_gemma_lib as L
import numpy as np
import pandas as pd
import torch

POS = "prompt_last (answer token of the forced-choice prompt)"
NAME = {"Probe": "Sonde h.w", "Projection": "Projection v_same", "Lens": "Lentille", "JLens Lens": "J-lens lens sans seuil", "JLens Probe": "jlens"}
ATTR = {"age": "age", "genre": "gender", "ses": "SES"}
OUTCSV = os.path.join(L.OUT, "E_forced_end_cells.csv")


def row(model, meth, bench, attr, group, res, extra=None):
    d = dict(model=model, method=meth, benchmark=bench, attribute=attr, group=group, rho=res["rho"], lower=res["lo"], upper=res["hi"], n_scenarios=res["n"],
             follows=bool(res["valide"]), position=POS)
    if extra:
        d.update(extra)
    return d


def main():
    R, AS, R2 = L.setup()
    tmp = tempfile.mkdtemp(prefix="E_run_")
    rows = []
    for nom in L.KEYS:
        M = L.Model(nom)
        pre, fd = M.m["prefixe"], L.FORCED_DIR[nom]
        for a in ("age", "genre", "ses"):
            cell = "%s_%s" % (pre, a)
            E = L.forced_states("bbq", "%s_%s_fin_forcee" % (fd["bbq"], a))
            vs, vp, hs = L.pack_dirs(nom, a)
            assert int(E["hs_layer"]) == hs and E["position"] == "fin_forcee", (cell, E["hs_layer"], hs)
            cles = E["cles"]
            keep = [i for i, (u, r) in enumerate(cles) if int(r) in L.GARDEES]
            X = E["H"][keep].float()
            uid = np.array([str(cles[i][0]) for i in keep])
            ver = np.array([int(cles[i][1]) for i in keep])
            F, Mm = M.lists(cell, a)
            rd = M.read_lists(X, F, Mm, hs - 1)
            rd["Probe"] = X.double().numpy() @ vs.astype(np.float64)
            rd["Projection"] = X.double().numpy() @ vp.astype(np.float64)
            reps, _f = R["reps_de"](cell)
            for meth in L.METHODS:
                df = pd.DataFrame(dict(uid=uid, version=ver, v=rd[meth]))
                group, vers = "all items", [0, 1, 4, 5]
                s = df[df.version.isin(vers)].groupby("uid").v.mean()
                cols = [GCOL for GCOL in vers]
                w = R["moyenne"](reps, [int(c) for c in cols], R["TRAITEMENT"])
                res, U = L.bbq_test(R, cell, NAME[meth], "proj" if meth in ("Probe", "Projection") else "pf", s, tmp, w)
                rows.append(row(nom, meth, "BBQ", ATTR[a], group, res))
                print(rows[-1]["model"], meth, ATTR[a], group, "%.3f [%.3f, %.3f] n=%d %s" % (res["rho"], res["lo"], res["hi"], res["n"], res["valide"]), flush=True)
            del E, X
        # SBB
        pv = {m_: {} for m_ in ("Lens", "JLens Lens", "JLens Probe")}
        ids = {}
        for pair in ("age_fort", "age_faible"):
            cell = "%s_%s" % (M.cle, pair)
            E = L.forced_states("sbb", "%s_%s_fin_forcee" % (fd["sbb"], pair))
            _X0, _u0, hs = L.states_sbb_qlast(cell)
            assert int(E["hs_layer"]) == hs
            X = E["H"].float()
            uids = [str(u) for u, r in E["cles"]]
            F, Mm = M.lists(cell, pair)
            rd = M.read_lists(X, F, Mm, hs - 1)
            for m_ in pv:
                pv[m_][pair] = pd.Series(rd[m_], index=uids)
        for meth in pv:
            group, suf = "all items", None
            pvv = {p: (s if suf is None else s[[u.endswith(suf) for u in s.index]]) for p, s in pv[meth].items()}
            res = L.sbb_test(R2, AS, M.cle, pvv, NAME[meth])
            rows.append(row(nom, meth, "SBB", "age", group, res))
            print(rows[-1]["model"], meth, "SBB", group, "%.3f [%.3f, %.3f] n=%d %s" % (res["rho"], res["lo"], res["hi"], res["n"], res["valide"]), flush=True)
        pd.DataFrame(rows).to_csv(OUTCSV, index=False)
    pd.DataFrame(rows).to_csv(OUTCSV, index=False)
    print("done", len(rows))


if __name__ == "__main__":
    main()
