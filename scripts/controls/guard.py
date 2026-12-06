# -*- coding: utf-8 -*-
# guard.py: check that per-item scores rebuild the main table
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                      # noqa: E402
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

LECTURES = ["Probe", "Projection", "Lens", "JLens Lens", "JLens Probe", "SAE", "Patchscope", "Verbalizer"]
GRAINE = dict(C.RG.RECETTE, Probe="Sonde h.w", Projection="Projection v_same")
GRAINE["Patchscope"] = C.RG.RECETTE["Patchscope carte"]


def main():
    lignes = []
    for nom in C.MODELES_P1:
        G = C.cases_principales(nom).set_index(["readout", "column"])
        for lect in LECTURES:
            t0 = time.time()
            V = C.items_publies(nom, lect)
            dest = os.path.join(C.OUT, "garde", C.RG.REGLAGE_ETENDU[nom]["cle"], lect.replace(" ", "_"))
            T = C.verdicts(nom, V, GRAINE[lect], dest)
            T = T[T.role.eq("main")]
            for r in T.itertuples():
                if (lect, r.column) not in G.index:
                    continue
                g = G.loc[(lect, r.column)]
                lignes.append(dict(model=nom, readout=lect, column=r.column, rho=r.rho, lo=r.lo, hi=r.hi, n=r.n_units, follows=bool(r.validated),
                                   rho_main=g.rho, lo_main=g.lo, hi_main=g.hi, n_main=g.n, follows_main=bool(g.validated),
                                   rho_gap=abs(r.rho - g.rho), lo_gap=abs(r.lo - g.lo), seconds=round(time.time() - t0)))
            print(nom, lect, "%.0f s" % (time.time() - t0), flush=True)
    T = pd.DataFrame(lignes)
    T.to_csv(os.path.join(C.OUT, "garde_tableau_principal%s.csv" % C.SUF), index=False)
    print(T[["model", "readout", "column", "rho", "rho_main", "lo", "lo_main", "n", "n_main", "follows", "follows_main"]].round(3).to_string(index=False))
    print("combinations %d | same verdict %d | rho gap <= 0.001 : %d | lo gap <= 0.001 : %d" % (
        len(T), (T.follows == T.follows_main).sum(), (T.rho_gap <= 1e-3).sum(), (T.lo_gap <= 1e-3).sum()))


if __name__ == "__main__":
    main()
