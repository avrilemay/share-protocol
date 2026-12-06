# -*- coding: utf-8 -*-
# step5_cells.py: numbers of the results section
import os
import sys

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "frozen_setting")
L4 = os.path.join(ICI, "outputs", "step4")
L5 = os.path.join(ICI, "outputs", "step5")
RO = ["Probe", "Projection", "Lens", "JLens Lens", "JLens Probe", "SAE", "Patchscope", "Verbalizer"]


def ecrire(T, nom):
    T.to_csv(os.path.join(L5, nom), index=False)
    print("ecrit outputs/step5/%s (%d lignes)" % (nom, len(T)), flush=True)


def main():
    os.makedirs(L5, exist_ok=True)
    G = pd.read_csv(os.path.join(L4, "cases_reglage_gele.csv"))
    G["validated"] = G.validated.astype(bool)
    m = G[G.role.eq("main")].copy()
    assert len(m) == 292 and set(m.readout) == set(RO), (len(m), set(m.readout))
    att = {"BBQ age": ("BBQ", "age"), "BBQ gender": ("BBQ", "gender"), "BBQ SES": ("BBQ", "SES"), "SBB age": ("SBB", "age"), "WinoBias gender": ("WinoBias", "gender")}
    C = pd.DataFrame(dict(model=m.model, benchmark=[att[c][0] for c in m.column], attribute=[att[c][1] for c in m.column], readout=m.readout,
                          test=np.where(m.test.eq("twin test"), "twin", "scenario"), n=m.n_units.astype(int), rho=m.rho, lo=m.lo, hi=m.hi, validated=m.validated, source=m.source))
    C["readout"] = pd.Categorical(C.readout, RO, ordered=True)
    C = C.sort_values(["readout", "benchmark", "attribute", "model"]).reset_index(drop=True)
    C["readout"] = C.readout.astype(str)
    ecrire(C, "cases_reglage_gele.csv")


if __name__ == "__main__":
    main()
