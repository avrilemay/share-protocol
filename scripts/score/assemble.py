# -*- coding: utf-8 -*-
# assemble.py: build the main results table
import os
import sys

sys.dont_write_bytecode = True

import pandas as pd                     # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frozen_setting as RG                    # noqa: E402

D = RG.D
PUBNOM = {"Probe": "Probe", "Projection": "Projection", "Lens": "Lens", "J-lens": "JLens Probe", "Sparse autoencoder": "SAE", "Patchscope": "Patchscope", "Verbalizer": "Verbalizer"}


def cases_probe_projection(PUB):
    L = []
    for nom, m in RG.REGLAGE.items():
        if m["publie"]:
            x = PUB[PUB.model.eq(nom) & PUB.readout.isin(["Probe", "Projection"])]
            L.append(x.assign(source="paper table (no system message in this model)")[["model", "column", "readout", "role", "test", "rho", "lo", "hi", "n_units", "validated", "source"]])
            continue
        cle = m["cle"]
        C = pd.read_csv(os.path.join(D, "no_system_prompt", cle, "cases_avec_contre_sans_message_systeme.csv"))
        C = C[C.readout.isin(["Probe", "Projection"])]
        for r in C.itertuples():
            role, test = r.role, r.test
            if r.column == "SBB age":
                role, test = "annex", "association across scenarios, BBQ direction transferred to SBB"
            if r.column == "WinoBias gender" and r.readout == "Probe":
                role, test = "annex", "%s, BBQ gender Probe transferred to WinoBias" % r.test
            L.append(pd.DataFrame([dict(model=nom, column=r.column, readout=r.readout, role=role, test=test, rho=r.without_rho, lo=r.without_lo, hi=r.without_hi, n_units=r.without_n,
                                        validated=bool(r.without_validated), source="no_system_prompt/%s/cases_avec_contre_sans_message_systeme.csv" % cle)]))
        W = pd.read_csv(os.path.join(D, "no_system_prompt", cle, "probe_winobias_avec_et_sans.csv"))
        W = W[W.prompt.eq("without system message") & W.probe.eq("Probe trained on WinoBias")]
        assert len(W) == 2, (cle, len(W))
        for r in W.itertuples():
            L.append(pd.DataFrame([dict(model=nom, column="WinoBias gender", readout="Probe", role="main" if r.test == "twin test" else "annex", test=r.test, rho=r.rho, lo=r.lo, hi=r.hi, n_units=r.n,
                                        validated=bool(r.validated), source="no_system_prompt/%s/probe_winobias_avec_et_sans.csv" % cle)]))
    T = pd.concat(L, ignore_index=True)
    T["validated"] = T.validated.astype(bool)
    return T

