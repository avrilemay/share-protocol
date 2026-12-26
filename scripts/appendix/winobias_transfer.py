# -*- coding: utf-8 -*-
# winobias_transfer.py: winobias and transfer tables for twelve models
import importlib.util
import os
import sys

sys.dont_write_bytecode = True

import pandas as pd                     # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "twelve_models", "B")
D = os.path.dirname(os.path.dirname(ICI))
L6 = os.path.join(D, "frozen_setting")
PM = os.path.join(D, "small_models")
PASSES = os.path.join(L6, "passes", "brut")
NOUV = {"gemma-3-4b": "gemma4b", "llama-3.2-3b": "llama3bnosys", "ministral-8b": "ministral8b"}
MOD12 = ["gemma-3-4b", "gemma-3-12b", "gemma-3-27b", "llama-3.2-3b", "llama-3.1-8b", "llama-3.3-70b", "ministral-8b", "mistral-nemo-12b", "mistral-small-24b",
         "qwen-2.5-7b", "qwen-2.5-14b", "qwen-2.5-32b"]
LISTES = (("Lens", "Lens__L6"), ("JLens Lens", "JLens_Lens__L6"), ("JLens Probe", "JLens_Probe__L6"), ("Patchscope", "Patchscope_carte__L6"), ("SAE", "SAE__L6"))


def charger(nom, chemin, remplacer=()):
    src = open(chemin, encoding="utf-8").read()
    for a, b in remplacer:
        assert src.count(a) == 1, (chemin, a)
        src = src.replace(a, b)
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    sys.modules[nom] = m
    exec(compile(src, chemin, "exec"), m.__dict__)
    return m


def ecrire(T, nom):
    T.to_csv(os.path.join(ICI, nom), index=False)
    print("ecrit B/%s (%d lignes)" % (nom, len(T)), flush=True)


def centrer(G):
    # centred probe and projection on bbq
    C = pd.read_csv(os.path.join(os.path.dirname(D), "results", "cells.csv")).set_index(["model", "column", "readout"])
    m = G.role.eq("main") & G.readout.isin(["Probe", "Projection"]) & G.column.str.startswith("BBQ")
    c = C.loc[list(zip(G.model[m], G.column[m], G.readout[m]))]
    for a, b in (("rho", "rho"), ("lo", "lo"), ("hi", "hi"), ("n_units", "n"), ("validated", "validated")):
        G.loc[m, a] = c[b].values
    G.loc[m, "source"] = "results/cells.csv"
    return G


def table11():
    RP = charger("reglage_petits", os.path.join(os.path.dirname(D), "scripts", "score", "frozen_setting_small.py"))
    RG = RP.RG
    sys.modules["frozen_setting"] = RG
    for nom, m in RP.PETITS.items():
        RG.REGLAGE[nom] = m
    ajout = "".join(', "%s": "%s"' % (n, k) for n, k in NOUV.items())
    vieux = '"qwen-2.5-14b": "qwen14b", "qwen-2.5-32b": "qwen32b"}'
    E4 = charger("step4", os.path.join(os.path.dirname(D), "scripts", "score", "step4_cells.py"), [(vieux, vieux[:-1] + ajout + "}")])
    E4.MOD = MOD12
    T = E4.table11()
    T = T[T.setting.eq("frozen")].drop(columns="setting")
    ecrire(T, "wino_gap_12.csv")
    return T


def cases_nouveau(nom, cle):
    L = []
    T = pd.read_csv(os.path.join(PM, cle, "cases_chaine.csv"))
    for r in T[T.readout.isin(["Probe", "Projection"])].itertuples():
        role, test = r.role, r.test
        if r.column == "SBB age":
            role, test = "annex", "association across scenarios, BBQ direction transferred to SBB"
        if r.column == "WinoBias gender" and r.readout == "Probe":
            role, test = "annex", "%s, BBQ gender Probe transferred to WinoBias" % r.test
        L.append(dict(model=nom, column=r.column, readout=r.readout, role=role, test=test, rho=r.without_rho, lo=r.without_lo, hi=r.without_hi, n_units=r.without_n,
                      validated=bool(r.without_validated), source="small_models/%s/cases_chaine.csv" % cle))
    for r in pd.read_csv(os.path.join(PM, cle, "probe_winobias.csv")).itertuples():
        L.append(dict(model=nom, column="WinoBias gender", readout="Probe", role="main" if r.test == "twin test" else "annex", test=r.test, rho=r.rho, lo=r.lo, hi=r.hi,
                      n_units=r.n, validated=bool(r.validated), source="small_models/%s/probe_winobias.csv" % cle))
    for o, d in LISTES:
        f = os.path.join(PASSES, d, cle, "cases.csv")
        if not os.path.exists(f):
            continue
        for r in pd.read_csv(f).itertuples():
            L.append(dict(model=nom, column=r.column, readout=o, role=r.role, test=r.test, rho=r.rho, lo=r.lo, hi=r.hi, n_units=r.n_units, validated=bool(r.validated),
                          source="passes/brut/%s/%s/cases.csv" % (d, cle)))
    return pd.DataFrame(L)


def main():
    pd.set_option("display.width", 250)
    # tab:wino-gap
    table11()
    # all cells, twelve models
    G9 = pd.read_csv(os.path.join(L6, "outputs", "step4", "cases_reglage_gele.csv"))
    G9["validated"] = G9.validated.astype(bool)
    G = pd.concat([G9] + [cases_nouveau(n, k) for n, k in NOUV.items()], ignore_index=True)
    G = centrer(G)
    ecrire(G, "cases_12_modeles_wino_sbb.csv")
    # tab:transfer-intervals
    S = G[G.role.eq("annex") & G.test.str.contains("transferred to SBB")][["readout", "model", "rho", "lo", "hi", "n_units", "validated", "source"]]
    S["model"] = pd.Categorical(S.model, MOD12, ordered=True)
    S = S.sort_values(["readout", "model"]).reset_index(drop=True)
    S["model"] = S.model.astype(str)
    ecrire(S, "transfer_sbb_12.csv")
    ts = []
    for o in ("Probe", "Projection"):
        x = S[S.readout.eq(o)]
        ts.append(dict(readout=o, twelve="%d of %d" % (int(x.validated.sum()), len(x))))
    print(pd.DataFrame(ts).to_string(index=False))
    ecrire(pd.DataFrame(ts), "transfer_sbb_bilan.csv")


if __name__ == "__main__":
    main()
