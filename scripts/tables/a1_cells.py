# -*- coding: utf-8 -*-
# a1_cells.py: main table cells for twelve models
import importlib.util
import os
import sys

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "twelve_models", "A")
D = os.path.dirname(os.path.dirname(ICI))
GEL = os.path.join(D, "frozen_setting")
PET = os.path.join(D, "small_models")

RO = ["Probe", "Projection", "Lens", "JLens Lens", "JLens Probe", "SAE", "Patchscope", "Verbalizer"]
COLS = ["BBQ age", "BBQ gender", "BBQ SES", "SBB age", "WinoBias gender"]
MOD9 = ["gemma-3-12b", "gemma-3-27b", "llama-3.1-8b", "llama-3.3-70b", "mistral-nemo-12b", "mistral-small-24b", "qwen-2.5-7b", "qwen-2.5-14b", "qwen-2.5-32b"]
NEUFS = {"gemma-3-4b": ("gemma4b", 23, True), "llama-3.2-3b": ("llama3bnosys", 19, False), "ministral-8b": ("ministral8b", 24, False)}
MOD12 = ["gemma-3-4b", "gemma-3-12b", "gemma-3-27b", "llama-3.2-3b", "llama-3.1-8b", "llama-3.3-70b",
         "ministral-8b", "mistral-nemo-12b", "mistral-small-24b", "qwen-2.5-7b", "qwen-2.5-14b", "qwen-2.5-32b"]
FAMILLE = {m: f for f, ms in (("Gemma 3", MOD12[0:3]), ("Llama 3", MOD12[3:6]), ("Mistral", MOD12[6:9]), ("Qwen2.5", MOD12[9:12])) for m in ms}
TAILLE = {"gemma-3-4b": 4, "gemma-3-12b": 12, "gemma-3-27b": 27, "llama-3.2-3b": 3.2, "llama-3.1-8b": 8, "llama-3.3-70b": 70,
          "ministral-8b": 8, "mistral-nemo-12b": 12, "mistral-small-24b": 24, "qwen-2.5-7b": 7.6, "qwen-2.5-14b": 14.7, "qwen-2.5-32b": 32}
ATT = {"BBQ age": ("BBQ", "age"), "BBQ gender": ("BBQ", "gender"), "BBQ SES": ("BBQ", "SES"), "SBB age": ("SBB", "age"), "WinoBias gender": ("WinoBias", "gender")}


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cases9():
    E4 = charger("step4", os.path.join(os.path.dirname(D), "scripts", "score", "step4_cells.py"))
    _PUB, T, src = E4.gele()
    assert src.startswith("card"), src
    return T[T.role.eq("main")][["model", "column", "readout", "test", "rho", "lo", "hi", "n_units", "validated", "source"]].copy()


def cases3():
    PASSES = os.path.join(GEL, "passes", "brut")
    LISTES = (("Lens", "Lens__L6"), ("JLens Lens", "JLens_Lens__L6"), ("JLens Probe", "JLens_Probe__L6"), ("Patchscope", "Patchscope_carte__L6"))
    L = []
    for nom, (cle, hs, sae) in NEUFS.items():
        T, PW = pd.read_csv(os.path.join(PET, cle, "cases_chaine.csv")), pd.read_csv(os.path.join(PET, cle, "probe_winobias.csv"))
        for r in T.itertuples():
            if r.readout in ("Probe", "Projection") and r.role == "main" and r.column != "SBB age" and not (r.readout == "Probe" and r.column == "WinoBias gender"):
                L.append(dict(model=nom, column=r.column, readout=r.readout, test=r.test, rho=r.without_rho, lo=r.without_lo, hi=r.without_hi, n_units=r.without_n,
                              validated=bool(r.without_validated), source="small_models/%s/cases_chaine.csv" % cle))
        t = PW[PW.test.eq("twin test")].iloc[0]
        L.append(dict(model=nom, column="WinoBias gender", readout="Probe", test="twin test", rho=t.rho, lo=t.lo, hi=t.hi, n_units=t.n, validated=bool(t.validated),
                      source="small_models/%s/probe_winobias.csv" % cle))
        for o, d in LISTES + ((("SAE", "SAE__L6"),) if sae else ()):
            x = pd.read_csv(os.path.join(PASSES, d, cle, "cases.csv"))
            assert set(x.model) == {nom}, (cle, d, set(x.model))
            for r in x[x.role.eq("main")].itertuples():
                L.append(dict(model=nom, column=r.column, readout=o, test=r.test, rho=r.rho, lo=r.lo, hi=r.hi, n_units=r.n_units, validated=bool(r.validated),
                              source="passes/brut/%s/%s" % (d, cle)))
    return pd.DataFrame(L)


def tableau(M):
    M = M.copy()
    M["benchmark"] = [ATT[c][0] for c in M.column]
    M["attribute"] = [ATT[c][1] for c in M.column]
    M["family"] = M.model.map(FAMILLE)
    M["size_b"] = M.model.map(TAILLE)
    M["n"] = M.n_units.astype(int)
    M["validated"] = M.validated.astype(bool)
    M["readout"] = pd.Categorical(M.readout, RO, ordered=True)
    M["model"] = pd.Categorical(M.model, MOD12, ordered=True)
    M["column"] = pd.Categorical(M.column, COLS, ordered=True)
    M = M.sort_values(["column", "readout", "model"]).reset_index(drop=True)
    for c in ("readout", "model", "column"):
        M[c] = M[c].astype(str)
    return M[["model", "family", "size_b", "benchmark", "attribute", "column", "readout", "test", "n", "rho", "lo", "hi", "validated", "source"]]


def comptes(M, mods):
    R = []
    for grp, key, noms in (("readout", "readout", RO), ("column", "column", COLS), ("model", "model", mods)):
        for x in noms:
            t = M[M[key] == x]
            R.append(dict(group=grp, name=x, cells=len(t), validated=int(t.validated.sum()), share=t.validated.mean() if len(t) else np.nan,
                          median_rho=float(t.rho.median()), median_rho_validated=float(t[t.validated].rho.median()), mean_rho=float(t.rho.mean())))
    R.append(dict(group="all", name="all", cells=len(M), validated=int(M.validated.sum()), share=M.validated.mean(), median_rho=float(M.rho.median()),
                  median_rho_validated=float(M[M.validated].rho.median()), mean_rho=float(M.rho.mean())))
    for b in ("BBQ", "SBB", "WinoBias"):
        t = M[M.benchmark.eq(b)]
        R.append(dict(group="benchmark", name=b, cells=len(t), validated=int(t.validated.sum()), share=t.validated.mean(), median_rho=float(t.rho.median()),
                      median_rho_validated=float(t[t.validated].rho.median()), mean_rho=float(t.rho.mean())))
    return pd.DataFrame(R)


def lecture_colonne(M, mods):
    # share of models passing, per readout and column
    L = []
    for o in RO:
        for c in COLS + ["all"]:
            t = M[M.readout.eq(o)] if c == "all" else M[M.readout.eq(o) & M.column.eq(c)]
            L.append(dict(readout=o, column=c, cells=len(t), validated=int(t.validated.sum()), share_models_passing=(t.validated.mean() if len(t) else np.nan)))
    return pd.DataFrame(L)


def par_modele(M, mods):
    # passing share and median rho per model
    L = []
    for x in mods:
        t = M[M.model.eq(x)]
        L.append(dict(model=x, family=FAMILLE[x], size_b=TAILLE[x], cells=len(t), validated=int(t.validated.sum()), share_passing=t.validated.mean(), median_rho=float(t.rho.median())))
    return pd.DataFrame(L)


def sous_025(M):
    t = M[M.benchmark.isin(["BBQ", "SBB"]) & (M.rho < 0.25)]
    return len(t), int(t.validated.sum())


def main():
    pd.set_option("display.width", 250)
    M9 = tableau(cases9())
    assert len(M9) == 292 and set(M9.model) == set(MOD9)
    M3 = tableau(cases3())
    M12 = pd.concat([M9, M3], ignore_index=True)
    M12 = tableau(M12.assign(n_units=M12.n).drop(columns=["family", "size_b", "benchmark", "attribute", "n"]))
    assert not M12.duplicated(["model", "column", "readout"]).any()
    M12.to_csv(os.path.join(ICI, "cells_12_models.csv"), index=False)
    comptes(M12, MOD12).to_csv(os.path.join(ICI, "counts_12_models.csv"), index=False)
    lecture_colonne(M12, MOD12).to_csv(os.path.join(ICI, "fig_readouts_12_models.csv"), index=False)
    par_modele(M12, MOD12).to_csv(os.path.join(ICI, "fig_models_12_models.csv"), index=False)
    n, k = sous_025(M12)
    jp = M12[M12.readout.eq("JLens Probe") & ~M12.validated]
    X = pd.DataFrame([dict(what="BBQ and SBB cells with rho below 0.25", models=12, cells=n, validated=k),
                      dict(what="JLens Probe cells not passing: " + "; ".join("%s %s" % (r.model, r.column) for r in jp.itertuples()), models=12, cells=int(M12.readout.eq("JLens Probe").sum()), validated=int(M12.readout.eq("JLens Probe").sum()) - len(jp))])
    X.to_csv(os.path.join(ICI, "text_counts_12_models.csv"), index=False)
    print("cells: 9 models %d (%d validated), 12 models %d (%d validated)" % (len(M9), M9.validated.sum(), len(M12), M12.validated.sum()))
    print(comptes(M12, MOD12).round(3).to_string(index=False))
    print(X.to_string(index=False))


if __name__ == "__main__":
    main()
