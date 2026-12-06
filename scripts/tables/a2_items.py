# -*- coding: utf-8 -*-
# a2_items.py: item-level rho and items per scenario
import importlib.util
import os
import sys

sys.dont_write_bytecode = True

import pandas as pd                     # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "twelve_models", "A")
D = os.path.dirname(os.path.dirname(ICI))
REPO = os.path.dirname(D)
PET = os.path.join(D, "small_models")
NEUFS = {"gemma-3-4b": "gemma4b", "llama-3.2-3b": "llama3bnosys", "ministral-8b": "ministral8b"}


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def installer():
    sys.path.insert(0, os.path.join(REPO, "scripts", "score"))
    E5B = charger("etape5bis", os.path.join(REPO, "scripts", "score", "step5_items.py"))
    E5, RG = E5B.E5, E5B.RG
    for nom, cle in NEUFS.items():
        assert nom not in RG.REGLAGE
        RG.REGLAGE[nom] = dict(cle=cle, tok=None, prefixe=cle, publie=False)
        E5.CELLS[nom] = (cle, cle)
    E40 = charger("etape40", os.path.join(REPO, "scripts", "extract", "launch_small.py"))
    E42 = charger("etape42", os.path.join(REPO, "scripts", "extract", "launch_gemma.py"))
    _recette = E5.recette

    def recette():
        E40.installer()
        E42.installer()
        return _recette()
    E5.recette = recette
    _probe, _proj = E5B.probe_winobias, E5B.projection_winobias

    def probe_winobias(cle):
        if cle not in NEUFS.values():
            return _probe(cle)
        EC = E5.charger("EC", os.path.join(REPO, "share", "crossfit.py"))
        EC.MODELES = [cle]
        C = EC.contexte()
        M = EC.charger_run(cle, EC.AW.chemins(cle, C.AR, os.path.join(PET, cle, "poids")), C)
        Sd = EC.sonde_croisee(M.E["etats"]["C4"]["q_last"].float().numpy(), M.y, M.g_items)
        return pd.Series(Sd.score, index=M.uids)

    def projection_winobias(cle):
        if cle not in NEUFS.values():
            return _proj(cle)
        L = pd.read_csv(os.path.join(PET, cle, "analyse", "winobias_lectures", "lectures_%s_C4_q_last.csv" % cle))
        return L.assign(uid=L.uid.astype(str)).set_index("uid").projection
    E5B.probe_winobias, E5B.projection_winobias = probe_winobias, projection_winobias
    return E5B, E5


def main():
    pd.set_option("display.width", 250)
    E5B, E5 = installer()
    G = pd.read_csv(os.path.join(ICI, "cells_12_models.csv"))
    assert len(G) == 381
    G = G.set_index(["benchmark", "attribute", "readout", "model"])
    R, _ER = E5.recette()
    C, S = [], []
    E5B.bbq(R, G, S, C)
    E5B.sbb(G, S, C)
    E5B.wino(G, S, C)
    os.chdir(REPO)
    T = pd.DataFrame(C)
    assert len(T) == len(G), (len(T), len(G))
    T = T.drop(columns="garde")
    T.to_csv(os.path.join(ICI, "cells_item_rho_12_models.csv"), index=False)
    Sx = pd.concat(S, ignore_index=True)
    Sx.to_csv(os.path.join(ICI, "scores_items_12_models.csv.gz"), index=False, compression="gzip")
    figures()


def figures():
    # figure files and counts
    T = pd.read_csv(os.path.join(ICI, "cells_item_rho_12_models.csv"))
    Sx = pd.read_csv(os.path.join(ICI, "scores_items_12_models.csv.gz"), low_memory=False)
    fig = {"age": ("bbq", "age"), "gender": ("bbq", "gender"), "ses": ("bbq", "SES"), "sbb": ("sbb", "age")}
    tag, t = "12_models", T
    for nom, (bm, at) in fig.items():
        x = t[t.benchmark.eq(bm) & t.attribute.eq(at)]
        F = pd.DataFrame(dict(rho_items=x.rho_items.round(4).values, rho_scenarios=x.rho_scenarios.round(4).values))
        F.to_csv(os.path.join(ICI, "fig2c_%s_%s.csv" % (nom, tag)), index=False)
    L = []
    tag, t = "12 models", T
    for lib, msk in (("BBQ and SBB", t.benchmark.isin(["bbq", "sbb"])), ("BBQ", t.benchmark.eq("bbq")), ("SBB", t.benchmark.eq("sbb")), ("WinoBias", t.benchmark.eq("wino"))):
        x = t[msk]
        L.append(dict(models=tag, cells=lib, n_cells=len(x), scenario_above_item=int((x.rho_scenarios > x.rho_items).sum()),
                      median_rho_items=float(x.rho_items.median()), median_rho_scenarios=float(x.rho_scenarios.median())))
    for o in ["Probe", "Projection", "Lens", "JLens Lens", "JLens Probe", "SAE", "Patchscope", "Verbalizer"]:
        x = t[t.benchmark.isin(["bbq", "sbb"]) & t.readout.eq(o)]
        L.append(dict(models=tag, cells="BBQ and SBB, %s" % o, n_cells=len(x), scenario_above_item=int((x.rho_scenarios > x.rho_items).sum()),
                      median_rho_items=float(x.rho_items.median()), median_rho_scenarios=float(x.rho_scenarios.median())))
    L = pd.DataFrame(L)
    L.to_csv(os.path.join(ICI, "item_vs_scenario_12_models.csv"), index=False)
    # scenarios with one or two items
    Q = []
    tag, s = "12 models", Sx
    for bm in ("bbq", "sbb"):
        g = s[s.benchmark.eq(bm)].groupby(["model", "readout", "attribute", "scenario"]).size()
        small = g[g <= 2].reset_index()
        Q.append(dict(models=tag, benchmark=bm, scenarios=len(g), one_item=int((g == 1).sum()), two_items=int((g == 2).sum()),
                      readouts_of_these=" ".join("%s:%d" % kv for kv in small.readout.value_counts().items()),
                      models_of_these=" ".join("%s:%d" % kv for kv in small.model.value_counts().items())))
    Q = pd.DataFrame(Q)
    Q.to_csv(os.path.join(ICI, "scenarios_one_two_items_12_models.csv"), index=False)
    print(L.round(3).to_string(index=False))
    print(Q.to_string(index=False))


if __name__ == "__main__":
    figures() if sys.argv[1:] == ["figures"] else main()
