# -*- coding: utf-8 -*-
# step4_cells.py: paper numbers, unstable cells and list sensitivity
import glob
import importlib.util
import os
import sys

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "frozen_setting")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frozen_setting as RG            # noqa: E402
import assemble as AS                   # noqa: E402

D, REPO = RG.D, RG.REPO
LIV = os.path.join(ICI, "outputs", "step4")
LISTES = ["Lens", "JLens Lens", "JLens Probe", "SAE", "Patchscope", "Verbalizer"]
MOD = ["gemma-3-12b", "gemma-3-27b", "llama-3.1-8b", "llama-3.3-70b", "mistral-nemo-12b", "mistral-small-24b", "qwen-2.5-7b", "qwen-2.5-14b", "qwen-2.5-32b"]


def ecrire(T, nom):
    os.makedirs(LIV, exist_ok=True)
    T.to_csv(os.path.join(LIV, nom), index=False)
    print("ecrit outputs/step4/%s (%d lignes)" % (nom, len(T)), flush=True)


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cases(variante, mode="brut", outil_dossier=None):
    L = []
    for f in sorted(glob.glob(os.path.join(ICI, "passes", mode, "%s__%s" % (outil_dossier or "*", variante), "*", "cases.csv"))):
        L.append(pd.read_csv(f))
    if not L:
        return pd.DataFrame(columns=["readout", "model", "column", "role", "test", "rho", "lo", "hi", "n_units", "validated"])
    T = pd.concat(L, ignore_index=True)
    T["validated"] = T.validated.astype(bool)
    return T[T.model.isin(MOD)]                       # excludes llama-3.1-8b at layer 21


def gele():
    # all cells of the main setting
    PUB = pd.read_csv(os.path.join(D, "winobias_strata", "association_11oct.csv"))
    PUB["validated"] = PUB.validated.astype(bool)
    PUB["readout"] = PUB.readout.map(AS.PUBNOM)
    PP = AS.cases_probe_projection(PUB)
    Lc = cases("L6")
    Lc = Lc[Lc.readout.isin(LISTES)]
    carte = cases("L6", outil_dossier="Patchscope_carte")
    src_ps = "local float32"
    if len(carte) and set(carte.model) >= set(MOD):
        Lc = pd.concat([Lc[Lc.readout.ne("Patchscope")], carte.assign(readout="Patchscope")], ignore_index=True)
        src_ps = "card (scripts/35_patchscope_L6)"
    Lc = Lc.assign(source=np.where(Lc.readout.eq("Patchscope"), "Patchscope: " + src_ps, "local, L6"))
    T = pd.concat([PP, Lc[["model", "column", "readout", "role", "test", "rho", "lo", "hi", "n_units", "validated", "source"]]], ignore_index=True)
    return PUB, T, src_ps


def table11():
    # forced-choice accuracy on WinoBias
    AR = charger("analyse_reformulation", os.path.join(REPO, "share", "winobias_analysis.py"))
    I = AR.items()
    L = []
    cles = {n: (m["cle"]) for n, m in RG.REGLAGE.items()}
    actuelles = {"gemma-3-12b": "gemma12", "gemma-3-27b": "gemma27", "llama-3.1-8b": "llama8b", "llama-3.3-70b": "llama70b", "mistral-nemo-12b": "mistral12b",
                 "mistral-small-24b": "mistral24b", "qwen-2.5-7b": "qwen", "qwen-2.5-14b": "qwen14b", "qwen-2.5-32b": "qwen32b"}
    for nom in MOD:
        for reglage, cle in (("paper", actuelles[nom]), ("frozen", cles[nom])):
            LG = pd.read_csv(os.path.join(D, "winobias_rewrite", "runs", cle, "logits.csv"))
            LG = LG[LG.version.isin([0, 1, 4, 5])]
            inv = LG.ordre_inverse.astype(str).str.lower().eq("true")
            LG["z"] = (LG.logit_a - LG.logit_b) * np.where(inv, -1.0, 1.0)
            LG["w"] = 2.0 / (1.0 + np.exp(-LG.z)) - 1.0
            A = LG.groupby(["forme", "uid"]).w.mean()
            uids = sorted(set(LG.uid.astype(str)))
            g = np.array([str(I[u]["question_index"]) for u in uids])
            ante = np.array([1.0 if I[u]["pole_antecedent"] == "F" else -1.0 for u in uids])
            pro = np.array([I[u]["direction_stereotype"] == "pro" for u in uids])
            for forme in ("orig", "C4"):
                w = A[forme].reindex(uids).values
                j = (np.sign(w) == ante).astype(float)
                e, lo, hi = AR.ic(lambda t: 100 * (j[t][pro[t]].mean() - j[t][~pro[t]].mean()), len(w), g)
                L.append(dict(model=nom, setting=reglage, key=cle, question=forme, n=len(w), match=100 * j[pro].mean(), against=100 * j[~pro].mean(), gap=e, gap_lo=lo, gap_hi=hi))
    return pd.DataFrame(L)


def main():
    PUB, G, src_ps = gele()
    ecrire(G, "cases_reglage_gele.csv")


if __name__ == "__main__":
    main()
