# -*- coding: utf-8 -*-
# patchscope_small.py: patchscope for the small models
import os
import sys

sys.dont_write_bytecode = True
ICI = os.path.dirname(os.path.abspath(__file__))
D35 = os.path.abspath(ICI)
sys.path.insert(0, D35)
import patchscope as PL6                # noqa: E402

NOUVEAUX = {
    "llama-3.2-3b": dict(depot="meta-llama/Llama-3.2-3B-Instruct", couche=19, nom="llama-3.1-8b", etats=("llama3bnosys", "llama3bnosys", False)),
    "ministral-8b": dict(depot="mistralai/Ministral-8B-Instruct-2410", couche=24, nom="mistral-nemo-12b", etats=("ministral8b", "ministral8b", False)),
    "gemma-3-4b": dict(depot="google/gemma-3-4b-it", couche=23, nom="gemma-3-12b", etats=("gemma4b", "gemma4b", False)),
}
DIM = {"llama-3.2-3b": (3072, 28), "ministral-8b": (4096, 36), "gemma-3-4b": (2560, 34)}


def installer():
    for nom, m in NOUVEAUX.items():
        assert nom not in PL6.MODELES and nom not in PL6.DIMENSIONS, "GATE : %s deja dans patchscope" % nom
        assert any(v["nom"] == m["nom"] for v in PL6.MODELES.values()), "GATE : listes L6 de %s introuvables" % m["nom"]
        assert 0 < m["couche"] <= DIM[nom][1], nom
        PL6.MODELES[nom] = dict(m)
        PL6.DIMENSIONS[nom] = DIM[nom]
    return PL6


if __name__ == "__main__":
    a = sys.argv[1:]
    i = a.index("--modele") + 1 if "--modele" in a else len(a)
    assert i < len(a) and a[i] in NOUVEAUX, "GATE --modele : ce lanceur ne sert que %s" % sorted(NOUVEAUX)
    depot = os.environ.get("NLA_PS_DEPOT")
    assert depot in (None, NOUVEAUX[a[i]]["depot"]), "GATE DEPOT : %s descendu, %s attendu" % (depot, NOUVEAUX[a[i]]["depot"])
    installer()
    sys.argv = [os.path.join(D35, "patchscope.py")] + a
    PL6.main()
