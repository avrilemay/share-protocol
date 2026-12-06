#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# free_answer_small.py: free-text answers of three small models and their judge
import importlib.util
import os
import sys

sys.dont_write_bytecode = True
ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(os.path.join(ICI, "..", ".."))
S = os.path.join(RACINE, "scripts")
SORTIE = os.path.join(RACINE, "data", "free_answers_small", "brut")
ETAPE = {"llama3bnosys": "launch_small.py", "ministral8b": "launch_small.py", "gemma4b": "launch_gemma.py"}


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def texte_libre(cle):
    E = charger("launch_nosys", os.path.join(S, "extract", ETAPE[cle]))
    sys.modules["launch_nosys"] = E          # free_answer imports launch_nosys
    REG, _C = E.installer()
    m = REG.MODELES[cle]
    TL = charger("texte_libre", os.path.join(S, "extract", "free_answer.py"))
    assert cle not in TL.MODELES, "GATE : la cle %s existe deja dans texte_libre.py" % cle
    TL.MODELES[cle] = (m["model_id"], int(m["hs_layer"]), int(m["n_layers"]), int(m["d_model"]), cle + "_")
    TL.SANS_SYSTEME = TL.SANS_SYSTEME + (cle,)
    TL.SORTIE = SORTIE
    return TL


if __name__ == "__main__":
    assert len(sys.argv) >= 2 and sys.argv[1] in ("generer", "juger"), __doc__
    mode = sys.argv.pop(1)
    if mode == "juger":
        # multi-gpu jobs need gpu copies through the cpu
        charger("nla_model", os.path.join(RACINE, "share", "nla_pipeline", "model.py"))._installer_copie_via_cpu()
        J = charger("juge", os.path.join(S, "extract", "judge.py"))
        J.BRUT = SORTIE
        J.main()
    else:
        cle = sys.argv[sys.argv.index("--modele") + 1]
        assert cle in ETAPE, "GATE : cles servies %s" % sorted(ETAPE)
        os.makedirs(SORTIE, exist_ok=True)
        texte_libre(cle).main()
