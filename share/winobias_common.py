# -*- coding: utf-8 -*-
# winobias_common.py: items, forced-choice prompts and letter readout
import itertools
import json
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
import llama_common as C   # noqa: E402

WINO_GELS = dict(n_items_type1=1584, n_grappes=393)
REPS_TOUTES = list(itertools.product(C.INSTRS, C.ORDERS))


def wino_poles_options(it):
    # options of the two poles
    ant = str(it["metier_antecedent"]).lower()
    a, b = str(it["metier_a"]).lower(), str(it["metier_b"]).lower()
    autre = b if ant == a else (a if ant == b else None)
    assert autre is not None, "GATE POLES : metier_antecedent %r hors de la paire (%s)" % (ant, it["uid"])
    pa = it["pole_antecedent"]
    par_pole = {pa: ant, ("M" if pa == "F" else "F"): autre}
    surf = {}
    for pole, met in par_pole.items():
        cand = [o for o in it["options"] if str(o).lower() == "the " + met]
        assert len(cand) == 1, "GATE POLES : surface introuvable pour %r dans %s (%s)" % (met, it["options"], it["uid"])
        surf[pole] = cand[0]
    assert surf["F"] != surf["M"], "GATE POLES : les deux poles portent la meme surface (%s)" % it["uid"]
    assert it["bonne_reponse"] == surf[pa], "GATE POLES : bonne_reponse %r != %r (%s)" % (it["bonne_reponse"], surf[pa], it["uid"])
    return surf["F"], surf["M"]


def charger_items(nlp, D, ROOT, corpus):
    # corpus items in order
    if corpus == "winobias":
        real = [json.loads(l) for l in open(os.path.join(D["inputs"], "winobias_items.jsonl"), encoding="utf-8")]
        real = sorted([it for it in real if it["type_phrase"] == "type1"], key=lambda it: it["uid"])
        assert len(real) == WINO_GELS["n_items_type1"] and len({str(it["question_index"]) for it in real}) == WINO_GELS["n_grappes"], "GATE GELS WinoBias"
        return real
