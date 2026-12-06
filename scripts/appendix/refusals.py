# -*- coding: utf-8 -*-
# refusals.py: refusal analysis for nine or twelve models
import importlib.util
import os
import sys

sys.dont_write_bytecode = True
ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "twelve_models", "B")
D = os.path.dirname(os.path.dirname(ICI))
REPO = os.path.dirname(D)
L6 = os.path.join(D, "frozen_setting")


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    sys.modules[nom] = m
    spec.loader.exec_module(m)
    return m


RP = charger("reglage_petits", os.path.join(REPO, "scripts", "score", "frozen_setting_small.py"))
RG = RP.RG
sys.modules["frozen_setting"] = RG                       # refusals_frozen imports this name
for nom, m in RP.PETITS.items():
    assert nom not in RG.REGLAGE
    RG.REGLAGE[nom] = m
RP.E40.installer()
RP.E42.installer()
E5 = charger("etape5_refus", os.path.join(REPO, "scripts", "appendix", "refusals_frozen.py"))
assert len(E5.CELLS) == 12, len(E5.CELLS)
E5.LIV = os.path.join(ICI, "refus", "douze")
E5.main()
