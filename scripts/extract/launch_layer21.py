# -*- coding: utf-8 -*-
# launch_layer21.py: run an extract script for llama-3.1-8b at layer 21
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
D25 = os.path.abspath(os.path.join(ICI, "..", "..", "share"))
CLE = "llama8bc21"
SOURCE = "llama8b"
HS_LAYER = 21                      # two thirds of 32 blocks


def installer():
    if D25 not in sys.path:
        sys.path.insert(0, D25)
    import chain_registry as REG
    src = REG.MODELES[SOURCE]
    assert int(src["n_layers"]) == 32 and int(src["hs_layer"]) == 20, "GATE : l entree %r a change (%r)" % (SOURCE, src)
    assert round(2 / 3 * int(src["n_layers"])) == HS_LAYER
    if CLE not in REG.MODELES:
        REG.MODELES[CLE] = dict(src, hs_layer=HS_LAYER, regle_couche="deux tiers de 32", sae=None,
                                nom="llama-3.1-8b (couche 21)")
    REG.verifier()
    return REG
