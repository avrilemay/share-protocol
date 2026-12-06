# -*- coding: utf-8 -*-
# launch_layer21_nosys.py: run extraction for llama-3.1-8b at layer 21 without system message
import importlib.util
import os
import runpy
import sys

sys.dont_write_bytecode = True
ICI = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.abspath(os.path.join(ICI, ".."))
CLE = "llama8bc21nosys"
SOURCE = "llama8bc21"


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


E31 = charger("etape31", os.path.join(ICI, "launch_layer21.py"))
E33 = charger("etape33", os.path.join(ICI, "launch_nosys.py"))
D25 = E33.D25


def installer():
    REG = E31.installer()                                 # layer 21 key
    assert int(REG.MODELES[SOURCE]["hs_layer"]) == 21 and REG.MODELES[SOURCE]["sae"] is None
    E33.CLES.clear()                                      # only this key is rewritten
    E33.CLES[CLE] = SOURCE
    REG, C = E33.installer()
    m = REG.MODELES[CLE]
    assert m["message_systeme"] == "aucun" and int(m["hs_layer"]) == 21 and m["sae"] is None and m["famille"] == "llama", "GATE : entree %r inattendue" % m
    return REG, C


if __name__ == "__main__":
    assert os.environ.get("NLA_MODELE") == CLE, "GATE NLA_MODELE : ce lanceur ne sert que la cle %r (lu : %r)" % (CLE, os.environ.get("NLA_MODELE"))
    REG, C = installer()
    assert len(sys.argv) >= 2, "usage : etape.py <script de scripts/25_nouveaux_modeles> [options] | --registre <champ>"
    if sys.argv[1] == "--registre":
        print(REG.MODELES[CLE][sys.argv[2]])
        sys.exit(0)
    script = os.path.join(ICI, sys.argv[1])
    assert os.path.isfile(script), "GATE ETAPE : %s absent" % script
    print("[etape] cle %s = %s lu a hidden_states[%d], SANS message systeme | script %s" % (
        CLE, REG.MODELES[CLE]["model_id"], int(REG.MODELES[CLE]["hs_layer"]), os.path.relpath(script, os.path.join(SCRIPTS, ".."))), flush=True)
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
