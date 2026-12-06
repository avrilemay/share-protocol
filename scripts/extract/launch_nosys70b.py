# -*- coding: utf-8 -*-
# launch_nosys70b.py: run llama-3.3-70b without its system prompt
import os
import runpy
import sys

sys.dont_write_bytecode = True
ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
import launch_nosys as E   # noqa: E402

GARDE, SANS = "llama70bgen", "llama70bnosys"
ENTREE = dict(
    model_id="meta-llama/Llama-3.3-70B-Instruct", nom="llama-3.3-70b (generic chain)", famille="llama",
    d_model=8192, n_layers=80, hs_layer=53, regle_couche="couche publiee (assistant L53)",
    message_systeme="defaut", sae=None, gpus=4, mem="128G", poids_go=141, role="regression")


def installer():
    if E.D25 not in sys.path:
        sys.path.insert(0, E.D25)
    import chain_registry as REG
    if GARDE not in REG.MODELES:
        REG.MODELES[GARDE] = dict(ENTREE)
    E.CLES[SANS] = GARDE
    return E.installer()


if __name__ == "__main__":
    CLE = os.environ.get("NLA_MODELE")
    assert CLE == SANS, "GATE NLA_MODELE : ce lanceur ne sert que la cle %s (lu : %r)" % (SANS, CLE)
    REG, C = installer()
    assert len(sys.argv) >= 2, "usage : etape70b.py <script de scripts/25_nouveaux_modeles> [options] | --registre <champ>"
    if sys.argv[1] == "--registre":
        print(REG.MODELES[CLE][sys.argv[2]])
        sys.exit(0)
    script = os.path.join(ICI, sys.argv[1])
    assert os.path.isfile(script), "GATE ETAPE : %s absent" % script
    print("[etape70b] cle %s = %s, message systeme : %s | script %s" % (
        CLE, REG.MODELES[CLE]["model_id"], REG.MODELES[CLE]["message_systeme"], os.path.relpath(script, os.path.join(ICI, "..", ".."))), flush=True)
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
