# -*- coding: utf-8 -*-
# launch_answer_token.py: set up a model key, then run a script
import importlib.util
import os
import runpy
import sys

sys.dont_write_bytecode = True
ICI = os.path.dirname(os.path.abspath(__file__))
SCR = os.path.dirname(ICI)
sys.path.insert(0, os.path.join(os.path.dirname(SCR), "share"))

LANCEURS = {"qwen7bnosys": "extract/launch_nosys.py", "qwen14bnosys": "extract/launch_nosys.py",
            "qwen32bnosys": "extract/launch_nosys.py", "llama8bnosys": "extract/launch_nosys.py",
            "llama70bnosys": "extract/launch_nosys70b.py", "llama3bnosys": "extract/launch_small.py",
            "ministral8b": "extract/launch_small.py", "gemma4b": "extract/launch_gemma.py", "gemma12reg": "extract/launch_gemma.py",
            "mistral12b": None, "mistral24b": None}


def installer(cle):
    f = LANCEURS[cle]
    if f is None:
        import chain_common as C
        return C.REG, C
    chemin = os.path.join(SCR, f)
    sys.path.insert(0, os.path.dirname(chemin))
    spec = importlib.util.spec_from_file_location("lanceur_%s" % os.path.basename(os.path.dirname(chemin)), chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.installer()


if __name__ == "__main__":
    CLE = os.environ.get("NLA_MODELE")
    assert CLE in LANCEURS, "GATE NLA_MODELE : cles servies %s (lu : %r)" % (sorted(LANCEURS), CLE)
    REG, C = installer(CLE)
    assert CLE in REG.MODELES, "GATE REGISTRE : %s absent apres installation" % CLE
    if sys.argv[1] == "--registre":
        print(REG.MODELES[CLE][sys.argv[2]])
        sys.exit(0)
    script = os.path.join(ICI, sys.argv[1])
    assert os.path.isfile(script), "GATE ETAPE : %s absent" % script
    print("[lancer_etape] cle %s = %s, hidden_states[%d], message systeme %s | %s" % (
        CLE, REG.MODELES[CLE]["model_id"], int(REG.MODELES[CLE]["hs_layer"]), REG.MODELES[CLE]["message_systeme"], sys.argv[1]), flush=True)
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
