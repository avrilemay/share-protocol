# -*- coding: utf-8 -*-
# run_analysis_layer21_nosys.py: run a scoring script with the layer 21 key
import os
import runpy
import sys

sys.dont_write_bytecode = True
ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(ICI), "extract"))
import launch_layer21_nosys as E   # noqa: E402

if __name__ == "__main__":
    assert "NLA_MODELE" not in os.environ, "GATE : les analyses locales tournent sans NLA_MODELE, comme celles du 4 octobre"
    E.installer()
    script = os.path.join(ICI, sys.argv[1])
    assert os.path.isfile(script), "GATE : %s absent" % script
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
