# -*- coding: utf-8 -*-
# 05_jlens.py: fit the J-lens for a registry model
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
for _p in (ICI, os.path.abspath(os.path.join(ICI, "..", "..", "share"))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import chain_registry as REG   # noqa: E402
import fit_jlens as F       # noqa: E402

for _cle, _m in REG.MODELES.items():
    assert _cle not in F.MODELES, "GATE CLE : %r existe deja dans fit_jlens.MODELES" % _cle
    F.MODELES[_cle] = (_m["model_id"], int(_m["hs_layer"]) - 1, int(_m["d_model"]))

if __name__ == "__main__":
    import torch
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        os.environ["NLA_COPIE_VIA_CPU"] = "1"          # route GPU copies through CPU
    F.main()
