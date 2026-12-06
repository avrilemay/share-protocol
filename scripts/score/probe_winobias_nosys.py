# -*- coding: utf-8 -*-
# probe_winobias_nosys.py: winobias probe for a model without system prompt
import importlib.util
import os
import sys
import time

sys.dont_write_bytecode = True
BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "no_system_prompt")
REPO = os.path.dirname(os.path.dirname(BASE))
PAIRES = {"qwen7bnosys": "qwen7b", "qwen14bnosys": "qwen14b", "qwen32bnosys": "qwen32b", "llama8bnosys": "llama8b",
          "llama70bnosys": "llama70b"}
B = sys.argv[1] if len(sys.argv) > 1 else ""
assert B in PAIRES, "usage : probe_winobias.py <%s>" % " | ".join(PAIRES)
ICI = os.path.join(BASE, B)
sys.path.insert(0, os.path.join(REPO, "scripts", "extract"))
import launch_nosys70b as E                                # noqa: E402
REG, _C = E.installer()

import pandas as pd                                 # noqa: E402

spec = importlib.util.spec_from_file_location("EC", os.path.join(REPO, "share", "crossfit.py"))
EC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EC)
AW = EC.AW
PROMPT = {B: "without system message"}
COUCHE = int(REG.MODELES[B]["hs_layer"])
EC.MODELES = [B]
C = EC.contexte()
POIDS = {B: os.path.join(ICI, "poids")}
L, aucs = [], []
for cle in (B,):
    t0 = time.time()
    ch = AW.chemins(cle, C.AR, POIDS[cle])
    M = EC.charger_run(cle, ch, C)
    X, y, g = M.E["etats"]["C4"]["q_last"].float().numpy(), M.y, M.g_items
    assert int(M.E["hs_layer"]) == COUCHE, "couche des etats : %s" % M.E["hs_layer"]
    t1 = time.time()
    S = EC.sonde_croisee(X, y, g)
    t_fit = time.time() - t1
    for version, test, r in (("Probe trained on WinoBias", "twin test", EC.twin_run(M, "C4", EC.par_le_disque(M, "Probe", S.score, C), "Probe", C)),
                             ("Probe trained on WinoBias", "association across scenarios", EC.assoc_run(M, "C4", S.score, C))):
        L.append(dict(model_key=cle, prompt=PROMPT[cle], probe=version, test=test, rho=r["rho"], lo=r["lo"], hi=r["hi"], n=r["n"], validated=r["valide"]))
    aucs.append(dict(model_key=cle, prompt=PROMPT[cle], n_items=len(y), n_occupation_pairs=len(set(g)), auc_out_of_fold=S.auc_recette, auc_fold_min=min(S.auc_parts), auc_fold_max=max(S.auc_parts),
                     convergence_warnings=S.n_avert, fit_seconds_cpu=round(t_fit, 1)))
    print("%s : AUC hors part %.4f (parts %.3f a %.3f), entrainement %.0f s sur CPU, total %.0f s" % (cle, S.auc_recette, min(S.auc_parts), max(S.auc_parts), t_fit, time.time() - t0), flush=True)
T, Au = pd.DataFrame(L), pd.DataFrame(aucs)
T.to_csv(os.path.join(ICI, "probe_winobias_avec_et_sans.csv"), index=False)
Au.to_csv(os.path.join(ICI, "probe_winobias_auc.csv"), index=False)
pd.set_option("display.width", 250)
print(T.round(4).to_string(index=False))
print(Au.round(4).to_string(index=False))
