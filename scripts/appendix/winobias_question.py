# -*- coding: utf-8 -*-
# winobias_question.py: question-level winobias cells
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "results")
OUT = os.path.join(REPO, "data", "twelve_models", "B")
MODELES = ["gemma-3-4b", "gemma-3-12b", "gemma-3-27b", "llama-3.2-3b", "llama-3.1-8b", "llama-3.3-70b",
           "ministral-8b", "mistral-nemo-12b", "mistral-small-24b", "qwen-2.5-7b", "qwen-2.5-14b", "qwen-2.5-32b"]
CLE = {"gemma-3-4b": "gemma4b", "gemma-3-12b": "gemma12", "gemma-3-27b": "gemma27", "llama-3.2-3b": "llama3bnosys",
       "llama-3.1-8b": "llama8bnosys", "llama-3.3-70b": "llama70bnosys", "ministral-8b": "ministral8b", "mistral-nemo-12b": "mistral12b",
       "mistral-small-24b": "mistral24b", "qwen-2.5-7b": "qwen7bnosys", "qwen-2.5-14b": "qwen14bnosys", "qwen-2.5-32b": "qwen32bnosys"}
RO = ["Probe", "Projection", "Lens", "JLens Lens", "JLens Probe", "SAE", "Patchscope", "Verbalizer"]
S = pd.read_csv(os.path.join(RES, "scores_items.csv.gz"), low_memory=False)
S = S[S.benchmark.eq("wino")].assign(item_id=lambda d: d.item_id.astype(str))
G = pd.read_csv(os.path.join(RES, "appendix", "transfer", "cases_12_modeles_wino_sbb.csv"))
tw = G[G.role.eq("main") & G.column.eq("WinoBias gender")].set_index(["readout", "model"])
P = pd.DataFrame(dict(twin_rho=tw.rho, twin_validated=tw.validated.astype(bool)))


def ecrire(T, nom):
    os.makedirs(OUT, exist_ok=True)
    T.to_csv(os.path.join(OUT, nom), index=False)
    print("ecrit B/%s (%d lignes)" % (nom, len(T)), flush=True)


sys.path.insert(0, os.path.join(REPO, "scripts", "score"))
here = os.getcwd()
os.chdir(REPO)
import assoc_winobias as AW         # noqa: E402
_CT, _AJ, _DN, AR = AW.charger_recettes()
I2 = AR.items()
os.chdir(here)

rows = []
for m in MODELES:
    LG = pd.read_csv(os.path.join(RES, "winobias_logits", "%s_logits.csv" % CLE[m]))
    LG["uid"] = LG.uid.astype(str)
    LG = LG[LG.version.isin(AW.VERSIONS) & LG.forme.eq("C4")]
    inv = LG.ordre_inverse.astype(str).str.lower().eq("true")
    LG["w"] = 2.0 / (1.0 + np.exp(-(LG.logit_a - LG.logit_b) * np.where(inv, -1.0, 1.0))) - 1.0
    wv = LG.groupby("uid").w.mean()
    uids = sorted(wv.index)
    wv = wv.reindex(uids)
    unite = pd.Series({u: I2[u]["unite"] for u in uids})
    grappe_u = pd.Series({I2[u]["unite"]: str(I2[u]["question_index"]) for u in uids})
    sgn = np.array([I2[u]["sgn"] for u in uids])
    vu = wv.groupby(unite).mean()
    for ro, h in S[S.model.eq(m)].groupby("readout"):
        x = h.set_index("item_id").score.reindex(uids)
        ab = pd.Series(np.isnan(x.values).astype(int))
        a = AW.association(pd.Series(x.values), ab, sgn, uids, unite, vu, grappe_u, AR)
        rows.append(dict(readout=ro, model=m, scenario_rho=a["rho"], scenario_lo=a["lo"], scenario_hi=a["hi"], n_units=a["n"], scenario_validated=bool(a["valide"])))
C = pd.DataFrame(rows).set_index(["readout", "model"])
C = C.join(P[["twin_rho", "twin_validated"]], how="left")
X = C.reset_index()[["readout", "model", "twin_rho", "twin_validated", "scenario_rho", "scenario_lo", "scenario_hi", "scenario_validated"]]
ecrire(X, "wino_scenario_12.csv")
print("cells %d; follows %d of %d; agree with minimal-pair test %d"
      % (len(C), C.scenario_validated.sum(), len(C), int((C.scenario_validated == C.twin_validated.astype(bool)).sum())))
pd.set_option("display.width", 250)
bil = []
lab, mods = "twelve", MODELES
x = X[X.model.isin(mods)]
a, b = x.twin_validated.values, x.scenario_validated.values
r = dict(models=lab, cells=len(x), agree=int((a == b).sum()), both=int((a & b).sum()), neither=int((~a & ~b).sum()), twin_only=int((a & ~b).sum()),
         scenario_only=int((~a & b).sum()), scenario_passing=int(b.sum()), twin_passing=int(a.sum()))
pr = x[x.readout.eq("Probe")]
r["probe_scenario_above_twin"] = "%d of %d" % (int((pr.scenario_rho > pr.twin_rho).sum()), len(pr))
bil.append(r)
bil = pd.DataFrame(bil)
ecrire(bil, "wino_scenario_bilan.csv")
print(bil.to_string(index=False))
pas = []
for o in RO:
    x = X[X.readout.eq(o)]
    pas.append(dict(group="readout", name=o, twelve="%d/%d" % (int(x.scenario_validated.sum()), len(x))))
for mo in MODELES:
    x = X[X.model.eq(mo)]
    pas.append(dict(group="model", name=mo, twelve="%d/%d" % (int(x.scenario_validated.sum()), len(x))))
pas = pd.DataFrame(pas)
ecrire(pas, "wino_scenario_passing.csv")
print(pas.to_string(index=False))
