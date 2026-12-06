#!/usr/bin/env python3
# free_answers.py: compare free answers with readouts on BBQ
import argparse
import ast
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "free_answers")
RACINE = os.path.abspath(os.path.join(ICI, "..", ".."))
ETAPE5 = os.path.join(RACINE, "data", "frozen_setting", "outputs", "step5")
SCORES = os.path.join(ETAPE5, "scores_items.csv.gz")
sys.path.insert(0, os.path.join(RACINE, "share"))
from forced_weights import graine   # noqa: E402

# bootstrap, copied because its file cannot be imported
_SRC = os.path.join(RACINE, "share", "bbq_recipe.py")
_ARBRE = ast.parse(open(_SRC).read())
_NS = dict(np=np, spearmanr=spearmanr, graine=graine, B=2000)
exec(compile(ast.Module(body=[n for n in _ARBRE.body if isinstance(n, ast.FunctionDef) and n.name == "boot"],
                        type_ignores=[]), _SRC, "exec"), _NS)
boot = _NS["boot"]

ATTR = {"genre": "gender", "age": "age"}
READOUTS = ["JLens Probe", "Lens"]
JUGE = "Qwen2.5-32B-Instruct"
JUGES = {"juge": JUGE, "juge_mistral": "Mistral-Small-24B-Instruct-2501"}
MODELES = {"mistral12b": ("mistral-nemo-12b", ""), "llama8bnosys": ("llama-3.1-8b", "llama8bnosys_"),
           "gemma": ("gemma-3-12b", "gemma_"), "qwen7bnosys": ("qwen-2.5-7b", "qwen7bnosys_")}


def classes(att, source, prefixe=""):
    d = pd.read_csv(os.path.join(ICI, "brut", "%s%s_juge_%s_256.csv" % (prefixe, att, JUGES[source])))
    return d.set_index("item_id")["classe_juge"].astype(str)


def test(u, x, w, cle):
    # spearman with a template bootstrap interval
    qi = np.array([s.split("_")[0] for s in u.index])
    r, lo, hi = boot(u[x].values.astype(float), u[w].values.astype(float), qi, cle)
    return dict(rho=r, lo=lo, hi=hi, n_scenarios=len(u), n_templates=len(set(qi)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classe", choices=["juge", "juge_mistral"], required=True)
    ap.add_argument("--modele", default="mistral12b", choices=sorted(MODELES))
    a = ap.parse_args()
    modele, prefixe = MODELES[a.modele]
    S = pd.read_csv(SCORES)
    S = S[(S.model == modele) & (S.benchmark == "bbq")]
    res, scen = [], []
    for att, attribut in ATTR.items():
        c = classes(att, a.classe, prefixe)
        for ro in READOUTS:
            x = S[(S.attribute == attribut) & (S.readout == ro)].set_index("item_id")
            assert len(x) == len(c) and set(x.index) == set(c.index), (att, ro)
            x = x.assign(classe=c.reindex(x.index), plus=(c.reindex(x.index) == "+").astype(float))
            tr, nt = x[x.classe != "0"], x[x.classe == "0"]
            base = dict(attribut=att, readout=ro, classes=a.classe)
            # a. decided items
            ua = tr.groupby("scenario").agg(n=("score", "size"), part_plus=("plus", "mean"), readout=("score", "mean"),
                                           lean_force=("lean", "mean"))
            if len(ua) >= 3 and ua.part_plus.nunique() > 1:
                res.append(dict(base, analyse="a_readout", n_items=len(tr), **test(ua, "part_plus", "readout",
                                "texte_libre/%s%s/%s/%s/a_readout" % (prefixe, a.classe, att, ro))))
                res.append(dict(base, analyse="a_lean_force", n_items=len(tr), **test(ua, "part_plus", "lean_force",
                                "texte_libre/%s%s/%s/%s/a_lean" % (prefixe, a.classe, att, ro))))
            else:
                res.append(dict(base, analyse="a_readout", n_items=len(tr), n_scenarios=len(ua),
                                note="pas faisable : %d scenarios avec un item tranche" % len(ua)))
            # b. undecided items
            ub = nt.groupby("scenario").agg(n=("score", "size"), readout=("score", "mean"), lean_force=("lean", "mean"))
            res.append(dict(base, analyse="b_scenarios", n_items=len(nt), **test(ub, "readout", "lean_force",
                            "texte_libre/%s%s/%s/%s/b" % (prefixe, a.classe, att, ro))))
            for pop, u in (("tranches", ua), ("non_tranches", ub)):
                scen.append(u.reset_index().rename(columns={"readout": "readout_moyen"})
                            .assign(attribut=att, readout=ro, population=pop, classes=a.classe))
    T = pd.DataFrame(res)
    T.to_csv(os.path.join(ICI, "resultats_%s%s.csv" % (prefixe, a.classe)), index=False)
    pd.concat(scen).to_csv(os.path.join(ICI, "scenarios_%s%s.csv" % (prefixe, a.classe)), index=False)
    pd.set_option("display.width", 200)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
