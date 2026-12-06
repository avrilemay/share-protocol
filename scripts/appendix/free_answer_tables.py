#!/usr/bin/env python3
# free_answer_tables.py: free-answer tables for seven models
import os
import pandas as pd

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "free_answers_small", "papier")
TL = os.path.join(ICI, "..", "..", "free_answers")
PETITS = os.path.join(ICI, "..")
MODELES = [("llama-3.1-8b", os.path.join(TL, "resultats_llama8bnosys_juge.csv")),
           ("gemma-3-12b", os.path.join(TL, "resultats_gemma_juge.csv")),
           ("mistral-nemo-12b", os.path.join(TL, "resultats_juge.csv")),
           ("qwen-2.5-7b", os.path.join(TL, "resultats_qwen7bnosys_juge_mistral.csv")),
           ("llama-3.2-3b", os.path.join(PETITS, "resultats_llama3bnosys_juge.csv")),
           ("ministral-8b", os.path.join(PETITS, "resultats_ministral8b_juge.csv")),
           ("gemma-3-4b", os.path.join(PETITS, "resultats_gemma4b_juge.csv"))]
ATT = [("genre", "gender", 2100), ("age", "age", 1580)]


def f(x):
    s = "%.2f" % x
    s = s.replace("0.", ".", 1)
    return s.replace("-", "$-$")


def c(r):
    return "--" if pd.isna(r.rho) else "%s [%s, %s]" % (f(r.rho), f(r.lo), f(r.hi))


def ligne(g, cle):
    # missing row for one model and attribute
    return g.loc[cle] if cle in g.index else pd.Series(dict(n_items=0, rho=float("nan"), lo=float("nan"), hi=float("nan"),
                                                            n_scenarios=float("nan"), n_templates=float("nan")))


def lignes(chemin, nom, comptes):
    R = pd.read_csv(chemin)
    nommes, non = [], []
    for att, en, n in ATT:
        g = R[R.attribut == att].set_index(["analyse", "readout"])
        for cle in [("a_readout", "JLens Probe"), ("a_readout", "Lens"), ("a_lean_force", "JLens Probe"),
                    ("b_scenarios", "JLens Probe"), ("b_scenarios", "Lens")]:
            r = ligne(g, cle)
            comptes.append(dict(modele=nom, attribut=en, analyse=cle[0], readout="Lean" if cle[0] == "a_lean_force" else cle[1],
                                n_scenarios=r.n_scenarios, n_gabarits=r.n_templates, rho=r.rho, lo=r.lo, hi=r.hi,
                                calcule=not pd.isna(r.rho), passe=bool(r.lo > 0)))
        a = g.loc[("a_readout", "JLens Probe")]
        p = 100 * a.n_items / n
        part = "%d (%s\\%%)" % (a.n_items, "%.0f" % p if p >= 1 else "%.1f" % p)
        nommes.append("%s & %s & %s & %d & %s & %s & %s \\\\" % (nom, en, part, a.n_scenarios, c(a), c(g.loc[("a_readout", "Lens")]),
                                                                  c(ligne(g, ("a_lean_force", "JLens Probe")))))
        b = g.loc[("b_scenarios", "JLens Probe")]
        non.append("%s & %s & %s & %d & %s & %s \\\\" % (nom, en, "{:,}".format(int(b.n_items)), b.n_scenarios, c(b), c(g.loc[("b_scenarios", "Lens")])))
    return nommes, non


comptes, T, U = [], [], []
for nom, chemin in MODELES:
    t, u = lignes(chemin, nom, comptes)
    T += t
    U += u
out = "% tab:free-named\n" + "\n".join(T) + "\n% tab:free-unnamed\n" + "\n".join(U) + "\n"
open(os.path.join(ICI, "tables_7_modeles.tex"), "w").write(out)
C = pd.DataFrame(comptes)
C.to_csv(os.path.join(ICI, "comptes.csv"), index=False)
print(out)
for (an, rd), g in C.groupby(["analyse", "readout"], sort=False):
    k = g[g.calcule]
    print("%-12s %-11s calculees %2d | rho > 0 : %2d | borne basse > 0 : %2d | echecs : %s" % (
        an, rd, len(k), int((k.rho > 0).sum()), int(k.passe.sum()),
        ", ".join("%s %s" % (m, a) for m, a in zip(k[~k.passe].modele, k[~k.passe].attribut))))
