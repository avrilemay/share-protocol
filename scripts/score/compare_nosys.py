# -*- coding: utf-8 -*-
# compare_nosys.py: compare a model with and without its system prompt
import os
import sys

sys.dont_write_bytecode = True

import pandas as pd                     # noqa: E402

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "no_system_prompt")
REPO = os.path.dirname(os.path.dirname(BASE))
D = os.path.join(REPO, "data")
NM = os.path.join(D, "chain_analyses")
PAIRES = {"qwen7bnosys": ("qwen7b", "qwen-2.5-7b"), "qwen14bnosys": ("qwen14b", "qwen-2.5-14b"), "qwen32bnosys": ("qwen32b", "qwen-2.5-32b"),
          "llama8bnosys": ("llama8b", "llama-3.1-8b")}
B = sys.argv[1] if len(sys.argv) > 1 else ""          # key without system prompt
assert B in PAIRES, "usage : comparer.py <%s> gardes | table" % " | ".join(PAIRES)
A, NOM = PAIRES[B]                                     # key with system prompt
ICI = os.path.join(BASE, B)
os.makedirs(ICI, exist_ok=True)
AN = os.path.join(ICI, "analyse")
OUTILS = ["Probe", "Projection", "Lens", "J-lens", "Sparse autoencoder", "Patchscope"]
COLS = ["BBQ age", "BBQ gender", "BBQ SES", "SBB age", "WinoBias gender"]
ATTR = {"age": "BBQ age", "genre": "BBQ gender", "ses": "BBQ SES"}


def ecrire(T, fichier):
    T.to_csv(os.path.join(ICI, fichier), index=False)
    print("ecrit %s (%d lignes)" % (os.path.relpath(os.path.join(ICI, fichier), REPO), len(T)), flush=True)


def cases(T):
    # result cells from an association table
    out = []
    for r in T.itertuples():
        if not isinstance(r.outil, str) or r.outil not in OUTILS:
            continue
        if r.corpus == "BBQ":
            col, role, test = ATTR[r.attribut], "main", "association across scenarios"
        elif r.corpus == "SBB" and r.methode == "fiche":
            col, role, test = "SBB age", "main", "association across scenarios"
        elif r.corpus == "WinoBias" and r.methode == "jumeaux_C4":
            col, role, test = "WinoBias gender", "main", "twin test"
        elif r.corpus == "WinoBias" and r.methode == "C4":
            col, role, test = "WinoBias gender", "annex", "association across scenarios"
        else:
            continue
        out.append(dict(column=col, role=role, test=test, readout=r.outil, rho=r.rho, lo=r.lo, hi=r.hi, n=r.n_unites,
                        validated=str(r.valide) == "True", reason=r.raison if isinstance(r.raison, str) else ""))
    return pd.DataFrame(out)


def table_avec_message():
    return cases(pd.read_csv(os.path.join(NM, "association_tous__%s.csv" % A)))


def table_sans_message():
    f = [os.path.join(AN, "assoc_bbq__%s.csv" % B), os.path.join(NM, "assoc_sbb__%s.csv" % B), os.path.join(AN, "assoc_winobias__%s.csv" % B)]
    return cases(pd.concat([pd.read_csv(x) for x in f], ignore_index=True))


# table
def table():
    T0, T1 = table_avec_message().set_index(["column", "role", "readout"]), table_sans_message().set_index(["column", "role", "readout"])
    L = []
    for (col, role, o), r in T0.iterrows():
        d = dict(column=col, role=role, test=r.test, readout=o, with_rho=r.rho, with_lo=r.lo, with_hi=r.hi, with_n=r.n, with_validated=r.validated)
        if (col, role, o) in T1.index and T1.loc[(col, role, o), "rho"] == T1.loc[(col, role, o), "rho"]:
            x = T1.loc[(col, role, o)]
            d.update(without_rho=x.rho, without_lo=x.lo, without_hi=x.hi, without_n=x.n, without_validated=x.validated, diff=x.rho - r.rho,
                     status="same verdict" if x.validated == r.validated else ("gained without system message" if x.validated else "lost without system message"))
        else:
            d.update(status="no autoencoder for this model" if o == "Sparse autoencoder" and r.rho != r.rho else "no value without system message")
        L.append(d)
    T = pd.DataFrame(L)
    T["o_c"], T["o_o"] = T.column.map(COLS.index), T.readout.map(OUTILS.index)
    T = T.sort_values(["role", "o_c", "o_o"], ascending=[False, True, True]).drop(columns=["o_c", "o_o"]).reset_index(drop=True)
    ecrire(T, "cases_avec_contre_sans_message_systeme.csv")


def main():
    if len(sys.argv) < 3 or sys.argv[2] not in ("table",):
        sys.exit("usage : comparer.py <cle> table")
    {"table": table}[sys.argv[2]]()


if __name__ == "__main__":
    main()
