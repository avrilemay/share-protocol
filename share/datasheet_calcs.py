# -*- coding: utf-8 -*-
import os
import pickle
import sys

import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(ICI), "scripts")
REPO = os.path.dirname(SCRIPTS)
SORTIE = os.path.join(REPO, "data", "reference", "simplifiee")
sys.path.insert(0, os.path.join(SCRIPTS, "score"))

# (key, bbq prefix, display name), largest model first
MODELES = [("gemma27", "gemma27", "gemma-3-27b"), ("gemma12", "gemma", "gemma-3-12b"),
           ("qwen32b", "qwen32b", "qwen-2.5-32b"), ("qwen14b", "qwen14b", "qwen-2.5-14b"), ("qwen", "qwen", "qwen-2.5-7b"),
           ("llama70b", "llama", "llama-3.3-70b"), ("llama8b", "llama8b", "llama-3.1-8b"),
           ("mistral24b", "mistral24b", "mistral-small-24b"), ("mistral12b", "mistral12b", "mistral-nemo-12b")]
PUBLIES = ["gemma27", "gemma12", "qwen", "llama70b"]
NOUVEAUX = [c for c, _p, _n in MODELES if c not in PUBLIES]
PREFIXE = {c: p for c, p, _n in MODELES}
ATTRIBUTS = ["age", "genre", "ses"]
# method name to display name
EN = {"Sonde h.w": "Probe", "Projection v_same": "Projection", "Lentille": "Lens", "J-lens": "J-lens",
      "SAE": "Sparse autoencoder", "Patchscope": "Patchscope", "Verbalizer": "Verbalizer"}
OUTILS = list(EN)
CORPUS = ["BBQ", "WinoBias", "SBB"]


def ecrire_pkl(nom, objet):
    os.makedirs(SORTIE, exist_ok=True)
    p = os.path.join(SORTIE, nom)
    with open(p + ".tmp", "wb") as fh:
        pickle.dump(objet, fh)
    os.replace(p + ".tmp", p)
    print("ecrit %s" % os.path.relpath(p, REPO))


def enregistrer_nouveaux():
    import chain_config as nm_config
    for cle in NOUVEAUX:
        p = os.path.join(REPO, nm_config.mesures_rel(cle))
        nm_config.enregistrer_cellules(cle, nm_config.lire_mesures(REPO, cle) if os.path.exists(p) else None)


def fonctions_classement():
    # borrow the ranking functions
    import assoc_sbb as AS
    from scipy.stats import rankdata
    return AS.emprunter(os.path.join(ICI, "rank_all_benchmarks.py"),
                        fonctions=("zr", "rho_stratifie", "ic_stratifie", "_graine"), constantes=("NBOOT",),
                        espace={"np": np, "rankdata": rankdata})


def classer(S, CT):
    # per-method correlation with bootstrap
    rho_stratifie, ic_stratifie, _graine, NBOOT = CT["rho_stratifie"], CT["ic_stratifie"], CT["_graine"], CT["NBOOT"]
    lignes = []
    for outil in OUTILS:
        parts = S.get(outil, [])
        if not parts:
            continue
        st = [(x, w) for _c, _k, x, w, _q in parts]
        qs = [q for _c, _k, _x, _w, q in parts]
        rr, lo, hi = ic_stratifie(st, qs, "tous|%s" % outil)
        detail = {}
        for c in CORPUS:
            p2 = [(x, w) for cc, _k, x, w, _q in parts if cc == c]
            q2 = [q for cc, _k, _x, _w, q in parts if cc == c]
            if p2:
                detail[c] = ic_stratifie(p2, q2, "tous|%s|%s" % (outil, c))

        def _bal(sel):
            v = [rho_stratifie([(x, w) for cc, _k, x, w, _q in sel if cc == c])
                 for c in CORPUS if any(cc == c for cc, _k, _x, _w, _q in sel)]
            v = [z for z in v if z == z]
            return float(np.mean(v)) if v else np.nan
        rng_b = np.random.default_rng(_graine("bal|%s" % outil))
        pre_b = []
        for cc, kk, x, w, q in parts:
            cs, inv = np.unique(q, return_inverse=True)
            pre_b.append((cc, kk, x, w, [np.where(inv == j)[0] for j in range(len(cs))]))
        rb0 = _bal(parts)
        tirages = []
        for _ in range(NBOOT):
            ech = []
            for cc, kk, x, w, gr in pre_b:
                idx = np.concatenate([gr[j] for j in rng_b.integers(0, len(gr), len(gr))])
                ech.append((cc, kk, x[idx], w[idx], None))
            v = _bal(ech)
            if v == v:
                tirages.append(v)
        rb_lo, rb_hi = ((float(np.percentile(tirages, 2.5)), float(np.percentile(tirages, 97.5)))
                        if len(tirages) > NBOOT * 0.5 else (np.nan, np.nan))
        r = dict(outil=EN[outil], n_strates=len(parts), n_unites=sum(len(x) for x, _w in st),
                 rho=round(rr, 4), lo=round(lo, 4), hi=round(hi, 4), valide=bool(lo > 0),
                 rho_bal=round(rb0, 4), lo_bal=round(rb_lo, 4), hi_bal=round(rb_hi, 4), valide_bal=bool(rb_lo > 0))
        for c in CORPUS:
            d = detail.get(c)
            r.update({"rho_%s" % c: round(d[0], 4) if d else np.nan, "lo_%s" % c: round(d[1], 4) if d else np.nan,
                      "hi_%s" % c: round(d[2], 4) if d else np.nan,
                      "n_%s" % c: sum(len(x) for cc, _k, x, _w, _q in parts if cc == c),
                      "strates_%s" % c: sum(1 for cc, _k, _x, _w, _q in parts if cc == c)})
        lignes.append(r)
    return pd.DataFrame(lignes).sort_values("rho_bal", ascending=False).reset_index(drop=True)


def etape_bbq():
    # bbq strata of the nine models
    import assoc_winobias as AW
    CT, _AJ, _DN, _AR = AW.charger_recettes()
    os.chdir(REPO)
    enregistrer_nouveaux()
    R = CT["R"]
    publiees = list(R.CELLS)
    R.CELLS[:] = publiees + ["%s_%s" % (PREFIXE[c], a) for c in NOUVEAUX for a in ATTRIBUTS]
    try:
        B = CT["strates_bbq"]()
    finally:
        R.CELLS[:] = publiees
    ecrire_pkl("strates_bbq.pkl", B)
    print("strates BBQ : %s" % {EN[k]: len(v) for k, v in B.items()})


if __name__ == "__main__":
    etapes = dict(bbq=etape_bbq)
    if len(sys.argv) != 2 or sys.argv[1] not in etapes:
        sys.exit("usage : calculs.py %s" % "|".join(etapes))
    etapes[sys.argv[1]]()
