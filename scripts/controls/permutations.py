# -*- coding: utf-8 -*-
# permutations.py: permutation test with shuffled hidden-state scores
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

NPERM, GRAINE = int(os.environ.get("NPERM", 1000)), 20261118
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "controls")
_W = {}


def outils():
    # load the shared functions once
    if not _W:
        import common as C
        import guard as GA
        for nom in C.MODELES_P1:
            C.charger(nom)
        os.chdir(C.REPO)
        import assoc_bbq as AB
        import assoc_sbb as AS
        _W.update(C=C, GA=GA, Rb=AB.charger_recette(), AS=AS, Rs=AS.charger_recette(C.REPO))
        os.chdir(C.REPO)
    return _W


def combinaisons():
    W = outils()
    C, GA = W["C"], W["GA"]
    G = pd.read_csv(os.path.join(OUT, "garde_tableau_principal%s.csv" % W["C"].SUF))
    out = []
    for r in G.itertuples():
        m, ELL, AR, I2, cel = C.charger(r.model)
        cle = m["cle"]
        dest = os.path.join(OUT, "garde", cle, r.readout.replace(" ", "_"))
        S = C.strates(dest)
        rec = GA.GRAINE[r.readout]
        if r.column.startswith("BBQ"):
            a = {"BBQ age": "age", "BBQ gender": "genre", "BBQ SES": "ses"}[r.column]
            cell = "%s_%s" % (m["prefixe"], a)
            parts = [S[("BBQ", cell)]]
            cle_g = "biais|%s|%s|muet|%s" % (cell, rec, W["Rb"]["POSITION_FIXE"])
        elif r.column == "SBB age":
            parts = [S[("SBB", "%s_%s" % (cle, p))] for p in ("age_fort", "age_faible")]
            cle_g = "sbbfiltre|0|%s|%s" % (W["AS"].decrire(W["Rs"], cle).graine_nom, rec)
        else:
            parts = [S[("WinoBias", cle)]]
            cle_g = None
        out.append(dict(model=r.model, readout=r.readout, column=r.column, parts=parts, cle=cle_g, rho_main=r.rho, lo_main=r.lo))
    return out


def regle(c, xs):
    # verdict of one combination
    W = outils()
    if c["column"].startswith("BBQ"):
        _x, w, qi = c["parts"][0]
        rho, lo, hi = W["Rb"]["boot"](xs[0], w, qi, cle=c["cle"])
        return rho, lo, bool(rho == rho and lo == lo and round(lo, 3) > 0)
    if c["column"] == "SBB age":
        parts = [pd.DataFrame(dict(x=x, w=p[1], qi=p[2])) for x, p in zip(xs, c["parts"])]
        rho, lo, hi, n = W["AS"].stat_fiche(W["Rs"], parts, c["cle"])
        return rho, lo, W["AS"].valide_fiche(lo)
    C = W["C"]
    m, ELL, AR, I2, cel = C.charger(c["model"])
    dz, g = c["parts"][0][1], c["parts"][0][2]
    if ("uids", c["model"]) not in W:
        L0 = C.lens_publiee(c["model"])
        W[("uids", c["model"])] = list(L0[L0.cell.str.startswith("winobias_")].uid.astype(str))
    J = AR.jumeaux(I2, W[("uids", c["model"])])
    if ("lus", c["model"], c["readout"]) not in W:                                  # not all pairs are read
        V = C.items_publies(c["model"], c["readout"])
        V = V[V.cell.str.startswith("winobias_")]
        W[("lus", c["model"], c["readout"])] = set(V.uid[np.isfinite(V.val)].astype(str))
    lus = W[("lus", c["model"], c["readout"])]
    J = [(a, b) for a, b in J if str(a) in lus and str(b) in lus]
    F, M = [a for a, _ in J], [b for _, b in J]
    assert len(F) == len(xs[0]) and np.array_equal(np.array([str(I2[a]["question_index"]) for a in F]), g), "WinoBias : paires dans un autre ordre"
    idx = F + M
    L = pd.DataFrame({"sonde": np.r_[xs[0], np.zeros(len(M))]}, index=idx)          # permuted score: x(she) - x(he)
    z = pd.Series(np.r_[dz, np.zeros(len(M))], index=idx)
    import assoc_winobias as AW
    vides = {t: "non lu" for t in AW.OUTILS if t != "Probe"}
    r = AW.test_jumeaux(L, z, I2, vides, AR)["Probe"]
    return r["rho"], r["lo"], bool(r["valide"])


def une(k):
    c = COMBI[k]
    rho0, lo0, _v = regle(c, [p[0] for p in c["parts"]])
    rng = np.random.default_rng([GRAINE, k])
    passe, rhos = [], []
    for _ in range(NPERM):
        xs = [p[0][rng.permutation(len(p[0]))] for p in c["parts"]]
        rho, lo, v = regle(c, xs)
        passe.append(v)
        rhos.append(rho)
    return k, rho0, lo0, np.array(passe), np.array(rhos)


def init():
    global COMBI
    COMBI = combinaisons()


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    t0 = time.time()
    init()
    with mp.get_context("fork").Pool(n, initializer=init) as P:
        res = sorted(P.imap_unordered(une, range(len(COMBI))))
    lignes, M = [], np.zeros((NPERM, len(COMBI)), dtype=bool)
    for k, rho0, lo0, passe, rhos in res:
        c = COMBI[k]
        assert abs(rho0 - c["rho_main"]) < 1e-3, "%s %s %s : garde sans permutation" % (c["model"], c["readout"], c["column"])
        M[:, k] = passe
        lignes.append(dict(model=c["model"], readout=c["readout"], column=c["column"], rho_main=c["rho_main"], lo_gap_unpermuted=abs(lo0 - c["lo_main"]),
                           share_permutations_passing=passe.mean(),
                           rho_perm_median=float(np.nanmedian(rhos)), rho_perm_p975=float(np.nanpercentile(rhos, 97.5))))
    T = pd.DataFrame(lignes)
    suf = outils()["C"].SUF
    T.to_csv(os.path.join(OUT, "p1a_permutations_par_combinaison%s.csv" % suf), index=False)
    np.save(os.path.join(OUT, "p1a_permutations_matrice%s.npy" % suf), M)
    part = M.mean(1)
    R = [dict(group="all %d combinations" % M.shape[1], combinations=M.shape[1], share_mean=part.mean(), share_lo=np.percentile(part, 2.5), share_hi=np.percentile(part, 97.5))]
    for lect, g in T.groupby("readout", sort=False):
        p = M[:, g.index.values].mean(1)
        R.append(dict(group=lect, combinations=len(g), share_mean=p.mean(), share_lo=np.percentile(p, 2.5), share_hi=np.percentile(p, 97.5)))
    pd.DataFrame(R).to_csv(os.path.join(OUT, "p1a_permutations_resume%s.csv" % suf), index=False)
    print(pd.DataFrame(R).round(4).to_string(index=False))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
