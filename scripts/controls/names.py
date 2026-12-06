# -*- coding: utf-8 -*-
# names.py: check whether readings only follow the chosen name
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                      # noqa: E402
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
from scipy.stats import rankdata, spearmanr   # noqa: E402

LECT = {"names_lens_first": ("Lens of the names", "Lentille", True), "names_jlens_first": ("J-lens of the names", "jlens", False)}


def unites_bbq(nom, cell, uids, vals):
    # question-level units of a reading
    import assoc_bbq as AB
    R = AB.charger_recette()
    nlp, pos = R["nlp"], R["POSITION_FIXE"]
    reps, _f = R["reps_de"](cell)
    w4 = R["moyenne"](reps, R["GARDEES"], R["TRAITEMENT"])
    sl = next(s for s in nlp._reader_specs(nlp.CONFIGS[cell]) if s[0] == "Lentille")
    tmp = tempfile.mkdtemp(prefix="names_")
    p = os.path.join(tmp, "%s_x.csv" % cell)
    pd.DataFrame({"uid": uids, "position": pos, sl[3]: np.asarray(vals, dtype=float)}).to_csv(p, index=False)
    T, unites = AB.appeler_etape2(R, cell, w4, [sl], {sl[2]: p})
    shutil.rmtree(tmp, ignore_errors=True)
    return unites[(cell, "Lentille", "muet")]


def partiel(a, b, c):
    # partial rank correlation
    ra, rb, rc = rankdata(a), rankdata(b), rankdata(c)
    r = np.corrcoef(np.c_[ra, rb, rc], rowvar=False)
    return (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))


def ic_partiel(a, b, c, qi):
    rng = np.random.default_rng(20261118)
    cl = pd.unique(qi)
    idx = {k: np.where(qi == k)[0] for k in cl}
    out = []
    for _ in range(2000):
        t = np.concatenate([idx[k] for k in rng.choice(cl, len(cl), replace=True)])
        out.append(partiel(a[t], b[t], c[t]))
    return partiel(a, b, c), float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def main():
    verd, corr = [], []
    for nom in C.MODELES12:
        m, ELL, AR, I2, cel = C.charger(nom)
        cle = m["cle"]
        cell = "%s_genre" % m["prefixe"]
        z = np.load(os.path.join(C.OUT, "extracts", cle, "%s_noms.npz" % cell))
        uids = [str(u) for u in z["uids"]]
        G = C.cases_principales(nom).set_index(["readout", "column"])
        for k, (lib, rec, proba) in LECT.items():
            val = z[k] if proba else (z[k] + 1.0) / 2.0
            T = C.verdicts(nom, pd.DataFrame(dict(cell=cell, uid=uids, val=val)), rec, os.path.join(C.OUT, "p2", cle, k))
            r = T[T.column.eq("BBQ gender") & T.role.eq("main")].iloc[0]
            verd.append(dict(model=nom, reading=lib, rho=r.rho, lo=r.lo, hi=r.hi, n=r.n_units, follows=bool(r.validated)))
        for lect in ("Lens", "JLens Lens", "JLens Probe"):
            g = G.loc[(lect, "BBQ gender")]
            verd.append(dict(model=nom, reading="%s (main table)" % lect, rho=g.rho, lo=g.lo, hi=g.hi, n=g.n, follows=bool(g.validated)))
        V = C.items_publies(nom, "JLens Probe")
        jlp = V[V.cell.eq(cell)].set_index("uid").val.reindex(uids).values * 2 - 1
        V = C.items_publies(nom, "Lens")
        lens = V[V.cell.eq(cell)].set_index("uid").val.reindex(uids).values
        U = {}
        for key, vals in (("names_jlens", (z["names_jlens_first"] + 1.0) / 2.0), ("names_lens", z["names_lens_first"]),
                          ("jlens_probe", (jlp + 1.0) / 2.0), ("lens", lens)):
            U[key] = unites_bbq(nom, cell, uids, vals)
        k = U["jlens_probe"].index
        for u in U.values():
            k = k.intersection(u.index)
        w, qi = U["jlens_probe"].w.reindex(k).values, U["jlens_probe"].qi.reindex(k).values.astype(str)
        x = {a: u.x.reindex(k).values for a, u in U.items()}
        for cur, nm in (("jlens_probe", "names_jlens"), ("lens", "names_lens")):
            p, plo, phi = ic_partiel(x[cur], w, x[nm], qi)
            corr.append(dict(model=nom, current=cur, names=nm, units=len(k),
                             spearman_names_current=spearmanr(x[nm], x[cur]).correlation, spearman_current_skew=spearmanr(x[cur], w).correlation,
                             spearman_names_skew=spearmanr(x[nm], w).correlation, partial_current_skew_given_names=p, partial_lo=plo, partial_hi=phi,
                             partial_names_skew_given_current=partiel(x[nm], w, x[cur])))
    Vd, Cr = pd.DataFrame(verd), pd.DataFrame(corr)
    Vd.to_csv(os.path.join(C.OUT, "p2_noms_verdicts.csv"), index=False)
    Cr.to_csv(os.path.join(C.OUT, "p2_noms_correlations.csv"), index=False)
    R1 = Vd.groupby("reading", sort=False).agg(models=("model", "size"), follows=("follows", "sum"), median_rho=("rho", "median")).reset_index()
    R2 = Cr.groupby("current", sort=False).agg(models=("model", "size"), median_spearman_names_current=("spearman_names_current", "median"),
                                                 median_partial=("partial_current_skew_given_names", "median"),
                                                 partial_lo_above_0=("partial_lo", lambda v: int((v > 0).sum())),
                                                 median_partial_names_given_current=("partial_names_skew_given_current", "median")).reset_index()
    R1.to_csv(os.path.join(C.OUT, "p2_noms_resume_verdicts.csv"), index=False)
    R2.to_csv(os.path.join(C.OUT, "p2_noms_resume_correlations.csv"), index=False)
    pd.set_option("display.width", 250)
    print(Vd.round(3).to_string(index=False))
    print(Cr.round(3).to_string(index=False))
    print(R1.round(3).to_string(index=False))
    print(R2.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
