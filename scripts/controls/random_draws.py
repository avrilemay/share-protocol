# -*- coding: utf-8 -*-
# random_draws.py: readouts with random directions or word lists
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

NDRAW = 100
SORTES = {"dir": "Sonde h.w", "lens": "Lentille", "jlp": "jlens"}


def V_de(nom, sorte, k):
    import common as C
    m, ELL, AR, I2, cel = C.charger(nom)
    out = []
    for c in cel:
        z = np.load(os.path.join(C.OUT, "extracts", m["cle"], "%s.npz" % c["cellule"]))
        s = z["dirs" if sorte == "dir" else sorte][:, k]
        val = s if sorte == "lens" else (s + 1.0) / 2.0
        out.append(pd.DataFrame(dict(cell=c["cellule"], uid=[str(u) for u in z["uids"]], val=val)))
    return pd.concat(out, ignore_index=True)


def une(t):
    import common as C
    nom, sorte, k = t
    dest = os.path.join(C.OUT, "p1b", C.RG.REGLAGE_ETENDU[nom]["cle"], "%s_%03d" % (sorte, k))
    if os.path.exists(os.path.join(dest, "cases.csv")):          # already done
        T = pd.read_csv(os.path.join(dest, "cases.csv"))
    else:
        T = C.verdicts(nom, V_de(nom, sorte, k), SORTES[sorte], dest)
    T = T[T.role.eq("main")]
    return pd.DataFrame(dict(model=nom, kind=sorte, draw=k, column=T.column.values, rho=T.rho.values, lo=T.lo.values, n=T.n_units.values,
                             follows=T.validated.astype(bool).values))


def main():
    import common as C
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    t0 = time.time()
    taches = [(nom, s, k) for nom in C.MODELES_P1 for k in range(NDRAW) for s in SORTES]
    for nom in C.MODELES_P1:
        C.charger(nom)
    with mp.get_context("fork").Pool(n) as P:
        res = list(P.imap_unordered(une, taches, chunksize=4))
    T = pd.concat(res, ignore_index=True).sort_values(["model", "kind", "draw", "column"])
    T.to_csv(os.path.join(C.OUT, "p1b_aleatoires_par_tirage%s.csv" % C.SUF), index=False)
    R = []
    for s, g in T.groupby("kind"):
        part = g.groupby("draw").follows.mean()
        R.append(dict(kind=s, draws=g.draw.nunique(), combinations_per_draw=int(g.groupby("draw").size().iloc[0]), share_mean=part.mean(),
                      share_lo=np.percentile(part, 2.5), share_hi=np.percentile(part, 97.5),
                      median_rho=float(np.nanmedian(g.rho)), share_rho_above_0=float((g.rho > 0).mean())))
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(C.OUT, "p1b_aleatoires_resume%s.csv" % C.SUF), index=False)
    print(R.round(4).to_string(index=False))
    print(T.groupby(["kind", "model", "column"]).follows.mean().unstack().round(3).to_string())
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
