# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

MIN_ITEMS, MIN_UNITES = 10, 6


def accord(R, beh, w, qp, items, cle):
    # agreement between free and forced answers
    k = [u for u in items if u in w.index]
    d = pd.DataFrame({"libre": beh.lean.reindex(k).astype(float), "force": w.reindex(k).astype(float),
                      "u": qp["u"].reindex(k)}).dropna()
    g = d.groupby("u").mean(numeric_only=True)
    r = dict(n_items=len(d), n_unites=len(g))
    if len(k) < MIN_ITEMS or len(d) < MIN_ITEMS or len(g) < MIN_UNITES:
        return dict(r, trop_petit=True), d, g
    qi = np.array([s.rsplit("_", 1)[0] for s in g.index])
    rho, lo, hi = R["boot"](g.force.values, g.libre.values, qi, cle=cle)
    ni = (np.sign(g.force) != 0) & (np.sign(g.libre) != 0)
    acc = float((np.sign(g.force[ni]) == np.sign(g.libre[ni])).mean())
    return dict(r, trop_petit=False, n_scenarios=int(len(set(qi))), rho=rho, lo=lo, hi=hi, accord_signe=acc), d, g
