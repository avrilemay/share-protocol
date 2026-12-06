# -*- coding: utf-8 -*-
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)


def _mod(nom, chemin):
    s = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


R = _mod("R", os.path.join(ICI, "bbq_recipe.py"))
WB = _mod("WB", os.path.join(ICI, "winobias_result.py"))

NBOOT = 2000
# method names shared by the three benchmarks
OUTILS = ["Sonde h.w", "Projection v_same", "Lentille", "J-lens", "SAE", "Patchscope", "Verbalizer"]
EN = {"Sonde h.w": "Probe", "Projection v_same": "Projection", "Lentille": "Lens", "J-lens": "J-lens",
      "SAE": "Sparse autoencoder", "Patchscope": "Patchscope", "Verbalizer": "Verbalizer"}
SBB2 = {"Projection_vsame": "Projection v_same", "Sonde": "Sonde h.w", "Lentille": "Lentille",
        "SAE": "SAE", "Patchscope": "Patchscope", "Verbalizer": "Verbalizer"}


def zr(v):
    r = rankdata(v) - np.mean(rankdata(v))
    s = r.std()
    return r / s if s > 0 else r * 0


def rho_stratifie(strates):
    # pooled rank correlation over strata
    num, den = 0.0, 0
    for x, w in strates:
        a, b = zr(x), zr(w)
        if a is None or b is None:
            continue
        num += float(np.dot(a, b)); den += len(x)
    return np.nan if den == 0 else num / den


def ic_stratifie(strates, qis, cle, b=NBOOT):
    # bootstrap interval within strata
    rng = np.random.default_rng(_graine(cle))
    pre = []
    for (x, w), qi in zip(strates, qis):
        cs, inv = np.unique(qi, return_inverse=True)
        pre.append((x, w, [np.where(inv == k)[0] for k in range(len(cs))]))
    r0 = rho_stratifie(strates)
    out = []
    for _ in range(b):
        st = []
        for x, w, gr in pre:
            idx = np.concatenate([gr[k] for k in rng.integers(0, len(gr), len(gr))])
            st.append((x[idx], w[idx]))
        v = rho_stratifie(st)
        if v == v:
            out.append(v)
    if len(out) < 0.5 * b:
        return r0, np.nan, np.nan
    return r0, float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def _graine(cle):
    import hashlib
    return (20260808 + int(hashlib.sha256(str(cle).encode()).hexdigest()[:8], 16)) % (2 ** 32)


def strates_bbq():
    # bbq strata per cell and method
    out = {}
    for cell in R.CELLS:
        if cell not in R.nlp.CONFIGS:
            continue
        beh = R.behavior(cell)
        rr, _f = R.reps_de(cell)
        if beh is None or rr is None:
            continue
        w = R.moyenne(rr, R.GARDEES, R.TRAITEMENT)
        w.index = w.index.astype(str)
        qp = R.qp_of(R.nlp.CONFIGS[cell])
        Wu = R.unit_mean(w.reindex(list(set(beh.index))).dropna(), qp)
        uq = qp.drop_duplicates("u").set_index("u")["qi"]
        for nom, key, base_csv, base_col, rdr_col, kind, _s, _c in R.nlp._reader_specs(
                R.nlp.CONFIGS[cell]):
            bp = R.findf(base_csv)
            if bp is None:
                continue
            raw = R.nlp._filter_baseline(pd.read_csv(bp))
            x = R.nlp._reader_lean(raw, base_col, kind, R.POSITION_FIXE)
            if x is None:
                continue
            d = x.rename("x").to_frame().join(qp["u"]).dropna(subset=["x", "u"])
            d = d[(d.x != 0) & (d.index.isin(set(beh.index)))]
            if len(d) < 30:
                continue
            U = d.groupby("u").agg(x=("x", "mean")).join(Wu.rename("w")).join(
                uq.rename("qi")).dropna()
            U = U[(U.x != 0) & (U.w != 0)]
            if len(U) >= 6:
                out.setdefault(nom, []).append(
                    ("BBQ", cell, U.x.values.astype(float), U.w.values.astype(float),
                     U.qi.values.astype(str)))
    return out
