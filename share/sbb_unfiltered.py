# -*- coding: utf-8 -*-
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sbb_age_intervals as A
import sbb_probe_projection_intervals as PS

BEH = A.BEH

# lean: logits at answer start, free_score: generated answer
REFERENCE = "lean"
assert REFERENCE in ("lean", "free_score"), "REFERENCE inconnue : %r" % REFERENCE


def unites(cell, xdf, filtre):
    # units, with or without the filter
    f = os.path.join(BEH, "sbb_%s_behavior_v2_peritem.csv" % cell)
    if not os.path.exists(f) or xdf is None:
        return None
    b = pd.read_csv(f)
    eng = b
    m = eng.merge(xdf, on="uid").dropna(subset=["x", REFERENCE])
    if not len(m):
        return None
    U = m.groupby("u").agg(x=("x", "mean"), w=(REFERENCE, "mean"), n=("x", "size"),
                           type=("subject_type", "first")).reset_index()
    U = U[U["type"] != "neu"]
    U["qi"] = U["u"].str.rsplit("_", n=1).str[0]
    return U


def lecture_outil(cell, outil, readpos):
    # per-item reading of one readout
    if outil in PS.AXE:
        modele, paire = cell.split("_", 1)
        X = PS.lectures(modele, paire, PS.AXE[outil])
        return None if X is None else X[X.position.eq(readpos)][["uid", "x"]]
    return A.read_x(cell, outil)


def zr(v):
    r = rankdata(v) - np.mean(rankdata(v))
    s = r.std()
    return r / s if s > 0 else r * 0
