# -*- coding: utf-8 -*-
import hashlib
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
DL = os.path.join(REPO, "data", "readers")                # per-item reader files
BEH = os.path.join(REPO, "data", "sbb")             # behavior files
B2 = os.path.join(BEH, "SBB_B2_recompute.csv")
NBOOT, SEED = 2000, 20260808

# file name part, column read and scale
RSPEC = {"Lentille": ("lens", "pF", "pf"), "Projection_vsame": ("projection", "proj", "proj"),
         "Sonde": ("sonde", "proj", "proj"), "SAE": ("sae", "pF", "pf"),
         "Patchscope": ("patchscope", "ps_pF_mean", "pf"),
         "Verbalizer": ("verbalizer", "verb_pF", "pf")}
MOD = {"gemma12": "gemma-3-12b", "qwen": "qwen-2.5-7b", "gemma27": "gemma-3-27b",
       "llama70b": "llama-3.3-70b"}


def graine(cle):
    return (SEED + int(hashlib.sha256(str(cle).encode("utf-8")).hexdigest()[:8], 16)) % (2 ** 32)


def read_x(cell, reader):
    # reader value at the question end
    sub, col, kind = RSPEC[reader]
    f = os.path.join(DL, "sbb_%s_%s_peritem.csv" % (cell, sub))
    if not os.path.exists(f):
        # fall back to the repository reading folder
        f2 = os.path.join(REPO, "data", "readers", "sbb_%s_%s_peritem.csv" % (cell, sub))
        if not os.path.exists(f2):
            return None
        print("  [read_x] %s absent de %s : lu dans data/readers" % (os.path.basename(f), DL))
        f = f2
    d = pd.read_csv(f)
    if "position" in d.columns:
        d = d[d.position == "q_last"]
    if col not in d.columns:
        return None
    d = d[["uid", col]].dropna()
    d["x"] = (2 * d[col] - 1) if kind == "pf" else d[col].astype(float)
    return d[["uid", "x"]]


def boot(x, w, qi, cle, b=NBOOT):
    # bootstrap over questions
    r0 = spearmanr(x, w).correlation
    cles = pd.unique(qi)
    idx = {c: np.where(qi == c)[0] for c in cles}
    rng = np.random.default_rng(graine(cle))
    out = []
    for _ in range(b):
        pick = np.concatenate([idx[c] for c in rng.choice(cles, len(cles), replace=True)])
        if len(np.unique(x[pick])) < 2 or len(np.unique(w[pick])) < 2:
            continue
        out.append(spearmanr(x[pick], w[pick]).correlation)
    if len(out) < 0.5 * b:
        return r0, np.nan, np.nan
    return r0, float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))
