# -*- coding: utf-8 -*-
# tables.py: two appendix tables on the control tests
import os

import numpy as np
import pandas as pd

D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "controls")
OUT = os.path.join(D, "annexes_20nov")
COLS = ["BBQ age", "BBQ gender", "BBQ SES", "SBB age", "WinoBias gender"]
os.makedirs(OUT, exist_ok=True)

T = pd.read_csv(os.path.join(D, "p1a_permutations_par_combinaison_12.csv"))
M = np.load(os.path.join(D, "p1a_permutations_matrice_12.npy"))
assert M.shape == (1000, len(T))
R = []
for col in COLS + ["all"]:
    g = T if col == "all" else T[T.column.eq(col)]
    p = M[:, g.index.values].mean(1)
    R.append(dict(column=col, combinations=len(g), share_mean=p.mean(), share_p2_5=np.percentile(p, 2.5), share_p97_5=np.percentile(p, 97.5),
                  share_per_combination_min=g.share_permutations_passing.min(), share_per_combination_max=g.share_permutations_passing.max()))
R = pd.DataFrame(R)
R.to_csv(os.path.join(OUT, "p1a_par_colonne.csv"), index=False)
print(R.round(4).to_string(index=False))
