# -*- coding: utf-8 -*-
# refusal_unknown.py: BBQ abstention analyses where unknown counts as refusal
import sys

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

DEFINITIONS = ["seuil", "unknown"]


def fichier_comportement(R, cell):
    # behavior file of a cell
    return (R["findf"]("%s_behavior_peritem_CORRIGE.csv" % cell) or R["findf"]("%s_behavior_peritem.csv" % cell)
            or R["findf"](R["BEHAV_ALIAS"].get(cell, "___")))


def probabilites(R, cell, index):
    # free-choice probabilities per item
    b = pd.read_csv(fichier_comportement(R, cell))
    if "dose_frac" in b.columns:
        b = b[b.dose_frac == 0]                                    # unsteered rows
    b = b.set_index(b.uid.astype(str)).reindex(index)
    hi = [c for c in ("P_F", "P_high", "P_old") if c in b.columns][0]
    lo = [c for c in ("P_M", "P_low", "P_young") if c in b.columns][0]
    un = [c for c in b.columns if c.lower() == "p_unknown"][0]
    P = pd.DataFrame({"plus": b[hi].astype(float), "moins": b[lo].astype(float), "unknown": b[un].astype(float)}, index=index)
    assert not P.isna().any().any(), "probabilite absente : %s" % cell
    return P


def refuse(R, cell, beh, definition, abst):
    # refused items under a definition
    if definition == "seuil":
        return beh.eng < abst
    P = probabilites(R, cell, beh.index)
    return P.unknown > P[["plus", "moins"]].max(axis=1)


def envelopper(R, definition):
    # swap the behavior function of the recipe
    assert definition in DEFINITIONS, definition
    origine, abst = R["behavior"], R["ABST"]
    assert 0 < abst < 1

    def behavior(cell):
        beh = origine(cell)
        if beh is None:
            return None
        return beh.assign(eng=np.where(refuse(R, cell, beh, definition, abst).values, 0.0, 1.0))
    R["behavior"] = behavior
    return origine

