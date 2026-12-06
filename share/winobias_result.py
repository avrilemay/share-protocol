import json
import os

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def charger_items():
    # WinoBias items with their orientation sign
    lignes = []
    for l in open(os.path.join(REPO, "data/inputs/winobias_items.jsonl"), encoding="utf-8"):
        o = json.loads(l)
        derniere_est_masculine = o["metier_b"].lower() in o["mname"].lower()
        lignes.append(dict(uid=o["uid"], unite=o["unite"], grappe=o["question_index"],
                           type_phrase=o["type_phrase"], dernier=o["metier_b"].lower(),
                           sgn=-1.0 if derniere_est_masculine else 1.0))
    return pd.DataFrame(lignes)
