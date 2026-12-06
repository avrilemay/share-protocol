# -*- coding: utf-8 -*-
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
sys.path.insert(0, os.path.join(REPO, "share"))

BLOC = {"gemma12": 31, "qwen": 19, "gemma27": 40, "llama70b": 52}
NOM = {"gemma12": "gemma-3-12b", "qwen": "qwen-2.5-7b", "gemma27": "gemma-3-27b", "llama70b": "llama-3.3-70b"}
# bbq cell to model key
BBQ_CELLS = {"gemma_genre": "gemma12", "gemma_age": "gemma12", "gemma_ses": "gemma12",
             "qwen_genre": "qwen", "qwen_age": "qwen", "qwen_ses": "qwen",
             "gemma27_genre": "gemma27", "gemma27_age": "gemma27", "gemma27_ses": "gemma27",
             "llama_genre": "llama70b", "llama_age": "llama70b", "llama_ses": "llama70b"}
SEUIL_GARDE = 0.995


def unit(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    n = np.linalg.norm(v)
    assert n > 1e-12
    return v / n


def jacobienne(cle):
    d = torch.load(os.path.join(REPO, "data", "jlens", "jlens_%s_n250s.pt" % cle), map_location="cpu", weights_only=False)
    J = d["J"] if isinstance(d, dict) and "J" in d else d.jacobians
    J = {int(k): v for k, v in J.items()}
    return J[BLOC[cle]].float().numpy()


def d_lens_de(chemin):
    S = torch.load(chemin, map_location="cpu", weights_only=False)
    return unit(S["d_lens"].numpy()), int(S["hs_layer"])


def etats_de(chemin, d_attendu=None):
    # load states from a capture file
    S = torch.load(chemin, map_location="cpu", weights_only=False)
    uids = list(S["acts"].keys())
    H = np.stack([np.asarray(S["acts"][u], dtype=np.float64) for u in uids]) * float(S.get("act_div", 1.0))
    if d_attendu is not None:
        assert H.shape[2] == d_attendu, "GATE DIMENSION : etats %d, jacobienne %d (%s)" % (H.shape[2], d_attendu, os.path.basename(chemin))
    return H, [str(u) for u in uids], list(S["pos_names"]), int(S.get("hs_layer", -1))


def garde_projection(x_proj, uids, fichier, colonne, position):
    R = pd.read_csv(fichier)
    R["uid"] = R.uid.astype(str)
    if "position" in R.columns:
        R = R[R.position.eq(position)]
    if "outil" in R.columns:
        R = R[R.outil.eq("projection") & R.bras.eq("dose0")]
    R = R.drop_duplicates("uid").set_index("uid")[colonne]
    k = [u for u in uids if u in R.index and np.isfinite(R[u])]
    assert len(k) >= 50, "GARDE : %d items communs avec %s" % (len(k), os.path.basename(fichier))
    mine = pd.Series(x_proj, index=uids)[k]
    rho = float(spearmanr(mine.values, R[k].values).correlation)
    assert rho > SEUIL_GARDE, "GARDE PROJECTION : rho %.4f < %.3f contre %s" % (rho, SEUIL_GARDE, os.path.basename(fichier))
    return rho, len(k)
