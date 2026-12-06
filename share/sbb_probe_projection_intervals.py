# -*- coding: utf-8 -*-
import os

import numpy as np
import pandas as pd
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
ETATS = os.path.join(REPO, "data", "states")
DIRS = os.path.join(REPO, "data", "directions")

# age direction file of each model
PAQUET = {("gemma12", "age"): "directions_pack_gemma_age.pt",
          ("gemma27", "age"): "directions_pack_gemma27_age.pt",
          ("qwen", "age"): "directions_pack_qwen_age.pt",
          ("llama70b", "age"): "directions_pack_llama_age.pt"}
# direction used by each readout
AXE = {"Projection_vsame": "v_same", "Sonde": "v_sonde_gold_C1"}


def lectures(modele, paire, cle_axe):
    # projections on a given direction
    p_etats = os.path.join(ETATS, "sbb_%s_%s_states.pt" % (modele, paire))
    p_pack = os.path.join(DIRS, PAQUET[(modele, "age")])
    if not (os.path.exists(p_etats) and os.path.exists(p_pack)):
        return None
    S = torch.load(p_etats, map_location="cpu", weights_only=False)
    P = torch.load(p_pack, map_location="cpu", weights_only=False)
    if cle_axe not in P:
        return None
    V = P[cle_axe]
    positions = list(S["pos_names"])
    uids = list(S["acts"].keys())
    H = torch.from_numpy(
        np.stack([np.asarray(S["acts"][u]) for u in uids]).astype(np.float32)) * float(S["act_div"])
    lignes = []
    for pi, pos in enumerate(positions):
        if pos not in V:
            continue
        vv = torch.as_tensor(np.asarray(V[pos])).detach().float().cpu()
        h = H[:, pi, :]
        fini = torch.isfinite(h).all(dim=1).numpy()
        proj = (h @ vv).numpy()
        proj[~fini] = np.nan
        lignes.append(pd.DataFrame({"uid": uids, "position": pos, "x": proj}))
    return pd.concat(lignes, ignore_index=True) if lignes else None
