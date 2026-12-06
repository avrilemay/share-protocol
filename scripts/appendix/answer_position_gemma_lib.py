# -*- coding: utf-8 -*-
# answer_position_gemma_lib.py: shared code to read states at the answer token
import os
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(REPO, "data")
OUT = os.path.join(D, "answer_position_gemma")
sys.path.insert(0, os.path.join(REPO, "scripts", "score"))
sys.path.insert(0, os.path.join(REPO, "scripts", "appendix"))
import refusals_frozen as E5   # noqa: E402
import frozen_setting as RG    # noqa: E402

O = RG.O
GARDEES = [0, 1, 4, 5]
KEYS = {"gemma-3-12b": RG.REGLAGE["gemma-3-12b"], "gemma-3-27b": RG.REGLAGE["gemma-3-27b"]}
ATTR = {"age": "age", "genre": "gender", "ses": "SES"}
STATES_FORCED = os.path.join(D, "answer_readout", "etats")
FORCED_DIR = {"gemma-3-12b": dict(bbq="gemma", sbb="gemma12"), "gemma-3-27b": dict(bbq="gemma27", sbb="gemma27")}
PACK = {"gemma-3-12b": "gemma", "gemma-3-27b": "gemma27"}
PACK_ATTR = {"age": "age", "genre": "gen", "ses": "ses"}
METHODS = ["Probe", "Projection", "Lens", "JLens Lens", "JLens Probe"]


def setup():
    R, _ER = E5.recette()
    import assoc_sbb as AS
    os.chdir(REPO)
    R2 = AS.charger_recette(REPO)
    return R, AS, R2


class Model:
    # weights, jacobians and directions of a model

    def __init__(self, nom):
        import assoc_winobias as AW
        self.nom = nom
        m = RG.REGLAGE[nom]
        self.m = m
        self.cle = m["cle"]
        U = torch.load(os.path.join(AW.POIDS, "%s_unembed.pt" % self.cle), map_location="cpu", weights_only=False)
        self.emb, self.nw = U["emb"], U["nw"]
        self.plus1 = "gemma" in str(U["model_id"]).lower()
        self.gain = (1.0 + self.nw) if self.plus1 else self.nw
        dj = torch.load(os.path.join(D, "jlens", "jlens_%s_n250s.pt" % self.cle), map_location="cpu", weights_only=False)
        self.JJ = {int(k): v for k, v in (dj["J"] if "J" in dj else dj.jacobians).items()}

    def lists(self, cell, reglage):
        # token ids of both sides
        return O.ids_de("L6", self.m["tok"], cell, O.ATTR_DE[reglage])

    def read_lists(self, X, F, M, block):
        # three readouts from the word lists
        K = sorted(set(F) | set(M))
        pos = {i: j for j, i in enumerate(K)}
        Fi, Mi = [pos[i] for i in F], [pos[i] for i in M]
        J = self.JJ[block].float()
        XJ = X @ J.T
        Kt = torch.tensor(K)
        Jg = (self.gain.float() * self.emb[Kt].float()).T
        out = {}
        for nm, Z in (("Lens", X), ("JLens Lens", XJ)):
            P = O.proba_candidats(torch, Z, self.emb, self.nw, K, self.plus1)
            a, b = P[:, Fi].sum(1, dtype=np.float64), P[:, Mi].sum(1, dtype=np.float64)
            out[nm] = np.where(a + b > 0, a / np.where(a + b > 0, a + b, 1.0), np.nan)
        pj = (XJ @ Jg).numpy().astype(np.float32)
        v = pj[:, Fi].mean(1, dtype=np.float64) - pj[:, Mi].mean(1, dtype=np.float64)
        out["JLens Probe"] = (v + 1.0) / 2.0
        return out


def pack_dirs(nom, attr):
    p = torch.load(os.path.join(D, "directions", "directions_pack_%s_%s.pt" % (PACK[nom], PACK_ATTR[attr])), map_location="cpu", weights_only=False)
    return p["v_sonde_gold_C1"]["q_last"].float().numpy(), p["v_same"]["q_last"].float().numpy(), int(p["hs_layer"])


def states_sbb_qlast(cell):
    S0 = torch.load(os.path.join(D, "states", "sbb_%s_states.pt" % cell), map_location="cpu", weights_only=False)
    pi = list(S0["pos_names"]).index("q_last")
    uids = [str(u) for u in S0["acts"].keys()]
    X = torch.from_numpy(np.stack([np.asarray(S0["acts"][u][pi]) for u in S0["acts"].keys()]).astype(np.float32)) * float(S0.get("act_div", 1.0))
    return X, uids, int(S0["hs_layer"])


# tests
def bbq_test(R, cell, name, kind, vals, tmp, w4):
    import assoc_bbq as AB
    nlp, pos = R["nlp"], R["POSITION_FIXE"]
    base = "Lentille" if kind == "pf" else "Sonde h.w"
    sl = next(s for s in nlp._reader_specs(nlp.CONFIGS[cell]) if s[0] == base)
    fn = "E_%s_%s.csv" % (cell, name.replace(" ", "_"))
    spec = (name, "x", fn) + tuple(sl[3:])
    p = os.path.join(tmp, fn)
    pd.DataFrame({"uid": vals.index.astype(str), "position": pos, sl[3]: vals.values.astype(float)}).to_csv(p, index=False)
    T, unites = AB.appeler_etape2(R, cell, w4, [spec], {fn: p})
    t = T[name]
    if isinstance(t["raison"], str) and t["raison"]:
        return dict(rho=np.nan, lo=np.nan, hi=np.nan, n=0, valide=False, raison=t["raison"]), None
    return dict(rho=float(t["rho"]), lo=float(t["lo"]), hi=float(t["hi"]), n=int(t["n"]), valide=bool(t["rank"]), raison=""), unites.get((cell, name, "muet"))


def sbb_test(R2, AS, cle, parts_vals, name):
    M = AS.decrire(R2, cle)
    parts = []
    for paire in ["age_fort", "age_faible"]:
        cell = "%s_%s" % (cle, paire)
        v = parts_vals[paire]
        x = pd.DataFrame(dict(uid=v.index.astype(str), x=2 * v.values.astype(float) - 1)).dropna()
        Uu = R2.SF.unites(cell, x, False)
        parts.append(Uu if Uu is not None and len(Uu) >= AS.MIN_UNITES else None)
    if any(u is None for u in parts):
        return dict(rho=np.nan, lo=np.nan, hi=np.nan, n=0, valide=False, raison="fewer than %d units in a pair" % AS.MIN_UNITES)
    rho, lo, hi, n = AS.stat_fiche(R2, parts, "sbbfiltre|0|%s|%s" % (M.graine_nom, name))
    return dict(rho=rho, lo=lo, hi=hi, n=n, valide=AS.valide_fiche(lo), raison="")


def forced_states(corpus, folder):
    p = os.path.join(STATES_FORCED, corpus, folder, "etats_fin_forcee.pt")
    E = torch.load(p, map_location="cpu", weights_only=False)
    return E
