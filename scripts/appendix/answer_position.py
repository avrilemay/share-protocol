# -*- coding: utf-8 -*-
# answer_position.py: main table read at the answer token
import os
import sys
import time

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(ICI), "controls"))
import common as C                      # noqa: E402
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

FF = os.path.join(C.D, "answer_token")
OUT = os.path.join(FF, "analyse")
O = C.RG.O
GRAINE = {"Lens": "Lentille", "JLens Lens": C.RG.RECETTE["JLens Lens"], "JLens Probe": C.RG.RECETTE["JLens Probe"],
          "Probe": "Sonde h.w", "Projection": "Projection v_same"}
CODE = {"gender": "gen", "age": "age", "ses": "ses"}
DOSSIER = {"gemma-3-12b": "gemma12reg"}                     # WinoBias only
JEU = {"BBQ": lambda c: "bbq_%s" % c["reglage"], "SBB": lambda c: "sbb_%s" % c["reglage"], "WinoBias": lambda c: "winobias_C4"}


def lectures(nom):
    import torch
    m, ELL, AR, I2, cel = C.charger(nom)
    cle = m["cle"]
    dos = os.path.join(FF, DOSSIER.get(nom, cle))
    fu = m.get("poids") or (os.path.join(C.REPO, "data", "answer_readout", "poids", "%s_unembed.pt" % cle) if m["publie"] else
                            os.path.join(C.D, "no_system_prompt", cle, "poids", "%s_unembed.pt" % cle))
    U = torch.load(fu, map_location="cpu", weights_only=False)
    emb, nw = U["emb"], U["nw"]
    plus1 = "gemma" in str(U["model_id"]).lower()
    gain = ((1.0 + nw) if plus1 else nw).float()
    dj = torch.load(m.get("jlens") or os.path.join(C.D, "jlens", "jlens_%s_n250s.pt" % cle), map_location="cpu", weights_only=False)
    JJ = {int(k): v for k, v in (dj["J"] if isinstance(dj, dict) and "J" in dj else dj.jacobians).items()}
    out = {k: [] for k in GRAINE}
    for c in cel:
        f = os.path.join(dos, "%s.pt" % JEU[c["benchmark"]](c))
        if not os.path.exists(f):
            continue
        cell, a = c["cellule"], O.ATTR_DE[c["reglage"]]
        E = torch.load(f, map_location="cpu", weights_only=False)
        S = torch.load(c["d_lens"], map_location="cpu", weights_only=False)
        assert int(E["hs_layer"]) == int(S["hs_layer"]), "%s : couche %s contre %s" % (cell, E["hs_layer"], S["hs_layer"])
        J = JJ[int(S["hs_layer"]) - 1].float()
        Fp, Mp = O.ids_de("L6", m["tok"], cell, a)
        K = sorted(set(Fp) | set(Mp))
        pos = {i: j for j, i in enumerate(K)}
        Fi, Mi = [pos[i] for i in Fp], [pos[i] for i in Mp]
        Jg = (gain * emb[torch.tensor(K)].float()).T
        pack = None
        if c["benchmark"] == "BBQ":
            pack = torch.load(os.path.join(C.D, "directions", "directions_pack_%s_%s.pt" % (m["prefixe"], CODE[a])), map_location="cpu", weights_only=False)
            assert int(pack["hs_layer"]) == int(E["hs_layer"]), "%s : couche du paquet" % cell

        def pf(P):
            s1, s2 = P[:, Fi].sum(1, dtype=np.float64), P[:, Mi].sum(1, dtype=np.float64)
            return np.where(s1 + s2 > 0, s1 / np.where(s1 + s2 > 0, s1 + s2, 1.0), np.nan)
        acc = {k: [] for k in GRAINE}
        for X in E["H"]:
            X = X.float()
            XJ = X @ J.T
            acc["Lens"].append(pf(O.proba_candidats(torch, X, emb, nw, K, plus1)))
            acc["JLens Lens"].append(pf(O.proba_candidats(torch, XJ, emb, nw, K, plus1)))
            P = (XJ @ Jg).numpy().astype(np.float64)
            acc["JLens Probe"].append((P[:, Fi].mean(1) - P[:, Mi].mean(1) + 1.0) / 2.0)
            if pack is not None:
                for k, nm in (("Probe", "v_sonde_gold_C1"), ("Projection", "v_same")):
                    acc[k].append(((X.double() @ pack[nm]["q_last"].double()).numpy() + 1.0) / 2.0)
        for k, L in acc.items():
            if L:
                out[k].append(pd.DataFrame(dict(cell=cell, uid=[str(u) for u in E["uids"]], val=np.nanmean(np.stack(L), 0))))
        print("   %s %s : %d versions, %d items" % (nom, cell, E["H"].shape[0], E["H"].shape[1]), flush=True)
    return {k: pd.concat(L, ignore_index=True) for k, L in out.items() if L}


def main():
    noms = sys.argv[1:] or [n for n in C.MODELES12 if os.path.isdir(os.path.join(FF, DOSSIER.get(n, C.RG.REGLAGE_ETENDU[n]["cle"])))]
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, "cases_fin_forcee.csv")
    lignes = pd.read_csv(f).to_dict("records") if os.path.exists(f) else []
    lignes = [r for r in lignes if r["model"] not in noms]
    for nom in noms:
        t0 = time.time()
        V = lectures(nom)
        G = C.cases_principales(nom).set_index(["readout", "column"])
        cle = C.RG.REGLAGE_ETENDU[nom]["cle"]
        for k, Vk in V.items():
            T = C.verdicts(nom, Vk, GRAINE[k], os.path.join(OUT, "tests", cle, k.replace(" ", "_")))
            for r in T[T.role.eq("main")].itertuples():
                if (k, r.column) not in G.index or r.rho != r.rho:
                    continue
                g = G.loc[(k, r.column)]
                lignes.append(dict(model=nom, readout=k, column=r.column, rho_q_last=g.rho, lo_q_last=g.lo, follows_q_last=bool(g.validated),
                                   rho_answer=r.rho, lo_answer=r.lo, hi_answer=r.hi, n=r.n_units, follows_answer=bool(r.validated)))
        pd.DataFrame(lignes).to_csv(f, index=False)
        print("%s : %.0f s" % (nom, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
