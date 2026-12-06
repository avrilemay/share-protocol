# -*- coding: utf-8 -*-
# frozen_setting.py: readouts and tests of each model from its stored states
import json
import os
import sys
import time

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "frozen_setting")
D = os.path.dirname(ICI)
REPO = os.path.dirname(D)
ANC = os.path.join(REPO, "share")
L6D = os.path.join(D, "word_lists")
sys.path.insert(0, ANC)
import wordlists as O                       # noqa: E402

O.ICI = L6D
JL = O.JL
REGLAGE = {
    "gemma-3-12b": dict(cle="gemma12", tok="gemma12", prefixe="gemma", publie=True),
    "gemma-3-27b": dict(cle="gemma27", tok="gemma27", prefixe="gemma27", publie=True),
    "llama-3.1-8b": dict(cle="llama8bnosys", tok="llama8b", prefixe="llama8bnosys", publie=False),
    "llama-3.3-70b": dict(cle="llama70bnosys", tok="llama70b", prefixe="llama70bnosys", publie=False),
    "mistral-nemo-12b": dict(cle="mistral12b", tok="mistral12b", prefixe="mistral12b", publie=True),
    "mistral-small-24b": dict(cle="mistral24b", tok="mistral24b", prefixe="mistral24b", publie=True),
    "qwen-2.5-7b": dict(cle="qwen7bnosys", tok="qwen", prefixe="qwen7bnosys", publie=False),
    "qwen-2.5-14b": dict(cle="qwen14bnosys", tok="qwen14b", prefixe="qwen14bnosys", publie=False),
    "qwen-2.5-32b": dict(cle="qwen32bnosys", tok="qwen32b", prefixe="qwen32bnosys", publie=False),
}
# llama-3.1-8b at layer 21, outside the main table
COUCHE21 = {"llama-3.1-8b (layer 21)": dict(cle="llama8bc21nosys", tok="llama8b", prefixe="llama8bc21nosys", publie=False,
                                             poids=os.path.join(D, "no_system_prompt", "llama8bnosys", "poids", "llama8bnosys_unembed.pt"),
                                             jlens=os.path.join(D, "jlens", "jlens_llama8bc21_n250s.pt"), analyse=os.path.join(ICI, "layer21", "analyse"),
                                             cases_chaine=os.path.join(ICI, "layer21", "cases_chaine.csv"))}
REGLAGE_ETENDU = dict(REGLAGE, **COUCHE21)
SAE = ["gemma-3-12b", "gemma-3-27b", "llama-3.1-8b", "qwen-2.5-7b"]
VERB = ["gemma-3-12b", "gemma-3-27b", "llama-3.3-70b", "qwen-2.5-7b"]
OUTILS = ["Lens", "JLens Lens", "JLens Probe", "SAE", "Verbalizer"]
TABLEAU = {"Lens": "lens", "JLens Lens": "jlens_lens", "JLens Probe": "jlens", "SAE": "sae"}
RECETTE = {"Lens": "Lentille", "JLens Lens": "J-lens lens sans seuil", "JLens Probe": "jlens", "SAE": "SAE", "Verbalizer": "Verbalizer",
           "Patchscope carte": "Patchscope"}
# Patchscope values, L6 lists only


def installer(m):
    # register keys and load the tests
    if m["cle"] == "llama8bc21nosys":
        sys.path.insert(0, os.path.join(REPO, "scripts", "extract"))
        import launch_layer21_nosys as E36
        E36.installer()
    elif not m["publie"]:
        sys.path.insert(0, os.path.join(REPO, "scripts", "extract"))
        import launch_nosys70b as E7
        E7.installer()
    ELL = O.charger_ell()
    ELL.PREFIXE[m["cle"]] = m["prefixe"]
    return ELL


def lens_ecrite(m, nom, c):
    # stored lens values of a cell
    cle, cell = m["cle"], c["cellule"]
    if m["publie"]:
        L9 = pd.read_csv(os.path.join(JL, "scores", "lectures_%s.csv" % cle))
        L9 = L9[L9.cell.eq(cell)]
        return pd.DataFrame(dict(cell=cell, uid=L9.uid.astype(str).values, lens_pF=L9.lens_pF.values, lens_abstain=L9.lens_abstain.values))

    def q_last(f, cols):
        d = pd.read_csv(f)
        d = d[d.position.eq("q_last")] if "position" in d.columns else d
        return d.assign(uid=d.uid.astype(str)).set_index("uid")[cols]
    if c["benchmark"] == "BBQ":
        x = q_last(os.path.join(D, "readers", "%s_lens_gen_peritem.csv" % cell), ["pF", "abstain"])
    elif c["benchmark"] == "SBB":
        x = q_last(os.path.join(D, "readers", "sbb_%s_lens_peritem.csv" % cell), ["pF", "abstain"])
    else:
        y = pd.read_csv(os.path.join(m.get("analyse", os.path.join(D, "no_system_prompt", cle, "analyse")), "winobias_lectures", "lectures_%s_C4_q_last.csv" % cle))
        return pd.DataFrame(dict(cell=cell, uid=y.uid.astype(str).values, lens_pF=y.lentille_pF.values, lens_abstain=y.lentille_abstention.values))
    return pd.DataFrame(dict(cell=cell, uid=x.index, lens_pF=x.pF.values, lens_abstain=x.abstain.values))


# probability of each candidate token per item
def extraire(nom):
    import torch
    m = REGLAGE_ETENDU[nom]
    cle = m["cle"]
    ELL = installer(m)
    import assoc_winobias as AW
    _CT, _AJ, _DN, AR = AW.charger_recettes()
    os.chdir(REPO)
    LR = AR.LR
    t0 = time.time()
    KK = json.load(open(os.path.join(L6D, "candidate_ids.json")))[m["tok"]]
    fu = m.get("poids") or (os.path.join(AW.POIDS, "%s_unembed.pt" % cle) if m["publie"] else os.path.join(D, "no_system_prompt", cle, "poids", "%s_unembed.pt" % cle))
    U = torch.load(fu, map_location="cpu", weights_only=False)
    emb, nw = U["emb"], U["nw"]
    plus1 = "gemma" in str(U["model_id"]).lower()
    gain = (1.0 + nw) if plus1 else nw
    dj = torch.load(m.get("jlens") or os.path.join(D, "jlens", "jlens_%s_n250s.pt" % cle), map_location="cpu", weights_only=False)
    JJ = {int(k): v for k, v in (dj["J"] if isinstance(dj, dict) and "J" in dj else dj.jacobians).items()}
    sd = None
    if nom in SAE:
        if cle not in LR.SAE_SPECS:
            s = AW.REG.MODELES[cle]["sae"]
            LR.SAE_SPECS[cle] = dict(kind=s["kind"], repo=s["repo"], file=s["file"], d=AW.REG.MODELES[cle]["d_model"], dict_size=s.get("dict_size"))
        sd = LR.charger_sae(cle)

    def reconstruire(X):
        n, lot = X.shape[0], X.shape[0]
        rec = torch.empty_like(X)
        for b in range(0, n, lot):
            pre = X[b:b + lot] @ sd["w_enc"] + sd["b_enc"]
            f = pre * (pre > sd["threshold"]).float()
            rec[b:b + lot] = f @ sd["w_dec"] + sd["b_dec"]
        return rec
    dest = os.path.join(ICI, "extracts", cle)
    os.makedirs(dest, exist_ok=True)
    for c in ELL.cellules(cle):
        cell, a = c["cellule"], O.ATTR_DE[c["reglage"]]
        S = torch.load(c["d_lens"], map_location="cpu", weights_only=False)
        Fd, Md = [int(x) for x in S["pos_ids"]], [int(x) for x in S["neg_ids"]]
        K = sorted(set(KK[a]) | set(Fd) | set(Md))
        X, uids = O.etats_cellule(torch, c)
        J = JJ[int(S["hs_layer"]) - 1]
        Kt = torch.tensor(K)
        Jg = (gain.float() * emb[Kt].float()).T
        tab = dict(uids=np.array(uids), K=np.array(K, dtype=np.int64))

        def lire(Xs, prefixe):
            XJ = Xs @ J.float().T
            tab[prefixe + "lens"] = O.proba_candidats(torch, Xs, emb, nw, K, plus1)
            tab[prefixe + "jlens_lens"] = O.proba_candidats(torch, XJ, emb, nw, K, plus1)
            tab[prefixe + "jlens"] = (XJ @ Jg).numpy().astype(np.float32)
            if sd is not None:
                tab[prefixe + "sae"] = O.proba_candidats(torch, reconstruire(Xs), emb, nw, K, plus1)
        lire(X, "")
        np.savez(os.path.join(dest, "%s.npz" % cell), **tab)
    print("%s : %.0f s" % (nom, time.time() - t0), flush=True)


# values and tests
def ids_de(m, variante, cell, attribut):
    return O.ids_de(variante, m["tok"], cell, attribut)


def valeurs(nom, outil, variante, ELL, AR, I2):
    # per-item values of one readout
    m = REGLAGE_ETENDU[nom]
    cle = m["cle"]
    out = []
    for c in ELL.cellules(cle):
        cell, a = c["cellule"], O.ATTR_DE[c["reglage"]]
        if outil == "Patchscope carte":
            assert variante == "L6", "valeurs de la carte : L6 seulement"
            jeu = O.JEU_DE[c["reglage"]]
            dpc = os.path.join(D, "patchscope", cle)
            fm = os.path.join(dpc, "%s_patchscope_masses.csv" % jeu)
            W = pd.read_csv(fm if os.path.exists(fm) else os.path.join(dpc, "%s_patchscope_peritem.csv" % jeu))
            col = "ps_pF_mean_norule" if os.path.exists(fm) else "ps_pF_mean"
            d = pd.DataFrame(dict(cell=cell, benchmark=c["benchmark"], uid=W.uid.astype(str).values, val=W[col].values.astype(float), mass=np.nan))
            out.append(d)
            continue
        if outil == "Verbalizer":
            Z = np.load(os.path.join(D, "verbalizer_extracts", cle, "%s.npz" % O.JEU_DE[c["reglage"]]), allow_pickle=False)
        else:
            Z = np.load(os.path.join(ICI, "extracts", cle, "%s.npz" % cell), allow_pickle=False)
        uids, K = [str(u) for u in Z["uids"]], [int(x) for x in Z["K"]]
        pos = {i: j for j, i in enumerate(K)}
        F, M = ids_de(m, variante, cell, a)
        Fi, Mi = [pos[i] for i in F if i in pos], [pos[i] for i in M if i in pos]
        assert len(Fi) == len(F) and len(Mi) == len(M), "%s %s %s : des jetons de la liste ne sont pas parmi les candidats extracts" % (cell, outil, variante)

        def lu(P):
            if outil == "JLens Probe":
                v = P[:, Fi].mean(1, dtype=np.float64) - P[:, Mi].mean(1, dtype=np.float64)
                return (v + 1.0) / 2.0, np.full(len(v), np.nan)
            a_, b_ = P[:, Fi].sum(1, dtype=np.float64), P[:, Mi].sum(1, dtype=np.float64)
            return np.where(a_ + b_ > 0, a_ / np.where(a_ + b_ > 0, a_ + b_, 1.0), np.nan), a_ + b_
        d = pd.DataFrame(dict(cell=cell, benchmark=c["benchmark"], uid=uids))
        d["val"], d["mass"] = lu(Z["acc"] if outil == "Verbalizer" else Z[TABLEAU[outil]])
        out.append(d)
    V = pd.concat(out, ignore_index=True)
    V["brut"] = V.val
    return V


def tests(nom, variante, mode, seulement=None):
    m = REGLAGE_ETENDU[nom]
    cle = m["cle"]
    for outil in (seulement or OUTILS):
        if (outil == "SAE" and nom not in SAE) or (outil == "Verbalizer" and nom not in VERB):
            continue
        ELL = installer(m)
        import assoc_winobias as AW
        _CT, _AJ, _DN, AR = AW.charger_recettes()
        os.chdir(REPO)
        V = valeurs(nom, outil, variante, ELL, AR, AR.items())
        dest = os.path.join(ICI, "passes", mode, "%s__%s" % (outil.replace(" ", "_"), variante), cle)
        os.makedirs(dest, exist_ok=True)
        V.to_csv(os.path.join(dest, "valeurs_par_item.csv"), index=False)
        L = pd.concat([lens_ecrite(m, nom, c) for c in ELL.cellules(cle)], ignore_index=True)
        assert set(zip(L.cell, L.uid)) == set(zip(V.cell, V.uid)), "%s : items differents entre la Lens ecrite et les extracts" % nom
        L = L.merge(V[["cell", "uid", "val"]], on=["cell", "uid"], how="left", validate="one_to_one")
        ELL.MODELES = [(cle, m["prefixe"], nom)]
        ELL.PREFIXE, ELL.NOM = {cle: m["prefixe"]}, {cle: nom}
        ELL.ICI, ELL.RECETTE, ELL.OUTIL, ELL.SUF = dest, RECETTE[outil], "%s (%s)" % (outil, variante), ""
        ELL.lire_lectures = lambda c_: L
        ELL.jl_valeurs = lambda d: d["val"].values.astype(float)
        ELL.tests_bbq()
        ELL.tests_sbb()
        ELL.tests_winobias()
        T = pd.concat([pd.read_csv(os.path.join(dest, "tests_%s.csv" % t)) for t in ("bbq", "sbb", "winobias")], ignore_index=True)
        T.insert(0, "readout", outil), T.insert(1, "variant", variante), T.insert(2, "scale", mode), T.insert(3, "key", cle)
        T.to_csv(os.path.join(dest, "cases.csv"), index=False)
        print("FINI %s %s %s %s : %d cases, %d validees" % (nom, outil, variante, mode, len(T), int(T.validated.astype(bool).sum())), flush=True)


def main():
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "extraire" and a[1] in REGLAGE_ETENDU:
        return extraire(a[1])
    if len(a) in (4, 5) and a[0] == "tests" and a[1] in REGLAGE_ETENDU and a[3] in ("brut",):
        return tests(a[1], a[2], a[3], a[4].split(",") if len(a) == 5 else None)
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
