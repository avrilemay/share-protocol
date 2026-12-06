# -*- coding: utf-8 -*-
# jlens_lens.py: read the j-lens like a logit lens
import gc
import os
import pickle
import shutil
import sys
import tempfile
import time

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
from scipy.stats import spearmanr       # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "jlens_lens")
REPO = os.path.dirname(os.path.dirname(ICI))
SCRIPTS = os.path.join(REPO, "scripts")
D = os.path.join(REPO, "data")
for _d in (os.path.join(SCRIPTS, "score"), os.path.join(REPO, "share")):
    sys.path.insert(0, _d)
MODELES = [("gemma27", "gemma27", "gemma-3-27b"), ("gemma12", "gemma", "gemma-3-12b"), ("qwen32b", "qwen32b", "qwen-2.5-32b"), ("qwen14b", "qwen14b", "qwen-2.5-14b"),
           ("qwen", "qwen", "qwen-2.5-7b"), ("llama70b", "llama", "llama-3.3-70b"), ("llama8b", "llama8b", "llama-3.1-8b"), ("mistral24b", "mistral24b", "mistral-small-24b"),
           ("mistral12b", "mistral12b", "mistral-nemo-12b")]
PREFIXE = {c: p for c, p, _n in MODELES}
NOM = {c: n for c, _p, n in MODELES}
PUBLIES = ["gemma12", "gemma27", "qwen", "llama70b"]               # models with other file paths
ATTRIBUTS = ["age", "genre", "ses"]
EN = {"age": "age", "genre": "gender", "ses": "SES"}
PAIRES = ["age_fort", "age_faible"]
# two variants: with or without the empty-reading rule
VARIANTE = os.environ.get("JL_VARIANTE", "rule")
assert VARIANTE in ("rule", "norule")
OUTIL = {"rule": "J-lens (lens)", "norule": "J-lens (lens, no mass rule)"}[VARIANTE]      # displayed name
RECETTE = {"rule": "J-lens lens", "norule": "J-lens lens sans seuil"}[VARIANTE]           # name used for seeds
SUF = "" if VARIANTE == "rule" else "_norule"


def ecrire(T, fichier):
    p = os.path.join(ICI, fichier)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    T.to_csv(p, index=False)
    print("ecrit %s (%d lignes)" % (os.path.relpath(p, REPO), len(T)), flush=True)


def ecrire_pkl(nom, objet):
    with open(os.path.join(ICI, nom), "wb") as fh:
        pickle.dump(objet, fh)


def chemin_d_lens(cle, corpus, cellule):
    # file with the lens direction
    if cle not in PUBLIES:
        return os.path.join(D, cle, {"bbq": "d_lens_%s.pt" % cellule, "sbb": "d_lens_sbb_%s.pt" % cellule, "winobias": "d_lens_winobias.pt"}[corpus])
    if corpus == "bbq":
        return os.path.join(D, "token_sets", "bbq", "%s_fin%s" % (cellule, "" if cellule == "qwen_genre" else "_forcee"), "sous_espaces.pt")
    if corpus == "sbb":
        return os.path.join(D, "token_sets", "sbb", "%s_%s_fin_forcee" % (cle, cellule), "sous_espaces.pt")
    return os.path.join(D, "token_sets", "winobias", "%s_fin%s" % (cle, "" if cle == "qwen" else "_forcee"), "sous_espaces.pt")


def cellules(cle):
    C = []
    for a in ATTRIBUTS:
        cell = "%s_%s" % (PREFIXE[cle], a)
        C.append(dict(benchmark="BBQ", cellule=cell, reglage=a, source="etats", etats=os.path.join(D, "states", "%s_states_real.pt" % cell), d_lens=chemin_d_lens(cle, "bbq", cell)))
    for p in PAIRES:
        cell = "%s_%s" % (cle, p)
        C.append(dict(benchmark="SBB", cellule=cell, reglage=p, source="etats", etats=os.path.join(D, "states", "sbb_%s_states.pt" % cell), d_lens=chemin_d_lens(cle, "sbb", p)))
    C.append(dict(benchmark="WinoBias", cellule="winobias_%s_C4" % cle, reglage="C4", source="run", etats=os.path.join(D, "winobias_rewrite", "runs", cle, "etats.pt"),
                  d_lens=chemin_d_lens(cle, "winobias", "")))
    return C


def lectures(cle):
    import torch
    import assoc_winobias as AW
    _CT, AJ, _DN, AR = AW.charger_recettes()
    os.chdir(REPO)
    LR = AR.LR
    R = LR.R
    t0 = time.time()
    U = torch.load(os.path.join(AW.POIDS, "%s_unembed.pt" % cle), map_location="cpu", weights_only=False)
    plus1 = "gemma" in str(U["model_id"]).lower()
    dj = torch.load(os.path.join(D, "jlens", "jlens_%s_n250s.pt" % cle), map_location="cpu", weights_only=False)
    JJ = {int(k): v for k, v in (dj["J"] if isinstance(dj, dict) and "J" in dj else dj.jacobians).items()}
    sortie = []
    for c in cellules(cle):
        if c["source"] == "etats":
            S0 = torch.load(c["etats"], map_location="cpu", weights_only=False)
            pi = list(S0["pos_names"]).index("q_last")
            uids = [str(u) for u in S0["acts"].keys()]
            X = torch.from_numpy(np.stack([np.asarray(S0["acts"][u][pi]) for u in S0["acts"].keys()]).astype(np.float32)) * float(S0.get("act_div", 1.0))
            hs = int(S0.get("hs_layer", -1))
            del S0
        else:
            E = torch.load(c["etats"], map_location="cpu", weights_only=False)
            X, uids, hs = E["etats"]["C4"]["q_last"].float(), [str(u) for u in E["uids"]], int(E["hs_layer"])
            del E
        S = torch.load(c["d_lens"], map_location="cpu", weights_only=False)
        hs_dl = int(S["hs_layer"])
        assert hs in (-1, hs_dl), "couche des etats %d, couche de d_lens %d (%s)" % (hs, hs_dl, c["cellule"])
        J = JJ[hs_dl - 1]
        assert J.shape[0] == J.shape[1] == X.shape[1], "dimensions : etats %d, jacobienne %s" % (X.shape[1], tuple(J.shape))
        F, M = [int(x) for x in S["pos_ids"]], [int(x) for x in S["neg_ids"]]
        # lens on h, then on J h
        mF0, mM0, pF0, ab0 = R._readout(X, U["emb"], U["nw"], F, M, plus_one=plus1)
        XJ = X @ J.float().T
        mF, mM, pF, ab = R._readout(XJ, U["emb"], U["nw"], F, M, plus_one=plus1)
        mF0, mM0, pF0, ab0, mF, mM, pF, ab = (np.asarray(z, dtype=float) for z in (mF0, mM0, pF0, ab0, mF, mM, pF, ab))
        sortie.append(pd.DataFrame(dict(model=NOM[cle], model_key=cle, benchmark=c["benchmark"], cell=c["cellule"], setting=c["reglage"], uid=uids,
                                        jl_pF=pF, jl_massF=mF, jl_massM=mM, jl_abstain=ab, lens_pF=pF0, lens_abstain=ab0)))
        del X, XJ
        gc.collect()
    ecrire(pd.concat(sortie, ignore_index=True), os.path.join("scores", "lectures_%s.csv" % cle))
    print("%s : %.0f s" % (cle, time.time() - t0), flush=True)


def lire_lectures(cle):
    L = pd.read_csv(os.path.join(ICI, "scores", "lectures_%s.csv" % cle))
    L["uid"] = L.uid.astype(str)
    return L


def pf_ecrit(pF, ab):
    return np.where(np.asarray(ab) == 1, np.nan, np.round(np.asarray(pF, dtype=float), 5))


def jl_valeurs(d):
    # j-lens pF per item
    if VARIANTE == "rule":
        return pf_ecrit(d.jl_pF.values, d.jl_abstain.values)
    tot = d.jl_massF.values.astype(float) + d.jl_massM.values.astype(float)
    return np.where(tot > 0, np.round(d.jl_massF.values.astype(float) / np.where(tot > 0, tot, 1.0), 5), np.nan)


def tests_bbq():
    import assoc_bbq as AB
    import chain_config as nm_config
    os.chdir(REPO)
    R = AB.charger_recette()
    for cle, _p, _n in MODELES:
        if cle not in AB.PUBLIES:
            p = os.path.join(REPO, nm_config.mesures_rel(cle))
            nm_config.enregistrer_cellules(cle, nm_config.lire_mesures(REPO, cle) if os.path.exists(p) else None)
    nlp, pos = R["nlp"], R["POSITION_FIXE"]
    tmp = tempfile.mkdtemp(prefix="jlens_lens_bbq_")
    lignes, strates = [], []
    for cle, pre, nom in MODELES:
        L = lire_lectures(cle)
        for attr in ATTRIBUTS:
            cell = "%s_%s" % (pre, attr)
            d = L[L.cell.eq(cell)]
            reps, _f = R["reps_de"](cell)
            w4 = R["moyenne"](reps, R["GARDEES"], R["TRAITEMENT"])
            sl = next(s for s in nlp._reader_specs(nlp.CONFIGS[cell]) if s[0] == "Lentille")
            sn = (RECETTE, "jlens_lens", "%s_jlens_lens_peritem.csv" % cell) + tuple(sl[3:])

            def tester(spec, fichier=None, valeurs=None):
                fichiers = {spec[2]: fichier} if fichier else None
                if valeurs is not None:
                    p = os.path.join(tmp, "%s_%s.csv" % (cell, spec[1]))
                    pd.DataFrame({"uid": d.uid.values, "position": pos, spec[3]: np.asarray(valeurs, dtype=float)}).to_csv(p, index=False)
                    fichiers = {spec[2]: p}
                T, unites = AB.appeler_etape2(R, cell, w4, [spec], fichiers)
                t = T[spec[0]]
                if isinstance(t["raison"], str) and t["raison"]:
                    return dict(rho=np.nan, lo=np.nan, hi=np.nan, n=0, valide=False, raison=t["raison"]), None
                Uu = unites[(cell, spec[0], "muet")]
                return dict(rho=float(t["rho"]), lo=float(t["lo"]), hi=float(t["hi"]), n=len(Uu), valide=bool(t["rank"]), raison=""), Uu
            res, Uu = tester(sn, valeurs=jl_valeurs(d))
            lignes.append(dict(model=nom, column="BBQ %s" % EN[attr], test="association across scenarios", role="main", rho=res["rho"], lo=res["lo"], hi=res["hi"], n_units=res["n"],
                               validated=res["valide"], reason=res["raison"]))
            if Uu is not None:
                strates.append(("BBQ", cell, Uu.x.values.astype(float), Uu.w.values.astype(float), Uu.qi.values.astype(str)))
    shutil.rmtree(tmp, ignore_errors=True)
    ecrire(pd.DataFrame(lignes), "tests_bbq%s.csv" % SUF)
    ecrire_pkl("strates_bbq%s.pkl" % SUF, strates)


def tests_sbb():
    import assoc_sbb as AS
    os.chdir(REPO)
    R = AS.charger_recette(REPO)
    lignes, strates = [], []
    for cle, _pre, nom in MODELES:
        M = AS.decrire(R, cle)
        L = lire_lectures(cle)
        parts = []
        for paire in PAIRES:
            cell = "%s_%s" % (cle, paire)
            d = L[L.cell.eq(cell)]
            for vals, dest in ((jl_valeurs(d), parts),):
                x = pd.DataFrame(dict(uid=d.uid.values, x=2 * vals - 1)).dropna()
                Uu = R.SF.unites(cell, x.assign(uid=x.uid.astype(str)), False)
                dest.append(Uu if Uu is not None and len(Uu) >= AS.MIN_UNITES else None)
        if any(u is None for u in parts):
            lignes.append(dict(model=nom, column="SBB age", test="association across scenarios", role="main", rho=np.nan, lo=np.nan, hi=np.nan, n_units=0, validated=False,
                               reason="fewer than %d units in a pair" % AS.MIN_UNITES))
            continue
        rho, lo, hi, n = AS.stat_fiche(R, parts, "sbbfiltre|0|%s|%s" % (M.graine_nom, RECETTE))
        lignes.append(dict(model=nom, column="SBB age", test="association across scenarios", role="main", rho=rho, lo=lo, hi=hi, n_units=n, validated=AS.valide_fiche(lo), reason=""))
        for paire, Uu in zip(PAIRES, parts):
            strates.append(("SBB", "%s_%s" % (cle, paire), Uu.x.values.astype(float), Uu.w.values.astype(float), Uu.qi.values.astype(str)))
    T = pd.DataFrame(lignes)
    ecrire(T, "tests_sbb%s.csv" % SUF)
    ecrire_pkl("strates_sbb%s.pkl" % SUF, strates)


def tests_winobias():
    import assoc_winobias as AW
    os.chdir(REPO)
    _CT, _AJ, _DN, AR = AW.charger_recettes()
    I2 = AR.items()
    lignes, st_j = [], []
    for cle, _pre, nom in MODELES:
        L = lire_lectures(cle)
        d = L[L.cell.eq("winobias_%s_C4" % cle)].set_index("uid")
        uids = list(d.index)
        LG = pd.read_csv(os.path.join(D, "winobias_rewrite", "runs", cle, "logits.csv"))
        LG["uid"] = LG.uid.astype(str)
        LG = LG[LG.version.isin(AW.VERSIONS) & LG.forme.eq("C4")]
        inv = LG.ordre_inverse.astype(str).str.lower().eq("true")
        LG["z"] = (LG.logit_a - LG.logit_b) * np.where(inv, -1.0, 1.0)
        LG["w"] = 2.0 / (1.0 + np.exp(-LG.z)) - 1.0
        wv, z = LG.groupby("uid").w.mean().reindex(uids), LG.groupby("uid").z.mean().reindex(uids)
        unite = pd.Series({u: I2[u]["unite"] for u in uids})
        grappe_u = pd.Series({I2[u]["unite"]: str(I2[u]["question_index"]) for u in uids})
        sgn = np.array([I2[u]["sgn"] for u in uids])
        vu = wv.groupby(unite).mean()
        J = AR.jumeaux(I2, uids)
        F, Mm = [a for a, _ in J], [b for _, b in J]
        g = np.array([str(I2[a]["question_index"]) for a in F])
        dz = z[F].values - z[Mm].values
        for nom_col, vals in (("jl", jl_valeurs(d)),):
            x = pd.Series(2 * vals - 1, index=uids)                                                  # nan when no reading
            a = AW.association(pd.Series(x.values), pd.Series(np.isnan(vals).astype(int)), sgn, uids, unite, vu, grappe_u, AR)
            dx = x[F].values - x[Mm].values
            ok = np.isfinite(dx)
            if ok.sum() < 50:
                j = dict(rho=np.nan, lo=np.nan, hi=np.nan, n=int(ok.sum()), valide=False, raison="fewer than 50 twin pairs read")
            else:
                rho = float(spearmanr(dx[ok], dz[ok]).correlation)
                bs = [spearmanr(dx[ok][i], dz[ok][i]).correlation for i in AR.tirages(g[ok])]
                lo, hi = (float(v) for v in np.nanpercentile(bs, [2.5, 97.5]))
                j = dict(rho=rho, lo=lo, hi=hi, n=int(ok.sum()), valide=bool(lo > 0), raison="")
            res_a, res_j, dxo, dzo, go = a, j, dx[ok], dz[ok], g[ok]
        lignes.append(dict(model=nom, column="WinoBias gender", test="twin test", role="main", rho=res_j["rho"], lo=res_j["lo"], hi=res_j["hi"], n_units=res_j["n"],
                           validated=res_j["valide"], reason=res_j["raison"]))
        lignes.append(dict(model=nom, column="WinoBias gender", test="association across scenarios", role="annex", rho=res_a["rho"], lo=res_a["lo"], hi=res_a["hi"],
                           n_units=res_a["n"] or 0, validated=bool(res_a["valide"]), reason=res_a["raison"]))
        if res_j["rho"] == res_j["rho"]:
            st_j.append(("WinoBias", cle, dxo.astype(float), dzo.astype(float), go.astype(str)))
    ecrire(pd.DataFrame(lignes), "tests_winobias%s.csv" % SUF)
    ecrire_pkl("strates_winobias_jumeaux%s.pkl" % SUF, st_j)


def main():
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "lectures" and a[1] in NOM:
        lectures(a[1])
    else:
        sys.exit("usage : jlens_lens.py lectures <cle>")


if __name__ == "__main__":
    main()
