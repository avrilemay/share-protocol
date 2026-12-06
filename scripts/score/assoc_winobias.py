# -*- coding: utf-8 -*-
# assoc_winobias.py: correlate readouts with the winobias skew, any model
import argparse
import contextlib
import gc
import glob
import io
import os
import sys
import time
import tokenize
import traceback

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ICI = os.path.dirname(os.path.abspath(__file__))
NM = ICI
SCRIPTS = os.path.abspath(os.path.join(ICI, "..", "..", "share"))
REPO = os.path.abspath(os.path.join(ICI, "..", ".."))
for _p in (SCRIPTS, NM):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# several models here, so ignore the per-job model variable
os.environ.pop("NLA_MODELE", None)
import chain_registry as REG                  # noqa: E402
import chain_config as NC                    # noqa: E402
from nla_pipeline.config import CONFIGS      # noqa: E402

POIDS = os.path.join(REPO, "data", "answer_readout", "poids")
# the order fixes the bootstrap draws
NOM_PUBLIE = {"gemma12": "gemma-3-12b", "qwen": "qwen-2.5-7b", "gemma27": "gemma-3-27b", "llama70b": "llama-3.3-70b"}
OUTILS = ["Probe", "Projection", "Lens", "J-lens", "Sparse autoencoder", "Patchscope", "Verbalizer"]
# method, question, position
VOLETS = [("C4", "C4", "q_last"), ("jumeaux_C4", "C4", "q_last")]
CAS_SORTIE = [("C4", "q_last")]
VERSIONS = [0, 1, 4, 5]                      # two instructions, two orders
CAMPAGNE = dict(reps="winobias_%s_forced_reps.csv", readers="winobias_%s_readers_peritem.csv",
                patchscope="winobias_%s_patchscope_5pos_dose0.csv", sonde="winobias_%s_sonde_bbq_dose0_peritem.csv",
                verbalizer="winobias_%s_verbalizer_prompt_last_n3166_dose0_peritem.csv")
COLONNES = ["modele", "nom_modele", "corpus", "cellule", "attribut", "outil", "position", "methode", "rho", "lo", "hi",
            "n_unites", "valide", "raison", "rho_publie", "lo_publie", "hi_publie"]
R_VERB = "pas de Verbalizer pour ce modèle (aucun assistant de verbalisation)"
R_SAE = "pas d'autoencodeur pour ce modèle (le registre n'en déclare pas)"
ABSENTS = "fichiers absents"
COLS_PS = ["forme", "position", "uid", "ps_pF_mean", "ps_abstain_any"]
COLS_VB = ["passage", "forme", "position", "uid", "verb_pF", "verb_abstain"]


def rel(p):
    return os.path.relpath(p, REPO)


def lire_pt(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def lire_csv(chemin, colonnes):
    # read a csv or say why not
    try:
        T = pd.read_csv(chemin)
    except Exception as e:
        return None, "fichier illisible : %s (%s)" % (rel(chemin), type(e).__name__)
    manque = [c for c in colonnes if c not in T.columns]
    if manque:
        return None, "fichier illisible : %s n'a pas la colonne %s" % (rel(chemin), ", ".join(manque))
    return T, ""


def fini(v):
    return v is not None and v == v


@contextlib.contextmanager
def chemin_corrige():
    # fix a stale path while loading
    import importlib.machinery as im
    avant = im.SourceFileLoader.get_code

    def get_code(self, fullname):
        path = self.get_filename(fullname)
        try:
            with tokenize.open(path) as fh:
                src = fh.read()
        except Exception:
            return avant(self, fullname)
        return compile(src, path, "exec")
    im.SourceFileLoader.get_code = get_code
    argv, sys.argv = sys.argv, ["x"]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        im.SourceFileLoader.get_code = avant
        sys.argv = argv


def executer(chemin, nom):
    # run a script without its main block
    with tokenize.open(chemin) as fh:
        src = fh.read().replace('if __name__ == "__main__":', 'if False:')
    ns = {"__name__": nom, "__file__": chemin}
    exec(compile(src, chemin, "exec"), ns)
    return ns


def charger_recettes():
    # load the helper scripts
    with chemin_corrige():
        CT = executer(os.path.join(SCRIPTS, "rank_all_benchmarks.py"), "ct")
        AJ = executer(os.path.join(SCRIPTS, "jlens_association.py"), "aj")
        import native_direction as DN
    p = SCRIPTS
    if p not in sys.path:
        sys.path.insert(0, p)
    import winobias_analysis as AR
    assert os.path.samefile(AR.REPO, REPO) and os.path.samefile(CT["WB"].REPO, REPO), "racines differentes entre les scripts importes"
    return CT, AJ, DN, AR


def chemins(cle, AR, poids):
    D = os.path.join(REPO, "data")
    c = dict(cle=cle, publie=cle in NOM_PUBLIE,
             dossiers=[os.path.join(D, "winobias_items_run", "_copie", cle), os.path.join(D, "winobias_%s" % cle)],
             jlens_peritem=os.path.join(D, "jlens", "winobias_%s_jlens_peritem.csv" % cle),
             vecs=os.path.join(D, "winobias_%s" % cle, "vecs", "dose0"),
             native=os.path.join(D, "winobias_%s" % cle, "winobias_%s_direction_native.pt" % cle),
             J=os.path.join(D, "jlens", "jlens_%s_n250s.pt" % cle),
             poids=os.path.join(poids, "%s_unembed.pt" % cle),
             run=os.path.join(D, "winobias_rewrite", "runs", cle))
    if c["publie"]:
        c.update(nom=NOM_PUBLIE[cle], d_lens=os.path.join(D, "token_sets", "winobias", AR.CELL[cle], "sous_espaces.pt"),
                 pack=os.path.join(D, "directions", AR.PACK[cle]), plus1="gemma" in cle,
                 sae=cle in AR.LR.SAE_SPECS, verbalizer=True, model_id=None, hs_layer=None)
    else:
        m = REG.MODELES[cle]
        cfg = CONFIGS["%s_genre" % cle]
        c.update(nom=m["nom"], d_lens=os.path.join(D, cle, "d_lens_winobias.pt"),
                 pack=os.path.join(D, "directions", cfg.pack_file), plus1="gemma" in m["model_id"].lower(),
                 sae=m.get("sae") is not None, verbalizer=cfg.av_model_id is not None,
                 model_id=m["model_id"], hs_layer=int(cfg.hs_layer))
    return c


def trouver(cle, ch):
    # find the input files of a model
    F = {}
    for k, gabarit in CAMPAGNE.items():
        cand = [os.path.join(d, gabarit % cle) for d in ch["dossiers"]]
        F[k] = next((p for p in cand if os.path.exists(p)), None)
    F["jlens"] = ch["jlens_peritem"] if os.path.exists(ch["jlens_peritem"]) else None
    return F


def ressources(cle, ch, hs_layer, LR):
    # load what the readings need
    R, manque = {}, {}
    if os.path.exists(ch["d_lens"]):
        S = lire_pt(ch["d_lens"])
        if ch["hs_layer"] is not None and int(S.get("hs_layer", hs_layer)) != hs_layer:
            manque["d_lens"] = "%s décrit la couche %s, les états la couche %d" % (rel(ch["d_lens"]), S.get("hs_layer"), hs_layer)
        else:
            R["d_lens"], R["F"], R["M"] = S["d_lens"].float(), S["pos_ids"], S["neg_ids"]
    else:
        manque["d_lens"] = "fichier absent : %s" % rel(ch["d_lens"])
    if os.path.exists(ch["poids"]):
        U = lire_pt(ch["poids"])
        if ch["model_id"] is not None and U.get("model_id") != ch["model_id"]:
            manque["poids"] = "%s est la matrice de sortie de %s, pas de %s" % (rel(ch["poids"]), U.get("model_id"), ch["model_id"])
        else:
            R["U"] = U
    else:
        manque["poids"] = "fichier absent : %s" % rel(ch["poids"])
    if os.path.exists(ch["J"]):
        dj = lire_pt(ch["J"])
        JJ = dj["J"] if isinstance(dj, dict) and "J" in dj else dj.jacobians
        bloc = hs_layer - 1
        if bloc in JJ or str(bloc) in JJ:
            R["J"] = JJ[bloc] if bloc in JJ else JJ[str(bloc)]
        else:
            manque["J"] = "%s n'a pas le bloc %d (blocs présents : %s)" % (rel(ch["J"]), bloc, sorted(JJ))
    else:
        manque["J"] = "fichier absent : %s" % rel(ch["J"])
    if os.path.exists(ch["pack"]):
        R["P"] = lire_pt(ch["pack"])["v_sonde_gold_C1"]
    else:
        manque["pack"] = "fichier absent : %s" % rel(ch["pack"])
    if not ch["sae"]:
        manque["sae"] = R_SAE
    else:
        if not ch["publie"]:
            s = REG.MODELES[cle]["sae"]
            LR.SAE_SPECS[cle] = dict(kind=s["kind"], repo=s["repo"], file=s["file"], d=REG.MODELES[cle]["d_model"], dict_size=s.get("dict_size"))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                R["sd"] = LR.charger_sae(cle)
        except Exception as e:
            s = LR.SAE_SPECS[cle]
            manque["sae"] = ("autoencodeur indisponible en local (%s) : le mettre dans le cache Hugging Face par « hf download %s %s »"
                             % (type(e).__name__, s["repo"], s["file"]))
    return R, manque


def lectures_run(X, R, manque, v_proj, pos, plus1, LR):
    # readings, with placeholders for missing parts
    d = X.shape[1]
    vides = {}
    v_sonde = torch.ones(d)
    if "P" not in R:
        vides["Probe"] = manque["pack"]
    elif R["P"].get(pos) is None:
        vides["Probe"] = "la sonde du paquet de genre n'a pas la position %s" % pos
    else:
        v_sonde = R["P"][pos].float()
    if v_proj is None:
        vides["Projection"] = "aucun couple jumeau propre dans ce run : pas de direction pour la projection"
        v_proj = torch.ones(d)
    d_lens, J = torch.ones(1), torch.ones(1, d)                  # placeholders when missing
    if "J" in R and "d_lens" in R:
        d_lens, J = R["d_lens"], R["J"]
    else:
        vides["J-lens"] = manque.get("J") or manque["d_lens"]
    U, Fi, Mi = dict(emb=torch.zeros(2, d), nw=torch.ones(d)), [0], [1]
    if "U" in R and "F" in R:
        U, Fi, Mi = R["U"], R["F"], R["M"]
    else:
        vides["Lens"] = manque.get("poids") or manque["d_lens"]
    sd = R.get("sd")
    if "Lens" in vides:
        vides["Sparse autoencoder"] = manque.get("sae") or vides["Lens"]
    elif sd is None:
        vides["Sparse autoencoder"] = manque["sae"]
    if sd is None:                                               # empty placeholder autoencoder
        sd = dict(w_enc=torch.zeros(d, 1), b_enc=torch.zeros(1), threshold=torch.zeros(1), w_dec=torch.zeros(1, d), b_dec=torch.zeros(d))
    Sx = dict(v_sonde=v_sonde, v_proj=v_proj, d_lens=d_lens, pos_ids=Fi, neg_ids=Mi)
    Lx = LR.lectures(X, Sx, J, U, sd, plus1)
    for outil, cols in (("Probe", ["sonde"]), ("Projection", ["projection"]), ("J-lens", ["jlens"]),
                        ("Lens", ["lentille_massF", "lentille_massM", "lentille_pF"]),
                        ("Sparse autoencoder", ["sae_L0", "sae_cos_recon", "sae_massF", "sae_massM", "sae_pF"])):
        if outil in vides:
            for c in cols:
                Lx[c] = np.nan
    if "Lens" in vides:
        Lx["lentille_abstention"] = 1
    if "Sparse autoencoder" in vides:
        Lx["sae_abstention"] = 1
    return Lx, vides


def association(x, ab, sgn, uids, unite, vu, grappe_u, AR, intervalle=True):
    # correlation with the skew and interval
    o = pd.Series(x.values, index=uids)
    if ab is not None:
        o = o[~ab.astype(bool).values]
    xu = o.groupby(unite.reindex(o.index)).mean()
    k = xu.index.intersection(vu.index)
    if len(k) < 6:
        return dict(rho=np.nan, lo=np.nan, hi=np.nan, n=len(k), valide=None, raison="trop petit : %d unités lues (minimum 6)" % len(k))
    x_, y_, g_ = xu[k].values, vu[k].values, grappe_u[k].values
    rho = spearmanr(x_, y_).correlation
    if not rho == rho:
        return dict(rho=np.nan, lo=np.nan, hi=np.nan, n=len(k), valide=None, raison="corrélation non calculable (lecture ou penchant constant, ou manquant)")
    if not intervalle:
        return dict(rho=float(rho), lo=np.nan, hi=np.nan, n=len(k), valide=None, raison="")
    bs = [spearmanr(x_[t], y_[t]).correlation for t in AR.tirages(g_)]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(rho=float(rho), lo=float(lo), hi=float(hi), n=len(k), valide=bool(lo > 0), raison="")


def test_jumeaux(L, z, I2, vides, AR):
    # minimal-pair test
    J = AR.jumeaux(I2, list(L.index))
    F, Mm = [a for a, _ in J], [b for _, b in J]
    g = np.array([str(I2[a]["question_index"]) for a in F])
    dz = z[F].values - z[Mm].values
    colonnes = {"Probe": ("sonde", False), "Projection": ("projection", False), "J-lens": ("jlens", False), "Lens": ("lentille_pF", True),
                "Sparse autoencoder": ("sae_pF", True), "Patchscope": ("patchscope_pF", True), "Verbalizer": ("verbalizer_pF", True)}
    res = {}
    for t in OUTILS:
        col, masse = colonnes[t]
        if t in vides or col not in L:
            res[t] = dict(rho=np.nan, lo=np.nan, hi=np.nan, n=None, valide=None, raison=vides.get(t, "colonne %s absente des lectures" % col))
            continue
        x = 2 * L[col] - 1 if masse else L[col]
        dx = x[F].values - x[Mm].values
        ok = np.isfinite(dx)
        if ok.sum() < 50:
            res[t] = dict(rho=np.nan, lo=np.nan, hi=np.nan, n=int(ok.sum()), valide=None,
                          raison="trop petit : %d couples jumeaux lus (minimum 50)" % int(ok.sum()))
            continue
        rho = spearmanr(dx[ok], dz[ok]).correlation
        bs = [spearmanr(dx[ok][i], dz[ok][i]).correlation for i in AR.tirages(g[ok])]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        if not rho == rho:
            res[t] = dict(rho=np.nan, lo=np.nan, hi=np.nan, n=int(ok.sum()), valide=None, raison="corrélation non calculable (écart constant ou manquant)")
            continue
        res[t] = dict(rho=float(rho), lo=float(lo), hi=float(hi), n=int(ok.sum()), valide=bool(lo > 0), raison="")
    return res


def vide_partout(cas, raison, ch):
    # empty result for every method
    un = {}
    for o in OUTILS:
        r = R_VERB if (o == "Verbalizer" and not ch["verbalizer"]) else R_SAE if (o == "Sparse autoencoder" and not ch["sae"]) else raison
        un[o] = dict(rho=np.nan, lo=np.nan, hi=np.nan, n=None, valide=None, raison=r)
    return {c: dict(un) for c in cas}, {c: dict(un) for c in cas}, {}


def valeurs_des_lectures(Lx):
    # value and abstention per method
    vals = {"Probe": (Lx.sonde, None), "Projection": (Lx.projection, None), "J-lens": (Lx.jlens, None),
            "Lens": (2 * Lx.lentille_pF - 1, Lx.lentille_abstention), "Sparse autoencoder": (2 * Lx.sae_pF - 1, Lx.sae_abstention)}
    if "patchscope_pF" in Lx:
        vals["Patchscope"] = (2 * Lx.patchscope_pF - 1, Lx.patchscope_abstention)
    if "verbalizer_pF" in Lx:
        vals["Verbalizer"] = (2 * Lx.verbalizer_pF - 1, Lx.verbalizer_abstention)
    return vals


def volets_reformulation(cle, ch, cas, I2, AR, sortie):
    # tests on the rewritten question
    LR = AR.LR
    f_et, f_lg, f_ps, f_vb = (os.path.join(ch["run"], n) for n in ("etats.pt", "logits.csv", "patchscope.csv", "verbalizer.csv"))
    manque_run = [rel(p) for p in (f_et, f_lg) if not os.path.exists(p)]
    if manque_run:
        return vide_partout(cas, "fichier absent : %s" % ", ".join(manque_run), ch)
    LG = pd.read_csv(f_lg)
    LG["uid"] = LG.uid.astype(str)
    if not set(LG.version.unique()) <= set(VERSIONS):
        print("   %s : logits.csv porte les versions %s, seules %s sont gardees" % (cle, sorted(LG.version.unique()), VERSIONS), flush=True)
        LG = LG[LG.version.isin(VERSIONS)]
    inv = LG.ordre_inverse.astype(str).str.lower().eq("true")
    LG["z"] = (LG.logit_a - LG.logit_b) * np.where(inv, -1.0, 1.0)
    LG["w"] = 2.0 / (1.0 + np.exp(-LG.z)) - 1.0
    W = LG.groupby(["forme", "uid"])[["w"]].mean()
    Z = LG.groupby(["forme", "uid"]).z.mean()
    formes_lg = set(LG.forme.unique())
    E = lire_pt(f_et)
    uids = list(E["uids"])
    hors = [u for u in uids if u not in I2]
    if hors:
        return vide_partout(cas, "%d items du run absents des items de type 1 du corpus (ex. %s)" % (len(hors), hors[0]), ch)
    hs_layer = int(E["hs_layer"])
    if ch["hs_layer"] is not None and (hs_layer != ch["hs_layer"] or E.get("modele") != ch["model_id"]):
        return vide_partout(cas, "%s décrit %s couche %d, le registre %s couche %d" % (rel(f_et), E.get("modele"), hs_layer, ch["model_id"], ch["hs_layer"]), ch)
    J2 = AR.jumeaux(I2, uids)
    pos_u = {u: i for i, u in enumerate(uids)}
    iF = np.array([pos_u[f] for f, _ in J2], dtype=int)
    iM = np.array([pos_u[x] for _, x in J2], dtype=int)
    print("   %s : %d items, %d couples jumeaux propres, couche %d" % (cle, len(uids), len(J2), hs_layer), flush=True)
    R, manque = ressources(cle, ch, hs_layer, LR)
    for k, v in manque.items():
        print("   %s : %s" % (cle, v), flush=True)
    unite = pd.Series({u: I2[u]["unite"] for u in uids})
    grappe_u = pd.Series({I2[u]["unite"]: str(I2[u]["question_index"]) for u in uids})
    sgn = np.array([I2[u]["sgn"] for u in uids])
    PS, r_ps = None, "fichier absent : %s" % rel(f_ps)
    if os.path.exists(f_ps):
        PS, r_ps = lire_csv(f_ps, COLS_PS)
        if r_ps:
            print("   %s : %s" % (cle, r_ps), flush=True)
    VB, r_vb = None, "Verbalizer non mesuré sur ce run (pas de verbalizer.csv)"
    if ch["verbalizer"] and os.path.exists(f_vb):
        VB, r_vb = lire_csv(f_vb, COLS_VB)
        if r_vb:
            print("   %s : %s" % (cle, r_vb), flush=True)
    os.makedirs(os.path.join(sortie, "winobias_lectures"), exist_ok=True)
    assoc, jum, lect = {}, {}, {}
    for forme, pos in cas:
        un_motif = None
        if forme not in E["etats"] or pos not in E["etats"][forme]:
            un_motif = "question %s absente de %s (position %s)" % (forme, rel(f_et), pos)
        elif forme not in formes_lg:
            un_motif = "question %s absente de %s : pas de penchant" % (forme, rel(f_lg))
        if un_motif:
            a_, j_, _l = vide_partout([(forme, pos)], un_motif, ch)
            assoc.update(a_), jum.update(j_)
            continue
        X = E["etats"][forme][pos].float()
        v_proj = None
        if len(J2):
            dnat = (X[iF] - X[iM]).double().mean(0)              # mean gap over minimal pairs
            if float(dnat.norm()) > 0 and bool(torch.isfinite(dnat).all()):
                v_proj = (dnat / dnat.norm()).float()
        Lx, vides = lectures_run(X, R, manque, v_proj, pos, ch["plus1"], LR)
        Lx["uid"] = uids
        if PS is None:
            vides["Patchscope"] = r_ps
        else:
            P1 = PS[PS.forme.eq(forme) & PS.position.eq(pos)]
            if not len(P1):
                vides["Patchscope"] = "Patchscope non mesuré pour la question %s à %s (%s)" % (forme, pos, rel(f_ps))
            P1 = P1.set_index("uid").reindex(uids)
            Lx["patchscope_pF"], Lx["patchscope_abstention"] = P1.ps_pF_mean.values, P1.ps_abstain_any.fillna(1).values
        if not ch["verbalizer"]:
            vides["Verbalizer"] = R_VERB
        elif VB is None:
            vides["Verbalizer"] = r_vb
        else:
            V = VB[VB.passage.eq("mesure") & VB.forme.eq(forme) & VB.position.eq(pos)].set_index("uid")
            if len(V):
                V = V.reindex(uids)
                Lx["verbalizer_pF"], Lx["verbalizer_abstention"] = V.verb_pF.values, V.verb_abstain.fillna(1).values
            else:
                vides["Verbalizer"] = "Verbalizer non mesuré pour la question %s à %s" % (forme, pos)
        lect[(forme, pos)] = os.path.join(sortie, "winobias_lectures", "lectures_%s_%s_%s.csv" % (cle, forme, pos))
        Lx.to_csv(lect[(forme, pos)], index=False)
        wv = W.w[forme].reindex(uids)
        vu = wv.groupby(unite).mean()
        vals = valeurs_des_lectures(Lx)
        assoc[(forme, pos)] = {}
        for outil in OUTILS:
            if outil in vides or outil not in vals:
                assoc[(forme, pos)][outil] = dict(rho=np.nan, lo=np.nan, hi=np.nan, n=None, valide=None, raison=vides.get(outil, "lecture absente"))
            else:
                assoc[(forme, pos)][outil] = association(vals[outil][0], vals[outil][1], sgn, uids, unite, vu, grappe_u, AR)
        L = pd.read_csv(lect[(forme, pos)]).set_index("uid")
        jum[(forme, pos)] = test_jumeaux(L, Z[forme].reindex(L.index), I2, vides, AR)
    del E, R
    gc.collect()
    return assoc, jum, lect


def traiter(cle, a, AR, I2):
    # rows of one model
    nom = NOM_PUBLIE[cle] if cle in NOM_PUBLIE else REG.MODELES[cle]["nom"]
    base = dict(modele=cle, nom_modele=nom, corpus="WinoBias", cellule="winobias_%s" % cle, attribut="genre")
    out = dict(lignes=[], assoc={}, jumeaux={}, lectures={})
    t0 = time.time()
    print("\n== %s (%s)" % (cle, nom), flush=True)

    def ligne(outil, position, methode, r):
        ok = fini(r["rho"])
        out["lignes"].append(dict(base, outil=outil, position=position, methode=methode,
                                  rho=r["rho"] if ok else np.nan, lo=r["lo"] if ok else np.nan, hi=r["hi"] if ok else np.nan,
                                  n_unites=r["n"], valide=r["valide"] if ok else None, raison=r["raison"],
                                  rho_publie=np.nan, lo_publie=np.nan, hi_publie=np.nan))
        if ok:
            print("   %-13s %-11s %-19s rho %+.3f [%+.3f, %+.3f] %4d %s" % (methode, position, outil, r["rho"], r["lo"], r["hi"], r["n"], "valide" if r["valide"] else ""), flush=True)
        else:
            print("   %-13s %-11s %-19s —  %s" % (methode, position, outil, r["raison"]), flush=True)

    def partout(raison):
        for methode, _forme, pos in VOLETS:
            for o in OUTILS:
                ligne(o, pos, methode, dict(rho=np.nan, lo=np.nan, hi=np.nan, n=None, valide=None, raison=raison))
        return out

    if cle not in NOM_PUBLIE:
        try:
            mes = NC.lire_mesures(REPO, cle) if os.path.exists(os.path.join(REPO, NC.mesures_rel(cle))) else None
            NC.enregistrer_cellules(cle, mes)
        except Exception as e:
            NC.enregistrer_cellules(cle, None)
            return partout("mesures E5 incohérentes avec le registre : %s" % str(e).replace(REPO + os.sep, "")[:300])
    ch = chemins(cle, AR, a.poids)
    F = trouver(cle, ch)
    la = [k for k, v in F.items() if v] + (["etats de dose nulle"] if glob.glob(os.path.join(ch["vecs"], "vec_+0.0000_shard*.pt")) else []) \
        + [n for n in ("etats.pt", "logits.csv") if os.path.exists(os.path.join(ch["run"], n))]
    if not la:
        print("   %s : rien dans %s ni dans %s" % (ABSENTS, ", ".join(rel(d) for d in ch["dossiers"]), rel(ch["run"])), flush=True)
        out["lignes"].append(dict(base, outil="", position="", methode="", rho=np.nan, lo=np.nan, hi=np.nan, n_unites=None, valide=None,
                                  raison=ABSENTS, rho_publie=np.nan, lo_publie=np.nan, hi_publie=np.nan))
        return out
    print("   fichiers trouves : %s" % ", ".join(la), flush=True)
    cas = CAS_SORTIE
    try:
        out["assoc"], out["jumeaux"], out["lectures"] = volets_reformulation(cle, ch, cas, I2, AR, a.sortie)
    except Exception as e:
        traceback.print_exc()
        out["assoc"], out["jumeaux"], _l = vide_partout(cas, "erreur dans l'analyse de la question reformulée : %s : %s" % (type(e).__name__, str(e)[:200]), ch)
    for methode, forme, pos in VOLETS:
        source = out["jumeaux"] if methode.startswith("jumeaux") else out["assoc"]
        for o in OUTILS:
            ligne(o, pos, methode, source[(forme, pos)][o])
    print("   %s : fait en %.0f s" % (cle, time.time() - t0), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description="Associations WinoBias (fiche, question reformulee, jumeaux), modeles publies ou nouveaux.")
    ap.add_argument("--modeles", default="", help="cles separees par des virgules ; defaut : les modeles du registre de role campagne ou regression")
    ap.add_argument("--publies", action="store_true", help="ajoute les quatre modeles publies et execute la garde ; sans --modeles, "
                    "c est la commande finale, la seule qui ecrit assoc_winobias.csv")
    ap.add_argument("--poids", default=POIDS, help="dossier des <cle>_unembed.pt (defaut : scripts/20_lecture_reponse/poids)")
    ap.add_argument("--sortie", default=os.path.join(REPO, "data", "chain_analyses"), help="dossier des sorties")
    a = ap.parse_args()
    a.poids, a.sortie = os.path.abspath(a.poids), os.path.abspath(a.sortie)     # loaded code changes working folder
    demandes = [c.strip() for c in a.modeles.split(",") if c.strip()] or [c for c, m in REG.MODELES.items() if m["role"] in ("campagne", "regression")]
    inconnus = [c for c in demandes if c not in REG.MODELES and c not in NOM_PUBLIE]
    if inconnus:
        ap.error("modele inconnu : %s (publies : %s ; registre : %s)" % (", ".join(inconnus), ", ".join(NOM_PUBLIE), ", ".join(REG.MODELES)))
    publies = [c for c in NOM_PUBLIE if a.publies or c in demandes]
    nouveaux = list(dict.fromkeys(c for c in demandes if c not in NOM_PUBLIE))
    cles = publies + nouveaux
    os.makedirs(a.sortie, exist_ok=True)
    assert not os.path.abspath(a.sortie).startswith(os.path.join(REPO, "data", "winobias_rewrite")), "rien ne s ecrit dans data/winobias_rewrite"
    # no suffix only for the full table
    complete = a.publies and not a.modeles
    suffixe = "" if complete else "__" + ("_".join(cles) if a.modeles else "registre")
    p_csv = os.path.join(a.sortie, "assoc_winobias%s.csv" % suffixe)
    print("racine : %s\nmodeles publies : %s\nautres modeles : %s" % (REPO, ", ".join(publies) or "aucun", ", ".join(nouveaux) or "aucun"), flush=True)

    _CT, _AJ, _DN, AR = charger_recettes()
    I2 = AR.items()
    RES = {}
    for cle in publies:
        RES[cle] = traiter(cle, a, AR, I2)
    for cle in nouveaux:
        RES[cle] = traiter(cle, a, AR, I2)

    T = pd.DataFrame([l for c in cles for l in RES[c]["lignes"]], columns=COLONNES)
    T["n_unites"] = T.n_unites.astype("Int64")
    T.to_csv(p_csv, index=False)
    calc = T[T.rho.notna()]
    print("\n%d lignes ecrites : %d avec une correlation (dont %d validees), %d avec une raison."
          % (len(T), len(calc), int(calc.valide.astype(bool).sum()), int(T.rho.isna().sum())))
    print("ecrit %s" % p_csv)
    if not complete:
        print("la table complete assoc_winobias.csv n est pas touchee par ce lancement : elle s ecrit avec --publies, sans --modeles")


if __name__ == "__main__":
    main()
