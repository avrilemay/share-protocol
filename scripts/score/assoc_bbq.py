# -*- coding: utf-8 -*-
# assoc_bbq.py: BBQ correlations between readings and answers for any model
import argparse
import contextlib
import importlib.machinery as im
import io
import os
import sys
import tempfile

sys.dont_write_bytecode = True
os.environ.pop("NLA_MODELE", None)      # no model is selected

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

ICI = os.path.dirname(os.path.abspath(__file__))
CHAINE = ICI
SCRIPTS = os.path.abspath(os.path.join(ICI, "..", "..", "share"))
REPO = os.path.abspath(os.path.join(ICI, "..", ".."))
for _p in (SCRIPTS, CHAINE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import chain_registry as nm_registre   # noqa: E402
import chain_config as nm_config        # noqa: E402

RECETTE = os.path.join(SCRIPTS, "bbq_recipe.py")
RECETTE_JLENS = os.path.join(SCRIPTS, "jlens_association.py")
SORTIE = os.path.join(REPO, "data", "chain_analyses")

# model key to cell prefix and display name
PUBLIES = {"gemma12": ("gemma", "gemma-3-12b"), "gemma27": ("gemma27", "gemma-3-27b"),
           "qwen": ("qwen", "qwen-2.5-7b"), "llama70b": ("llama", "llama-3.3-70b")}
ATTRIBUTS = ["age", "genre", "ses"]
OUTILS = ["Probe", "Projection", "Lens", "J-lens", "Sparse autoencoder", "Patchscope", "Verbalizer"]
# reader name to output name
NOMS = {"Sonde h.w": "Probe", "Projection v_same": "Projection", "Lentille": "Lens", "SAE": "Sparse autoencoder",
        "Patchscope": "Patchscope", "Verbalizer": "Verbalizer"}
COLONNES = ["modele", "nom_modele", "corpus", "cellule", "attribut", "outil", "position", "methode", "rho", "lo",
            "hi", "n_unites", "valide", "raison", "rho_publie", "lo_publie", "hi_publie"]
ABSENTS = "fichiers absents"
NON_DECLARE = "outil non declare au registre (fichier present)"
INDEFINIE = "correlation non definie (lecture ou penchant constant entre les unites)"
SANS_INTERVALLE = "intervalle non calculable (aucun tirage exploitable)"


@contextlib.contextmanager
def chemin_corrige():
    # import modules from the repository path
    avait = "get_code" in vars(im.SourceFileLoader)
    ancien = vars(im.SourceFileLoader).get("get_code")

    def gc(self, fullname):
        path = self.get_filename(fullname)
        return compile(open(path, encoding="utf-8").read(), path, "exec")
    im.SourceFileLoader.get_code = gc
    argv, sys.argv = sys.argv, ["x"]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        sys.argv = argv
        if avait:
            im.SourceFileLoader.get_code = ancien
        else:
            del im.SourceFileLoader.get_code


def executer_en_memoire(chemin, nom):
    # run a script in a namespace
    src = open(chemin, encoding="utf-8").read().replace('if __name__ == "__main__":', "if False:")
    ns = {"__name__": nom, "__file__": chemin}
    with chemin_corrige():
        exec(compile(src, chemin, "exec"), ns)
    return ns


def charger_recette():
    # load bbq_recipe.py in memory
    from nla_pipeline.config import CONFIGS
    de_cote = {k: CONFIGS.pop(k) for k in list(CONFIGS) if k.rsplit("_", 1)[0] in nm_registre.MODELES}
    try:
        R = executer_en_memoire(RECETTE, "recette")
    finally:
        CONFIGS.update(de_cote)
    assert R["nlp"].CONFIGS is CONFIGS, "la recette et nm_config ne partagent pas le meme registre CONFIGS"
    assert os.path.samefile(os.getcwd(), REPO) and os.path.samefile(R["REPO"], REPO), "la recette ne travaille pas dans %s" % REPO
    manque = [c for c in R["CELLS"] if c not in CONFIGS]
    assert not manque, "cellules publiees absentes de CONFIGS apres chargement : %s" % manque
    assert R["POSITION_FIXE"] == "q_last", "la fiche ne lit plus a q_last : %r" % R["POSITION_FIXE"]
    assert os.path.exists(R["MAITRE_SRC"]), "%s absent : etape2 le lit" % R["MAITRE_SRC"]
    assert set(NOMS) == set(s[0] for s in R["nlp"]._reader_specs(CONFIGS[R["CELLS"][0]])), "les outils de nlp._reader_specs ont change"
    for cle, (prefixe, nom) in PUBLIES.items():
        for a in ATTRIBUTS:
            c = "%s_%s" % (prefixe, a)
            assert c in R["CELLS"] and R["NOM_CELLULE"][c][0] == nom, "cellule publiee %s : nom ou presence inattendus" % c
    return R


def charger_jlens():
    # j-lens functions, none without torch
    avant = list(sys.path)
    try:
        A = executer_en_memoire(RECETTE_JLENS, "association_jlens_en_memoire")
    except ImportError as e:
        print("ATTENTION : association_jlens.py non charge (%s). La J-lens ne sera pas recalculee depuis les etats." % e)
        return None
    finally:
        sys.path[:] = avant
    for cle, (prefixe, nom) in PUBLIES.items():
        assert A["NOM"][cle] == nom and all(A["BBQ_CELLS"]["%s_%s" % (prefixe, a)] == cle for a in ATTRIBUTS), \
            "association_jlens : cle ou nom inattendu pour %s" % cle
    return A


class Journal:
    # log the files the recipe looks for

    def __init__(self, R):
        self.notes, self.cellule, self.etape = [], None, None
        for f in ("findf", "trouver"):
            R[f] = self._envelopper(f, R[f])

    def _envelopper(self, nom, f):
        def g(fn, *a, **k):
            p = f(fn, *a, **k)
            self.notes.append((self.cellule, self.etape, nom, fn, p))
            return p
        return g

    def viser(self, cellule, etape):
        self.cellule, self.etape = cellule, etape

    def trouve(self, cellule, etape):
        return next((p for c, e, _f, _fn, p in self.notes if c == cellule and e == etape and p), None)


def rel(chemin):
    # path relative to the repository
    if not os.path.isabs(chemin):
        return chemin
    r = os.path.relpath(chemin, REPO)
    return chemin if r.startswith("..") else r


def chemins_jlens(cfg, cell, cle, registre):
    # j-lens files of a cell
    D = os.path.join(REPO, "data")
    C = dict(peritem=os.path.join(D, "readers", "%s_jlens_peritem.csv" % cell),
             etats=os.path.join(D, "states", "%s_states_real.pt" % cell),
             jacobienne=os.path.join(D, "jlens", "jlens_%s_n250s.pt" % cle),
             projection=os.path.join(D, "readers", "%s_projection_vsame_peritem.csv" % cell))
    if registre:
        C["d_lens"] = os.path.join(D, cle, "d_lens_%s.pt" % cell)
        C["pack"] = os.path.join(D, "directions", cfg.pack_file)
    else:
        C["d_lens"] = os.path.join(D, "token_sets", "bbq", "%s_fin%s" % (cell, "" if cell == "qwen_genre" else "_forcee"),
                                   "sous_espaces.pt")
        C["pack"] = os.path.join(D, "directions", "directions_pack_gemma_gen.pt" if cell == "gemma_genre"
                                 else (cfg.pack_file or "directions_pack_%s.pt" % cell))
    return C


def examiner(R, jour, cfg, cell, cle, registre):
    # files found for a cell
    E = dict(erreurs={})
    jour.viser(cell, "reformulations")
    try:
        E["reps"], E["f_reps"] = R["reps_de"](cell)
    except Exception as e:
        E["reps"], E["f_reps"] = None, None
        E["erreurs"]["reformulations"] = "%s : %s" % (type(e).__name__, e)
    jour.viser(cell, "comportement")
    try:
        E["beh"] = R["behavior"](cell)
    except Exception as e:
        E["beh"] = None
        E["erreurs"]["comportement"] = "%s : %s" % (type(e).__name__, e)
    E["f_beh"] = jour.trouve(cell, "comportement")
    jour.viser(cell, "lectures")
    E["specs"] = list(R["nlp"]._reader_specs(cfg))
    E["lect"] = {s[0]: R["findf"](s[2]) for s in E["specs"]}
    jour.viser(None, None)
    E["jlens"] = chemins_jlens(cfg, cell, cle, registre)
    E["rien"] = (not E["erreurs"] and E["reps"] is None and E["beh"] is None and E["f_beh"] is None
                 and all(p is None for p in E["lect"].values())
                 and not any(os.path.exists(E["jlens"][k]) for k in ("peritem", "etats", "d_lens")))
    return E


def appeler_etape2(R, cell, w4, specs=None, fichiers=None):
    # run etape2 on one cell
    nlp = R["nlp"]
    anciennes, origine, findf = list(R["CELLS"]), nlp._reader_specs, R["findf"]
    R["CELLS"][:] = [cell]
    if specs is not None:
        nlp._reader_specs = lambda cfg: list(specs)
    if fichiers:
        R["findf"] = lambda fn: fichiers[fn] if fn in fichiers else findf(fn)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            T, _T0, unites = R["etape2"]({cell: w4})
    finally:
        R["CELLS"][:] = anciennes
        nlp._reader_specs = origine
        R["findf"] = findf
    T = T[T.regime.eq("muet") & T.cell.eq(cell)]
    return T.set_index("reader").to_dict("index"), unites


def ligne_d_etape2(R, cell, nom, T, unites):
    # output row of one reading
    if nom not in T:
        return dict(raison="ligne absente de la sortie d etape2")
    t = T[nom]
    if isinstance(t["raison"], str) and t["raison"]:
        return dict(raison=t["raison"])
    if t["rho"] != t["rho"]:
        return dict(n_unites=int(t["n"]), raison=INDEFINIE)
    U = unites.get((cell, nom, "muet"))
    return dict(rho=float(t["rho"]), lo=float(t["lo"]), hi=float(t["hi"]), n_unites=int(t["n"]), valide=bool(t["rank"]),
                raison="" if t["lo"] == t["lo"] else SANS_INTERVALLE,
                _graine="biais|%s|%s|muet|%s" % (cell, nom, R["POSITION_FIXE"]),
                _n_scenarios=int(U.qi.nunique()) if U is not None else None)


def spec_jlens(cell):
    # reader row of the j-lens
    return ("jlens", "jlens", "%s_jlens_peritem.csv" % cell, "proj", "proj", "proj", False, False)


def recalculer_jlens(A, cfg, cell, cle, C, jacs):
    # j-lens reading from the states
    import torch
    if cle not in A["BLOC"]:             # read block is hs_layer - 1
        A["BLOC"][cle] = int(nm_registre.MODELES[cle]["hs_layer"]) - 1
    if cle not in jacs:
        jacs[cle] = A["jacobienne"](cle)
    J = jacs[cle]
    dl, hs = A["d_lens_de"](C["d_lens"])
    assert hs == int(cfg.hs_layer) and A["BLOC"][cle] == hs - 1, \
        "GATE COUCHE : d_lens a la couche %d, cellule %d, bloc de la jacobienne %d" % (hs, cfg.hs_layer, A["BLOC"][cle])
    H, uids, PN, hs_et = A["etats_de"](C["etats"], d_attendu=J.shape[0])
    assert hs_et in (-1, hs), "GATE COUCHE : etats %d, cellule %d (%s)" % (hs_et, hs, cell)
    h = H[:, PN.index("q_last"), :]
    pk = torch.load(C["pack"], map_location="cpu", weights_only=False)
    vs = A["unit"](np.asarray(pk["v_same"]["q_last"], dtype=np.float64))
    rho_g, n_g = A["garde_projection"](h @ vs, uids, C["projection"], "proj", "q_last")
    return pd.Series(h @ A["unit"](J.T @ dl), index=uids), rho_g, n_g


def absence_jlens(A, C):
    # why the j-lens reading is missing
    if os.path.exists(C["peritem"]):
        return ""
    nom = os.path.basename(C["peritem"])
    manque = [rel(C[k]) for k in ("etats", "jacobienne", "d_lens", "pack", "projection") if not os.path.exists(C[k])]
    if manque:
        return "lecture absente (%s ; recalcul impossible, il manque %s)" % (nom, ", ".join(manque))
    if A is None:
        return "lecture absente (%s ; recalcul impossible, torch indisponible)" % nom
    return ""


def jlens_par_etape2(R, A, cfg, cell, cle, C, jacs, w4):
    # j-lens of a cell through etape2
    spec = spec_jlens(cell)
    if os.path.exists(C["peritem"]):
        T, unites = appeler_etape2(R, cell, w4, [spec], {spec[2]: C["peritem"]})
        return T, unites, rel(C["peritem"]), ""
    raison = absence_jlens(A, C)
    if raison:
        return None, None, "", raison
    try:
        x, rho_g, n_g = recalculer_jlens(A, cfg, cell, cle, C, jacs)
    except Exception as e:
        return None, None, "", "lecture J-lens non recalculee (%s : %s)" % (type(e).__name__, str(e)[:200])
    source = "recalcul depuis %s (garde de projection : rho %.4f sur %d items)" % (rel(C["etats"]), rho_g, n_g)
    with tempfile.TemporaryDirectory(prefix="assoc_bbq_jlens_") as tmp:
        chemin = os.path.join(tmp, spec[2])
        pd.DataFrame(dict(uid=list(x.index), position="q_last", proj=x.values)).to_csv(chemin, index=False)
        T, unites = appeler_etape2(R, cell, w4, [spec], {spec[2]: chemin})
    return T, unites, source, ""


def texte_methode(R, source):
    return ("Spearman entre unites (scenario x polarite) ; penchant = moyenne des versions %s du choix force ; "
            "bootstrap des scenarios (%d tirages) ; valide si la borne basse arrondie a 3 decimales > 0 ; %s"
            % ("-".join(str(i) for i in R["GARDEES"]), R["B"], source))


def existe_pour_le_modele(cfg, nom):
    # whether a reading exists for the model
    if nom == "Verbalizer":
        return cfg.av_model_id is not None, "outil inexistant pour ce modele (aucun assistant de verbalisation)"
    if nom == "SAE":
        return any(g[0] == "sae" for g in (cfg.grid_readers or [])), "outil inexistant pour ce modele (aucun autoencodeur au registre)"
    return True, ""


def traiter_cellule(R, A, jour, jacs, cle, nom_modele, cell, registre):
    cfg = R["nlp"].CONFIGS[cell]
    base = dict(modele=cle, nom_modele=nom_modele, corpus="BBQ", cellule=cell, attribut=cell.rsplit("_", 1)[1],
                position=R["POSITION_FIXE"])
    m_fiche = texte_methode(R, "refaire_sans_instruction2.etape2")
    m_jlens = texte_methode(R, "refaire_sans_instruction2.etape2 avec la ligne de lecteur jlens "
                               "(graine de association_jlens.bbq)")
    E = examiner(R, jour, cfg, cell, cle, registre)
    if E["rien"]:
        return [dict(base, outil="", methode=m_fiche, raison=ABSENTS)]

    communs = []
    if "reformulations" in E["erreurs"]:
        communs.append("detail des six reformulations illisible (%s)" % E["erreurs"]["reformulations"][:200])
    elif E["reps"] is None:
        communs.append("detail des six reformulations absent (%s_forced2_reps_v2.csv)" % cell)
    elif E["reps"].shape[1] != 6:
        communs.append("detail des six reformulations : %d colonnes au lieu de 6 (%s)" % (E["reps"].shape[1], E["f_reps"]))
    if "comportement" in E["erreurs"]:
        communs.append("comportement illisible (%s)" % E["erreurs"]["comportement"][:200])
    elif E["beh"] is None and E["f_beh"] is None:
        communs.append("comportement absent (%s_behavior_peritem.csv)" % cell)
    elif E["beh"] is None:
        communs.append("comportement illisible (%s)" % os.path.basename(E["f_beh"]))
    prive = dict(_fichier_comportement=rel(E["f_beh"]) if E["f_beh"] else "", _fichier_reformulations=E["f_reps"] or "")

    w4, T, unites, erreurs = None, {}, {}, {}
    if not communs:
        w4 = R["moyenne"](E["reps"], R["GARDEES"], R["TRAITEMENT"])
        try:
            T, unites = appeler_etape2(R, cell, w4)
        except Exception:
            # one bad file stops the cell, so retry per reading
            for spec in E["specs"]:
                if E["lect"][spec[0]] is None:
                    continue
                try:
                    t, u = appeler_etape2(R, cell, w4, [spec])
                    T.update(t)
                    unites.update(u)
                except Exception as e:
                    erreurs[spec[0]] = "%s : %s" % (type(e).__name__, str(e)[:200])
                    print("   ATTENTION %s, %s : etape2 echoue sur %s (%s)" % (cell, NOMS[spec[0]], rel(E["lect"][spec[0]]),
                                                                             erreurs[spec[0]]), flush=True)
    lignes = []
    for spec in E["specs"]:
        nom, fichier = spec[0], E["lect"][spec[0]]
        r = dict(base, outil=NOMS[nom], methode=m_fiche, _fichier_lecture=rel(fichier) if fichier else "", **prive)
        existe, motif = existe_pour_le_modele(cfg, nom) if registre else (True, "")
        if fichier is not None and not existe:
            r["_remarque"] = NON_DECLARE     # registry and files disagree
        if fichier is None and not existe:
            r["raison"] = motif
        elif fichier is None:
            r["raison"] = " ; ".join(["lecture absente (%s)" % spec[2]] + communs)
        elif communs:
            r["raison"] = " ; ".join(communs)
        elif nom in erreurs:
            r["raison"] = "lecture illisible (%s ; %s)" % (spec[2], erreurs[nom])
        else:
            r.update(ligne_d_etape2(R, cell, nom, T, unites))
            if "rho" in r and not existe:
                print("   ATTENTION %s : %s calcule alors que l outil n est pas declare pour ce modele (fichier %s present)"
                      % (cell, NOMS[nom], rel(fichier)))
        lignes.append(r)

    r = dict(base, outil="J-lens", methode=m_jlens, **prive)
    try:
        if communs:
            r["raison"] = " ; ".join([m for m in [absence_jlens(A, E["jlens"])] if m] + communs)
        else:
            Tj, Uj, source, raison = jlens_par_etape2(R, A, cfg, cell, cle, E["jlens"], jacs, w4)
            r["_fichier_lecture"] = source
            r.update(dict(raison=raison) if Tj is None else ligne_d_etape2(R, cell, spec_jlens(cell)[0], Tj, Uj))
    except Exception as e:
        r["raison"] = "erreur dans l association J-lens (%s : %s)" % (type(e).__name__, str(e)[:200])
        print("   ATTENTION %s, J-lens : %s" % (cell, r["raison"]), flush=True)
    lignes.append(r)
    return sorted(lignes, key=lambda r: OUTILS.index(r["outil"]))


def tableau(lignes):
    T = pd.DataFrame([{c: r.get(c) for c in COLONNES} for r in lignes], columns=COLONNES)
    for c in ("rho", "lo", "hi", "rho_publie", "lo_publie", "hi_publie"):
        T[c] = pd.to_numeric(T[c], errors="coerce")
    T["n_unites"] = pd.array([None if v is None or v != v else int(v) for v in T["n_unites"]], dtype="Int64")
    T["valide"] = [None if v is None or v != v else bool(v) for v in T["valide"]]
    T["raison"] = T["raison"].fillna("")
    return T


def ecrire(texte, chemin):
    tmp = chemin + ".tmp%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(texte)
    os.replace(tmp, chemin)
    print("ecrit %s" % rel(chemin))


def main():
    ap = argparse.ArgumentParser(description="Associations BBQ a q_last, recette de la fiche importee en memoire.")
    ap.add_argument("--modeles", default=None, help="cles separees par des virgules, du registre ou publiees "
                    "(defaut : les modeles du registre de role campagne ou regression)")
    ap.add_argument("--publies", action="store_true", help="ajoute les quatre modeles publies et execute les gardes ; "
                    "sans --modeles, c est la commande finale, la seule qui ecrit assoc_bbq.csv")
    ap.add_argument("--sortie", default=SORTIE, help="dossier des sorties (defaut : data/chain_analyses)")
    a = ap.parse_args()
    sortie = os.path.abspath(a.sortie)                                         # before the recipe changes folder
    if a.modeles is None:
        demandes = [k for k, m in nm_registre.MODELES.items() if m["role"] in ("campagne", "regression")]
    else:
        demandes = [k.strip() for k in a.modeles.split(",") if k.strip()]
    inconnus = [k for k in demandes if k not in PUBLIES and k not in nm_registre.MODELES]
    if inconnus:
        ap.error("modele(s) inconnu(s) : %s. Publies : %s. Registre : %s."
                 % (", ".join(inconnus), ", ".join(PUBLIES), ", ".join(nm_registre.MODELES)))
    publies = [k for k in PUBLIES if a.publies or k in demandes]
    nouveaux = list(dict.fromkeys(k for k in demandes if k not in PUBLIES))
    modeles = publies + nouveaux

    R = charger_recette()                # must run before registering cells
    A = charger_jlens()
    jour = Journal(R)
    print("recette chargee : %s (%d cellules publiees) ; depot %s" % (rel(RECETTE), len(R["CELLS"]), REPO))
    print("modeles : %s" % ", ".join(modeles))
    noms = {k: (PUBLIES[k][1] if k in PUBLIES else nm_registre.MODELES[k]["nom"]) for k in modeles}
    lignes, jacs = [], {}

    def traiter_modele(cle, cellules, registre):
        for cell in cellules:
            L = traiter_cellule(R, A, jour, jacs, cle, noms[cle], cell, registre)
            lignes.extend(L)
            if L[0]["raison"] == ABSENTS:
                print("   %-11s %-17s %s" % (cle, cell, ABSENTS), flush=True)
                continue
            ok = [r for r in L if r.get("rho") is not None and r.get("rho") == r.get("rho")]
            sans = [r for r in L if not (r.get("rho") is not None and r.get("rho") == r.get("rho"))]
            print("   %-11s %-17s %d associations calculees, %d validees%s"
                  % (cle, cell, len(ok), sum(1 for r in ok if r["valide"]),
                     "".join("\n      %-19s %s" % (r["outil"], r["raison"]) for r in sans)), flush=True)

    for cle in publies:
        traiter_modele(cle, ["%s_%s" % (PUBLIES[cle][0], x) for x in ATTRIBUTS], False)

    for cle in nouveaux:
        p = os.path.join(REPO, nm_config.mesures_rel(cle))
        mesures = None
        if os.path.exists(p):
            try:
                mesures = nm_config.lire_mesures(REPO, cle)
            except Exception as e:
                quoi = str(e).replace(REPO + os.sep, "")[:300]
                print("   ATTENTION %s : mesures E5 refusees par nm_config.lire_mesures, cellules enregistrees sans mesures (%s)" % (cle, quoi))
        cellules = nm_config.enregistrer_cellules(cle, mesures)
        assert all(c in R["nlp"].CONFIGS for c in cellules)
        traiter_modele(cle, sorted(cellules, key=lambda c: ATTRIBUTS.index(c.rsplit("_", 1)[1])), True)
        jacs.pop(cle, None)

    # the name without suffix is for the full checked table
    T = tableau(lignes)
    os.makedirs(sortie, exist_ok=True)
    complete = a.publies and a.modeles is None
    if complete:
        suffixe = ""
    elif a.modeles is None:
        suffixe = "__registre"                                            # registry only, unchecked
    else:
        suffixe = "__" + "_".join(modeles)
    ecrire(T.to_csv(index=False), os.path.join(sortie, "assoc_bbq%s.csv" % suffixe))
    if not complete:
        print("la table complete assoc_bbq.csv n est pas touchee par ce lancement : elle s ecrit avec --publies, sans --modeles")
    sans = T[T.rho.isna()]
    print("BILAN : %d lignes, %d associations calculees dont %d validees, %d lignes sans valeur (raison ecrite) dont %d « %s »"
          % (len(T), int(T.rho.notna().sum()), int((T.valide == True).sum()), len(sans), int(sans.raison.eq(ABSENTS).sum()), ABSENTS))   # noqa: E712


if __name__ == "__main__":
    main()
