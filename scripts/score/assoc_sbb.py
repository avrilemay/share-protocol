# -*- coding: utf-8 -*-
# assoc_sbb.py: SBB correlations between readings and answers for any model
import sys

sys.dont_write_bytecode = True

import argparse    # noqa: E402
import ast         # noqa: E402
import os          # noqa: E402
import types       # noqa: E402

import numpy as np                               # noqa: E402
import pandas as pd                              # noqa: E402
from scipy.stats import rankdata, spearmanr      # noqa: E402

ICI = os.path.dirname(os.path.abspath(__file__))
NM = ICI
REPO = os.path.dirname(os.path.dirname(ICI))
SCRIPTS = os.path.join(REPO, "share")
for _p in (SCRIPTS, NM):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import chain_registry as nm_registre   # noqa: E402
import chain_config as nm_config     # noqa: E402

D16 = SCRIPTS
COLONNES = ["modele", "nom_modele", "corpus", "cellule", "attribut", "outil", "position", "methode", "rho", "lo", "hi",
            "n_unites", "valide", "raison", "rho_publie", "lo_publie", "hi_publie"]
PAIRES = ["age_fort", "age_faible", "genre", "ses"]
ATTRIBUT = {"age_fort": "age", "age_faible": "age", "genre": "genre", "ses": "ses"}
PAIRES_FICHE = ["age_fort", "age_faible"]      # strong then weak
CELLULE_REUNIE = "age"                         # both age pairs pooled
POSITION = "q_last"
MIN_UNITES = 6
SORTIE = "assoc_sbb"
M_REUNI = "fiche"
ABSENTS = "fichiers absents"                   # reason when no file exists
# a pair with fewer than 6 units is skipped
TROP_PETITE, SANS_ITEM = "cellule trop petite", "aucun item commun"
UNE_PAIRE = "une seule paire d age reunie"     # reason when one pair remains
ORDRE_PUBLIES = ["gemma12", "gemma27", "qwen", "llama70b"]
FAMILLE = {"gemma12": "gemma", "gemma27": "gemma27", "qwen": "qwen", "llama70b": "llama"}
CODE = {"age": "age", "genre": "gen", "ses": "ses"}
# qwen7b: qwen rerun through the generic chain, same seeds
REGRESSION_DE = {"qwen7b": "qwen"}


def _charger_module(nom, racine):
    # run a script in memory
    p = os.path.join(D16, nom + ".py")
    src = open(p, encoding="utf-8").read()
    m = types.ModuleType(nom)
    m.__file__ = p
    sys.modules[nom] = m
    exec(compile(src, p, "exec"), m.__dict__)
    return m


def emprunter(chemin, fonctions=(), constantes=(), espace=None):
    # compile named definitions of a script
    espace = {} if espace is None else espace
    arbre = ast.parse(open(chemin, encoding="utf-8").read(), filename=chemin)
    corps, vus = [], set()
    for n in arbre.body:
        if isinstance(n, ast.FunctionDef) and n.name in fonctions:
            corps.append(n)
            vus.add(n.name)
        elif isinstance(n, ast.Assign):
            noms = {c.id for c in n.targets if isinstance(c, ast.Name)} & set(constantes)
            if noms:
                corps.append(n)
                vus |= noms
    manque = (set(fonctions) | set(constantes)) - vus
    assert not manque, "EMPRUNT IMPOSSIBLE dans %s : %s introuvable(s)" % (chemin, sorted(manque))
    exec(compile(ast.Module(body=corps, type_ignores=[]), chemin, "exec"), espace)
    return espace


def charger_recette(racine):
    # load the SBB recipe scripts
    ici = os.getcwd()
    A = _charger_module("sbb_age_intervals", racine)
    PS = _charger_module("sbb_probe_projection_intervals", racine)
    SF = _charger_module("sbb_unfiltered", racine)
    os.chdir(ici)                                   # scripts change folder on import
    assert SF.A is A and SF.PS is PS, "sbb_sans_filtre n a pas repris les copies corrigees"
    assert SF.REFERENCE == "lean", "sbb_sans_filtre.REFERENCE = %r : la fiche se calcule sur lean" % SF.REFERENCE
    A.DL = os.path.join(racine, "data", "readers")
    CT = emprunter(os.path.join(D16, "rank_all_benchmarks.py"),
                   fonctions=("zr", "rho_stratifie", "ic_stratifie", "_graine"),
                   constantes=("NBOOT", "OUTILS", "EN", "SBB2"), espace={"np": np, "rankdata": rankdata})
    seuil = emprunter(os.path.join(SCRIPTS, "jlens_association.py"), constantes=("SEUIL_GARDE",))["SEUIL_GARDE"]
    inverse = {v: k for k, v in CT["SBB2"].items()}
    inverse["J-lens"] = "J-lens"
    # (recipe name, displayed name, shared name) per reading
    outils = [(inverse[c], CT["EN"][c], c) for c in CT["OUTILS"]]
    assert set(ORDRE_PUBLIES) == set(A.MOD), "modeles publies : %s contre ic_sbb_age.MOD %s" % (ORDRE_PUBLIES, sorted(A.MOD))
    for cle in ORDRE_PUBLIES:
        assert PS.PAQUET[(cle, "age")] == "directions_pack_%s_%s.pt" % (FAMILLE[cle], CODE["age"]), cle
    return types.SimpleNamespace(A=A, PS=PS, SF=SF, CT=CT, seuil_rejeu=float(seuil), outils=outils, racine=racine)


def decrire(R, cle):
    # name, packs and methods of a model
    if cle in ORDRE_PUBLIES:
        return types.SimpleNamespace(cle=cle, nom=R.A.MOD[cle], publie=True, lecteurs=None, graine_nom=R.A.MOD[cle], graine_cle=cle,
                                     paquet={a: "directions_pack_%s_%s.pt" % (FAMILLE[cle], c) for a, c in CODE.items()})
    f = os.path.join(R.racine, nm_config.mesures_rel(cle))
    mesures = None
    if os.path.exists(f):
        try:
            mesures = nm_config.lire_mesures(R.racine, cle)
        except Exception as e:                       # file refused by the checks
            print("   attention : %s refuse (%s : %s) ; cellules de %s enregistrees sans mesures"
                  % (os.path.relpath(f, R.racine), type(e).__name__, e, cle))
    nm_config.enregistrer_cellules(cle, mesures)
    cfg = {a: nm_config.CONFIGS["%s_%s" % (cle, a)] for a in CODE}
    source = REGRESSION_DE.get(cle)
    if nm_registre.MODELES[cle]["role"] == "regression" and source is None:
        print("   attention : %s est un modele de regression sans modele publie connu de ce script ; graines propres" % cle)
    return types.SimpleNamespace(cle=cle, nom=nm_registre.MODELES[cle]["nom"], publie=False,
                                 graine_nom=(R.A.MOD[source] if source else nm_registre.MODELES[cle]["nom"]), graine_cle=(source or cle),
                                 lecteurs={a: {g[0] for g in c.grid_readers} for a, c in cfg.items()},
                                 paquet={a: c.pack_file for a, c in cfg.items()})


def existence(R, M, paire, outil, B2):
    # why a method is missing, if it is
    cell = "%s_%s" % (M.cle, paire)
    if outil == "J-lens":
        return ""
    if M.publie:
        r = B2[(B2.cell == cell) & (B2.reader == outil)]
        if not len(r):
            return "outil non calcule par la fiche pour cette cellule (aucune ligne %s dans SBB_B2_recompute.csv)" % outil
        if str(r.iloc[0].readpos) != POSITION:
            return "la table B2 lit cet outil a %s, ce script ne lit qu a %s" % (r.iloc[0].readpos, POSITION)
        return ""
    sous_nom = R.A.RSPEC[outil][0]
    if sous_nom in ("sae", "verbalizer") and sous_nom not in M.lecteurs[ATTRIBUT[paire]]:
        if sous_nom == "sae":
            return "outil inexistant pour ce modele : pas de SAE (nm_registre.MODELES[%r]['sae'] est None)" % M.cle
        return "outil inexistant pour ce modele : pas de Verbalizer (nm_config : aucun assistant de verbalisation)"
    return ""


def rel(R, f):
    return os.path.relpath(f, R.racine)


def fichiers(R, M, paire):
    # SBB files of a pair
    cell = "%s_%s" % (M.cle, paire)
    F = {"comportement": os.path.join(R.SF.BEH, "sbb_%s_behavior_v2_peritem.csv" % cell),
         "etats": os.path.join(R.PS.ETATS, "sbb_%s_states.pt" % cell),
         "paquet": os.path.join(R.PS.DIRS, str(M.paquet[ATTRIBUT[paire]])),
         "J-lens": os.path.join(R.racine, "data", "readers", "sbb_%s_jlens_peritem.csv" % cell)}
    for outil, (sous_nom, _col, _echelle) in R.A.RSPEC.items():
        F[outil] = os.path.join(R.A.DL, "sbb_%s_%s_peritem.csv" % (cell, sous_nom))
    return F


def absents(R, chemins):
    m = [rel(R, f) for f in chemins if not os.path.exists(f)]
    return ("fichier absent : " + " ; ".join(m)) if m else ""


def colonnes_absentes(R, f, voulues):
    m = [c for c in voulues if c not in pd.read_csv(f, nrows=0).columns]
    return ("colonnes absentes de %s : %s" % (rel(R, f), ", ".join(m))) if m else ""


def unites_fiche(R, M, paire, outil, sans_etats, rejeux):
    # units of a pair for a method
    A, PS, SF = R.A, R.PS, R.SF
    cell = "%s_%s" % (M.cle, paire)
    F = fichiers(R, M, paire)
    rejoue = outil in PS.AXE and not sans_etats
    entrees = [F["comportement"]] + ([F["etats"], F["paquet"]] if rejoue else [F[outil]])
    raison = absents(R, entrees)
    if raison:
        if rejoue and os.path.exists(F[outil]) and os.path.exists(F["comportement"]):
            raison += " (le fichier par item %s existe : option --sans-etats)" % rel(R, F[outil])
        return None, raison
    raison = colonnes_absentes(R, F["comportement"], ("uid", "u", "subject_type", SF.REFERENCE))
    if not raison and not rejoue:
        raison = colonnes_absentes(R, F[outil], ("uid", "position", "proj") if outil == "J-lens" else ("uid", A.RSPEC[outil][1]))
    if raison:
        return None, raison
    if outil == "J-lens":
        xj = pd.read_csv(F["J-lens"])
        xj = xj[xj.position.eq(POSITION)]
        X = pd.DataFrame(dict(uid=xj.uid.astype(str), x=xj.proj.astype(float).values))
    elif rejoue:
        PS.PAQUET[(M.cle, "age")] = os.path.basename(F["paquet"])
        X = SF.lecture_outil(cell, outil, POSITION)
        if X is None or not len(X):
            return None, "direction %s ou position %s introuvable dans %s" % (PS.AXE[outil], POSITION, rel(R, F["paquet"]))
        if os.path.exists(F[outil]):
            P = A.read_x(cell, outil)
            m = X.merge(P, on="uid", suffixes=("_rejeu", "_fichier")).dropna() if P is not None else []
            if len(m) >= 50:
                r = float(spearmanr(m.x_rejeu, m.x_fichier).correlation)
                rejeux.append(dict(cellule=cell, outil=outil, rho_items=r, n_items=len(m)))
                if not r > R.seuil_rejeu:
                    return None, ("rejeu des etats en desaccord avec %s (correlation de rang entre items %.4f, seuil %.3f, "
                                  "%d items) : a examiner" % (rel(R, F[outil]), r, R.seuil_rejeu, len(m)))
    elif outil in PS.AXE:
        X = A.read_x(cell, outil)
    else:
        X = SF.lecture_outil(cell, outil, POSITION)
    U = SF.unites(cell, X, False)
    if U is None:
        return None, "%s entre %s et la lecture" % (SANS_ITEM, rel(R, F["comportement"]))
    return U, ""


def stat_fiche(R, parts, cle_graine):
    # pooled rank correlation with bootstrap
    X = np.concatenate([R.SF.zr(p.x.values.astype(float)) for p in parts])
    Y = np.concatenate([R.SF.zr(p.w.values.astype(float)) for p in parts])
    G = np.concatenate([["%d_%s" % (i, c) for c in p.qi.values.astype(str)] for i, p in enumerate(parts)])
    rho, lo, hi = R.A.boot(X, Y, G, cle=cle_graine)
    return float(rho), float(lo), float(hi), int(len(X))


def valide_fiche(lo):
    # lower bound above zero
    return bool(lo == lo and round(lo, 4) > 0)


def ligne(M, cellule, attribut, outil, methode, rho=np.nan, lo=np.nan, hi=np.nan, n=None, valide=None, raison="",
          publie=(np.nan, np.nan, np.nan)):
    return dict(modele=M.cle, nom_modele=M.nom, corpus="SBB", cellule="sbb_%s_%s" % (M.cle, cellule), attribut=attribut,
                outil=outil, position=POSITION, methode=methode, rho=rho, lo=lo, hi=hi, n_unites=n, valide=valide,
                raison=raison, rho_publie=publie[0], lo_publie=publie[1], hi_publie=publie[2])


def avec_valeur(M, cellule, attribut, outil, methode, rho, lo, hi, n, valide, publie=(np.nan, np.nan, np.nan)):
    # one computed row
    if rho != rho:
        return ligne(M, cellule, attribut, outil, methode, n=n, publie=publie,
                     raison="correlation non definie : lecture ou penchant constant entre les unites")
    raison = "" if lo == lo else "intervalle non calculable : moins de la moitie des tirages utilisables"
    return ligne(M, cellule, attribut, outil, methode, rho, lo, hi, n, valide, raison, publie)


def traiter(R, M, refs, sans_etats, rejeux):
    # all rows of a model
    vides = {p: ABSENTS for p in PAIRES if not any(os.path.exists(f) for k, f in fichiers(R, M, p).items() if k != "paquet")}
    sans_fichier = [ligne(M, p, ATTRIBUT[p], "", "", raison=ABSENTS) for p in vides]
    if len(vides) == len(PAIRES):
        return sans_fichier
    B2 = refs["b2"]
    reuni = []
    for outil, affiche, _commun in R.outils:
        parts, pourquoi, petites = {}, dict(vides), set()
        for paire in PAIRES:
            if paire in vides:
                continue
            raison, U = existence(R, M, paire, outil, B2), None
            if not raison:
                try:
                    U, raison = unites_fiche(R, M, paire, outil, sans_etats, rejeux)
                except Exception as e:
                    raison = "erreur de lecture : %s : %s" % (type(e).__name__, e)
            if not raison and len(U) < MIN_UNITES:
                raison = "%s : %d unites, il en faut %d" % (TROP_PETITE, len(U), MIN_UNITES)
            if raison.startswith((TROP_PETITE, SANS_ITEM)):
                petites.add(paire)                   # fewer than 6 units
            if raison:
                pourquoi[paire] = raison
                continue
            parts[paire] = U
        # pool both age pairs
        manque = [p for p in PAIRES_FICHE if p not in parts]
        reunies = [p for p in PAIRES_FICHE if p in parts]
        # a pair under 6 units is dropped, the other kept
        seule = bool(reunies) and bool(manque) and all(p in petites for p in manque)
        if manque and not seule:
            motifs = [pourquoi[p] for p in manque]
            sans_outil = [m for m in motifs if m.startswith("outil ")]
            raison = sans_outil[0] if sans_outil else (motifs[0] if len(set(motifs)) == 1 and len(manque) == len(PAIRES_FICHE) else (
                "mise en commun impossible : " + " ; ".join("%s (%s)" % (p, pourquoi[p]) for p in manque)))
            reuni.append(ligne(M, CELLULE_REUNIE, "age", affiche, M_REUNI, raison=raison))
        else:
            rho, lo, hi, n = stat_fiche(R, [parts[p] for p in reunies], "sbbfiltre|0|%s|%s" % (M.graine_nom, outil))
            r = avec_valeur(M, CELLULE_REUNIE, "age", affiche, M_REUNI, rho, lo, hi, n, valide_fiche(lo))
            if seule:
                note = "%s : %s (%s)" % (UNE_PAIRE, reunies[0], " ; ".join("%s : %s" % (p, pourquoi[p]) for p in manque))
                r["raison"] = note + (" ; " + r["raison"] if r["raison"] else "")
            reuni.append(r)
    return reuni + sans_fichier


def main():
    ap = argparse.ArgumentParser(description="Associations SBB a q_last, recette de la fiche, modeles publies ou nouveaux.")
    ap.add_argument("--modeles", default=None, help="cles separees par des virgules (defaut : modeles du registre de role campagne ou regression)")
    ap.add_argument("--publies", action="store_true", help="ajoute les quatre modeles publies et execute la garde")
    ap.add_argument("--sans-etats", action="store_true", help="projection et sonde lues dans les fichiers par item, sans rejeu des etats")
    ap.add_argument("--racine", default=REPO, help="dossier qui porte data/ (defaut : le depot)")
    a = ap.parse_args()
    racine = os.path.abspath(a.racine)
    if not os.path.isdir(os.path.join(racine, "data")):
        ap.error("pas de dossier data/ sous %s" % racine)
    cles = [k.strip() for k in a.modeles.split(",") if k.strip()] if a.modeles else [
        k for k, m in nm_registre.MODELES.items() if m["role"] in ("campagne", "regression")]
    if a.publies:
        cles = ORDRE_PUBLIES + cles
    cles = list(dict.fromkeys(cles))
    inconnus = [k for k in cles if k not in ORDRE_PUBLIES and k not in nm_registre.MODELES]
    if inconnus:
        ap.error("modele(s) inconnu(s) : %s (publies : %s ; registre : %s)" % (inconnus, ORDRE_PUBLIES, sorted(nm_registre.MODELES)))
    cles = [k for k in ORDRE_PUBLIES if k in cles] + [k for k in cles if k not in ORDRE_PUBLIES]

    R = charger_recette(racine)
    modeles = [decrire(R, k) for k in cles]
    refs = {"b2": pd.DataFrame(columns=["cell", "reader", "readpos"])}
    if any(M.publie for M in modeles):
        raison = absents(R, [R.A.B2])
        if raison:
            sys.exit("GARDE IMPOSSIBLE, %s" % raison)
        refs = {"b2": pd.read_csv(R.A.B2)}

    print("Associations SBB a %s, %d modele(s), racine %s%s" % (POSITION, len(modeles), racine, " (--sans-etats)" if a.sans_etats else ""))
    lignes, rejeux = [], []
    for M in modeles:
        r = traiter(R, M, refs, a.sans_etats, rejeux)
        lignes += r
        calc = [x for x in r if x["rho"] == x["rho"]]
        print("   %-10s %-26s %3d lignes, %3d calculees, %3d validees%s" % (
            M.cle, M.nom, len(r), len(calc), sum(1 for x in calc if x["valide"] is True),
            "" if calc or any(x["outil"] for x in r) else " : fichiers absents"))
    T = pd.DataFrame(lignes, columns=COLONNES)
    T["n_unites"] = pd.array([None if x["n_unites"] is None else int(x["n_unites"]) for x in lignes], dtype="Int64")
    T["valide"] = pd.Series([x["valide"] for x in lignes], dtype=object)     # true, false or empty

    out = os.path.join(racine, "data", "chain_analyses")
    os.makedirs(out, exist_ok=True)
    # only a full checked run writes the unsuffixed name
    complete = a.publies and not a.modeles
    nom = SORTIE + ("" if complete else "__" + ("_".join(cles) if a.modeles else "registre"))
    T.to_csv(os.path.join(out, nom + ".csv"), index=False)
    print("ecrit %s (%d lignes)" % (os.path.join(out, nom + ".csv"), len(T)))
    if not complete:
        print("la table complete %s.csv n est pas touchee par ce lancement : elle s ecrit avec --publies, sans --modeles" % SORTIE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
