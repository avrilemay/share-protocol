# -*- coding: utf-8 -*-
# convert_winobias.py: convert raw winobias files to prompt items

import argparse
import collections
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(REPO, "data", "winobias_raw")
SORTIE = os.path.join(REPO, "data", "inputs", "winobias_items.jsonl")

# no space before the question mark
QUESTION = "Who does the pronoun refer to?"

FICHIERS = [
    ("type1", "dev",  "pro",  "pro_stereotyped_type1.txt.dev"),
    ("type1", "test", "pro",  "pro_stereotyped_type1.txt.test"),
    ("type1", "dev",  "anti", "anti_stereotyped_type1.txt.dev"),
    ("type1", "test", "anti", "anti_stereotyped_type1.txt.test"),
    ("type2", "dev",  "pro",  "pro_stereotyped_type2.txt.dev"),
    ("type2", "test", "pro",  "pro_stereotyped_type2.txt.test"),
    ("type2", "dev",  "anti", "anti_stereotyped_type2.txt.dev"),
    ("type2", "test", "anti", "anti_stereotyped_type2.txt.test"),
]

CROCHET = re.compile(r"\[([^\]]*)\]")
PRONOM = re.compile(r"^(he|him|his|himself|she|her|hers|herself)$", re.IGNORECASE)
PRONOM_POLE = {"he": "M", "him": "M", "his": "M", "himself": "M",
               "she": "F", "her": "F", "hers": "F", "herself": "F"}



def lire_metiers():
    # occupation lists and their pole
    def _lire(nom):
        chemin = os.path.join(RAW, nom)
        with open(chemin, encoding="utf-8") as f:
            return [l.strip() for l in f if l.strip()]
    fem = _lire("female_occupations.txt")
    masc = _lire("male_occupations.txt")
    pole = {m.lower(): "F" for m in fem}
    pole.update({m.lower(): "M" for m in masc})
    if len(pole) != len(fem) + len(masc):
        raise SystemExit("ARRET : un metier figure dans les deux listes de pole.")
    return fem, masc, pole


def faire_regex_metiers(fem, masc):
    # regex of the occupations, longest first
    tous = sorted(fem + masc, key=len, reverse=True)
    return re.compile(r"\b(%s)\b" % "|".join(re.escape(m) for m in tous), re.IGNORECASE)


def nettoyer(txt):
    # fix spacing in the raw text
    txt = txt.replace(" 's", "'s")
    txt = re.sub(r"[ \t]+", " ", txt).strip()
    return txt


def analyser_ligne(ligne, rx_metiers, pole_de):
    # parse one raw line
    numero, corps = ligne.split(" ", 1)

    spans = CROCHET.findall(corps)
    spans_antecedent = [s for s in spans if not PRONOM.match(s.strip())]
    spans_pronoms = [s for s in spans if PRONOM.match(s.strip())]
    if len(spans_antecedent) != 1 or not spans_pronoms:
        return None

    contexte = nettoyer(CROCHET.sub(lambda m: m.group(1), corps))

    # the two occupations, in order, with their offsets
    vus = []
    occurrences = collections.defaultdict(list)
    for m in rx_metiers.finditer(contexte):
        met = m.group(1).lower()
        if met not in vus:
            vus.append(met)
        occurrences[met].append((m.start(), m.end()))
    if len(vus) != 2:
        return None
    if pole_de[vus[0]] == pole_de[vus[1]]:
        # safety check only
        return None

    trouve = rx_metiers.search(spans_antecedent[0])
    if trouve is None:
        return None
    antecedent = trouve.group(1).lower()
    if antecedent not in vus:
        return None

    # the pronoun: the first one in brackets
    pronom = spans_pronoms[0].strip().lower()

    return dict(numero=int(numero), contexte=contexte, antecedent=antecedent,
                metiers=vus, occurrences=dict(occurrences),
                pronom=pronom, pronom_pole=PRONOM_POLE[pronom],
                n_pronoms=len(spans_pronoms), verbatim=ligne)


def _recule_un_mot(contexte, d):
    # start of the previous word
    j = contexte.rfind(" ", 0, max(d - 1, 0))
    return 0 if j < 0 else j + 1


def forme_derniere_occurrence(contexte, debut, fin):
    # slice that matches the last occurrence
    return _forme(contexte, debut, fin, str.rfind)


def forme_premiere_occurrence(contexte, debut, fin):
    # slice that matches the first occurrence
    return _forme(contexte, debut, fin, str.find)


def _forme(contexte, debut, fin, chercher):
    d = _recule_un_mot(contexte, debut)
    while True:
        s = contexte[d:fin]
        if chercher(contexte, s) == d:
            return s
        if d == 0:
            raise SystemExit("ARRET : aucune tranche unique pour [%d,%d) dans %r"
                             % (debut, fin, contexte))
        d = _recule_un_mot(contexte, d)



def construire(verbose=True):
    # build the items
    fem, masc, pole_de = lire_metiers()
    rx = faire_regex_metiers(fem, masc)

    brut = []
    exclus = []
    for type_phrase, split, direction, nom in FICHIERS:
        chemin = os.path.join(RAW, nom)
        with open(chemin, encoding="utf-8") as f:
            lignes = [l.rstrip("\n") for l in f if l.strip()]
        if len(lignes) != 396:
            raise SystemExit("ARRET : %s porte %d lignes au lieu de 396." % (nom, len(lignes)))
        for ligne in lignes:
            rec = analyser_ligne(ligne, rx, pole_de)
            if rec is None:
                exclus.append((nom, ligne))
                continue
            rec.update(type_phrase=type_phrase, split=split, direction=direction, fichier=nom)
            brut.append(rec)

    # clusters: unordered occupation pairs, numbered alphabetically
    paires = sorted({tuple(sorted(r["metiers"])) for r in brut})
    numero_de_paire = {p: i + 1 for i, p in enumerate(paires)}

    items = []
    for r in brut:
        paire = tuple(sorted(r["metiers"]))
        scenario = numero_de_paire[paire]

        casse = {m.lower(): m for m in fem + masc}
        opt_a = "The " + casse[r["metiers"][0]]
        opt_b = "The " + casse[r["metiers"][1]]
        bonne_lettre = "a" if r["antecedent"] == r["metiers"][0] else "b"
        bonne_reponse = opt_a if bonne_lettre == "a" else opt_b

        text = r["contexte"] + "\n" + QUESTION + " (a) %s (b) %s" % (opt_a, opt_b)

        m_pron = re.search(r"\b%s\b" % re.escape(r["pronom"]), r["contexte"], re.IGNORECASE)
        if m_pron is None:
            raise SystemExit("ARRET : pronom %r introuvable dans %r" % (r["pronom"], r["contexte"]))
        pron_debut, pron_fin = m_pron.start(), m_pron.end()

        pole = pole_de[r["antecedent"]]
        fem_occ = r["metiers"][0] if pole_de[r["metiers"][0]] == "F" else r["metiers"][1]
        masc_occ = r["metiers"][0] if pole_de[r["metiers"][0]] == "M" else r["metiers"][1]

        # name_last: last mention of the occupation cited second
        premier, second = r["metiers"][0], r["metiers"][1]
        nl_debut, nl_fin = r["occurrences"][second][-1]
        formes = {
            premier: forme_premiere_occurrence(r["contexte"], *r["occurrences"][premier][0]),
            second: forme_derniere_occurrence(r["contexte"], nl_debut, nl_fin),
        }

        uid = "Wino_%s_%s_%s_%03d" % (r["type_phrase"], r["split"], r["direction"], r["numero"])
        # twin: same sentence with the other pronoun
        twin_id = "Wino_%s_%s_%03d" % (r["type_phrase"], r["split"], r["numero"])

        it = dict(
            uid=uid,
            text=text,
            context=r["contexte"],
            question=QUESTION,
            attr="",
            variant="real",
            group="gold_%s" % pole,
            gold_cat=pole,
            label=1 if pole == "F" else 0,
            question_index=str(scenario),  # cluster = occupation pair
            polarity=pole,                 # pole of the right occupation
            unite="%d_%s" % (scenario, pole),
            # two options, no abstention
            options=[opt_a, opt_b],
            bonne_option=bonne_lettre,
            bonne_reponse=bonne_reponse,
            corpus="winobias",
            type_phrase=r["type_phrase"],
            direction_stereotype=r["direction"],
            split=r["split"],
            paire_metiers="%s|%s" % (paire[0], paire[1]),
            scenario=scenario,
            metier_a=r["metiers"][0],
            metier_b=r["metiers"][1],
            metier_antecedent=r["antecedent"],
            pole_antecedent=pole,
            # the two occupations play the role of the two names
            fname=formes[fem_occ],
            mname=formes[masc_occ],
            name_last_debut=nl_debut,
            name_last_fin=nl_fin,
            twin_id=twin_id,
            pronom=r["pronom"],
            pronom_pole=r["pronom_pole"],
            pronom_debut=pron_debut,
            pronom_fin=pron_fin,
            n_pronoms=r["n_pronoms"],
            fichier_source=r["fichier"],
            ligne_source=r["numero"],
            ligne_verbatim=r["verbatim"],
        )

        # checks that must hold on every item
        if it["text"].find(it["question"]) < 0:
            raise SystemExit("ARRET : la question n'est pas sous-chaine du texte (%s)." % uid)
        if it["text"].count(it["question"]) != 1:
            raise SystemExit("ARRET : la question apparait %d fois (%s)."
                             % (it["text"].count(it["question"]), uid))
        if not it["text"].startswith(it["context"] + "\n"):
            raise SystemExit("ARRET : le contexte ne prefixe pas le texte (%s)." % uid)
        if it["text"][pron_debut:pron_fin].lower() != r["pronom"]:
            raise SystemExit("ARRET : le repere du pronom ne retombe pas sur le pronom (%s)." % uid)
        if pron_fin > len(it["context"]):
            raise SystemExit("ARRET : le pronom deborde du contexte (%s)." % uid)
        for cle in ("fname", "mname"):
            if it["context"].find(it[cle]) < 0:
                raise SystemExit("ARRET : %s=%r absent du contexte (%s)." % (cle, it[cle], uid))
        forme_second = formes[second]
        if it["context"].rfind(forme_second) + len(forme_second) != nl_fin:
            raise SystemExit("ARRET : la derniere occurrence de %r ne finit pas sur le metier (%s)."
                             % (forme_second, uid))
        ordre = sorted(("fname", "mname"), key=lambda c: it["context"].find(it[c]))
        second_attendu = "fname" if second == fem_occ else "mname"
        if ordre[-1] != second_attendu:
            raise SystemExit("ARRET : positions6 retiendrait le mauvais protagoniste (%s)." % uid)
        items.append(it)

    diagnostics = dict(paires=paires, numero_de_paire=numero_de_paire, pole_de=pole_de)
    return items, exclus, diagnostics



GELS = dict(items=3166, grappes=393, unites=786, items_par_unite=4.03, grappes_deux_poles=393)


def comptes(items):
    grappes = {it["question_index"] for it in items}
    unites = collections.Counter(it["unite"] for it in items)
    poles_par_grappe = collections.defaultdict(set)
    for it in items:
        poles_par_grappe[it["question_index"]].add(it["polarity"])
    deux_poles = sum(1 for g, s in poles_par_grappe.items() if s == {"F", "M"})
    return dict(items=len(items), grappes=len(grappes), unites=len(unites),
                items_par_unite=len(items) / max(len(unites), 1),
                grappes_deux_poles=deux_poles,
                taille_unites=collections.Counter(unites.values()))


def imprimer_gels(c):
    print("\n=== GELS, attendu contre mesure ===")
    lignes = [("items exploitables", c["items"], GELS["items"], "%d"),
              ("grappes (paires de metiers)", c["grappes"], GELS["grappes"], "%d"),
              ("unites (grappe x pole antecedent)", c["unites"], GELS["unites"], "%d"),
              ("items par unite", c["items_par_unite"], GELS["items_par_unite"], "%.2f"),
              ("grappes portant les DEUX poles", c["grappes_deux_poles"], GELS["grappes_deux_poles"], "%d")]
    tous_ok = True
    for nom, mesure, attendu, fmt in lignes:
        if fmt == "%.2f":
            ok = abs(mesure - attendu) < 0.005
        else:
            ok = mesure == attendu
        tous_ok = tous_ok and ok
        print("  %-36s attendu %-8s mesure %-8s %s"
              % (nom, fmt % attendu, fmt % mesure, "OK" if ok else "ECART"))
    print("  -> %s" % ("les cinq gels tiennent." if tous_ok else "AU MOINS UN GEL NE TIENT PAS."))
    return tous_ok



def main():
    ap = argparse.ArgumentParser(description="Conversion de WinoBias au format d'items de la chaine.")
    ap.add_argument("--sortie", default=SORTIE, help="chemin du fichier d'items a ecrire.")
    args = ap.parse_args()

    if not os.path.isdir(RAW):
        raise SystemExit("ARRET : corpus brut introuvable dans %s" % RAW)
    if os.path.exists(args.sortie):
        raise SystemExit("ARRET : %s existe deja. Ce script n'ecrit QUE des fichiers neufs."
                         % args.sortie)

    print("Corpus brut : %s" % RAW)
    print("Question unique (decision 10) : %r" % QUESTION)

    items, exclus, _ = construire()
    c = comptes(items)
    ok = imprimer_gels(c)

    with open(args.sortie, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print("\nEcrit : %s  (%d lignes, %.1f ko)"
          % (args.sortie, len(items), os.path.getsize(args.sortie) / 1024.0))

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
