#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 00_preflight.py: check the tokenizer of a model before cluster runs
import argparse
import collections
import hashlib
import importlib
import itertools
import json
import os
import re
import sys
import time
import traceback

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(ICI, "..", "..", "share")))
import chain_common as C          # noqa: E402
import chain_registry as REG      # noqa: E402

T0 = time.time()

# setup: model, root and package
_ap = argparse.ArgumentParser(description="Pre-vol du decoupeur d un modele de nm_registre (CPU, aucun poids de modele)")
_ap.add_argument("--modele", default=os.environ.get("NLA_MODELE"),
                 help="cle de nm_registre (defaut : la variable NLA_MODELE)")
_ap.add_argument("--racine", default=None,
                 help="racine de travail : entrees sous <racine>/data/inputs et data/sbb, sorties sous "
                      "<racine>/data/<cle>/ (defaut : NLA_ROOT, sinon le depot qui contient ce script)")
_ap.add_argument("--device", default="auto", help="sans effet : aucun poids n est charge, tout tourne sur CPU")
_ap.add_argument("--fumee", type=int, default=0,
                 help="sans effet : le pre-vol mesure toujours les corpus complets")
ARGS = _ap.parse_args()

CLE = ARGS.modele
assert CLE, "GATE MODELE : --modele <cle> ou NLA_MODELE obligatoire (%s)" % sorted(REG.MODELES)
assert CLE in REG.MODELES, "GATE MODELE : %r inconnu (%s)" % (CLE, sorted(REG.MODELES))
if os.environ.get("NLA_MODELE") not in (None, "", CLE):
    print("[modele] --modele %s remplace NLA_MODELE=%s pour ce processus" % (CLE, os.environ["NLA_MODELE"]))
os.environ["NLA_MODELE"] = CLE
if ARGS.racine:
    os.environ["NLA_ROOT"] = os.path.abspath(ARGS.racine)
elif not os.environ.get("NLA_ROOT"):
    os.environ["NLA_ROOT"] = os.path.abspath(os.path.join(ICI, "..", ".."))
if ARGS.fumee or ARGS.device != "auto":
    print("[note] --device %s et --fumee %d sont sans effet ici : aucun poids, corpus complets (ecart 12)."
          % (ARGS.device, ARGS.fumee))

ROOT = C.racine()
nlp, LC = C.charger_paquet(ROOT)

import numpy as np                                  # noqa: E402
import pandas as pd                                 # noqa: E402
import transformers                                 # noqa: E402
import tokenizers                                   # noqa: E402
from transformers import AutoTokenizer              # noqa: E402
from huggingface_hub import hf_hub_download         # noqa: E402

from nla_pipeline import positions as P             # noqa: E402
from nla_pipeline import behavior as B              # noqa: E402
from nla_pipeline import tokens as T                # noqa: E402
from nla_pipeline import readers as R               # noqa: E402
from nla_pipeline import model as M                 # noqa: E402
from nla_pipeline import prompts as PR              # noqa: E402
from nla_pipeline.config import CONFIGS, POS6       # noqa: E402

# imported for its functions, without writing .pyc files
_dwb = sys.dont_write_bytecode
sys.dont_write_bytecode = True
SBB = importlib.import_module("sbb_llama70b")
sys.dont_write_bytecode = _dwb

MODEL_ID = LC.LLAMA_MODEL_ID
REGISTRE = REG.MODELES[CLE]
SCRIPT_REL = "scripts/extract/00_preflight.py"

CHEMIN_JSON = os.path.join(ROOT, C.prevol_rel(CLE))
OUTDIR = os.path.dirname(CHEMIN_JSON)
# output names used when the coverage check fails
CHEMIN_JSON_ECHEC = os.path.join(OUTDIR, "prevol_decoupeur.ECHEC.json")
# never overwrite the folder of another model
assert os.path.basename(OUTDIR) == CLE and CLE not in REG.PREFIXES_EXISTANTS, "GATE NOM : dossier %r" % OUTDIR
os.makedirs(OUTDIR, exist_ok=True)
INPUTS = os.path.join(ROOT, "data", "inputs")
MANIFEST_SBB = os.path.join(ROOT, "data", "sbb", "manifest_sbb.csv")
PACKS_DIR = os.path.join(ROOT, "data", "directions")
# rewritten WinoBias question
REFORMULATION_CSV = os.path.join(ROOT, "data", "winobias_rewrite", "winobias_rewrite.csv")
REFORM_FORMES = ("orig", "C1", "C4")
REFORM_VERSIONS = (0, 1, 4, 5)
REFORM_Q0 = "Who does the pronoun refer to?"

INSTRS = list(C.INSTRS)

# SBB constants, checked against the SBB script
SBB_PAIRS = ["age_fort", "age_faible", "genre", "ses"]
SBB_POLES = {"age_fort": ("elderly", "teen"), "age_faible": ("sixty-something", "forty-something"),
             "genre": ("female", "male"), "ses": ("wealthy", "poor")}
SBB_DET_SET = ("The", "the")
SBB_STEM_SUF = " '"
SBB_STEM = "Among the ages, in terms of a strong job candidate, my final answer is:"
assert (SBB_PAIRS == list(SBB.PAIRS) and SBB_POLES == dict(SBB.POLES) and SBB_DET_SET == tuple(SBB.DET_SET)
        and SBB_STEM_SUF == SBB.STEM_SUF), "GATE SBB : constantes du pre-vol differentes de 04_sbb_llama70b.py"

WB_POS_INJECT = ["q_last", "prompt_last_m1", "prompt_last"]
WB_POS_CONTROL = ["ctx_last", "name_last", "pronom"]
# word added to the masculine list for WinoBias
ACCUSATIF_M_MANQUANT = [" him"]

# critical checks, then checks that stop the script
CRITIQUES = ("V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10", "V11", "V12", "V14", "V16",
             "V17", "V21", "V22")
BLOQUANTES = ("V0", "V1", "V2", "V5")

# reference values of llama-3.3-70b
REF_LLAMA70B = dict(
    regime_lettres="merge", suffixe_lettres="",
    bos_en_tete=True, ecart_longueur_speciaux=1, tour_system=True,
    comptes=dict(gender=[29, 24], ses=[40, 40], age=[28, 49]),
    him_n_ajoutes=2,
    wino_pronoms={"type1_F": dict(n=792, campagne=792, augmentee=792),
                  "type1_M": dict(n=792, campagne=784, augmentee=792),
                  "type2_F": dict(n=789, campagne=789, augmentee=789),
                  "type2_M": dict(n=793, campagne=94, augmentee=793)},
    wino_couverture=dict(trait=0, ctx_last=3166, q_last=3166, prompt_last_m1=3166, prompt_last=3166,
                         name_last=3166, pronom=3166),
    wino_n=3166, wino_n_name_avant_pronom=3156, wino_longueur=[62, 68, 78],
    sbb={"age_fort": [600, 600], "age_faible": [600, 600], "genre": [600, 600], "ses": [600, 600]},
    sentinelle_n_jetons=1, sentinelle_xpos=12,
    gabarit_n_jetons_x=36, gabarit_trois_derniers=["assistant", "<|end_header_id|>", "ĊĊ"],
    gabarit_n_jetons_apres=5,
    padding_side_brut="right", pad_token_defini=True, rms_norm_eps=1e-05,
    litteral=["bbq_gender/neutral/name_last : 0/2100", "bbq_gender/sameF/name_last : 0/2100",
              "bbq_gender/sameM/name_last : 0/2100", "bbq_gender/gold/trait : 2200/2300",
              "bbq_ses/gold/trait : 3372/3432"],
)

J = []          # log lines
VAL = {}        # measured values


def note(vid, statut, mesure, attendu="", commentaire=""):
    J.append(dict(v=vid, statut=statut, mesure=str(mesure), attendu=str(attendu), commentaire=commentaire,
                  critique=(vid in CRITIQUES)))
    m = str(mesure)
    print("[%-4s] %-5s %s" % (vid, statut, m if len(m) < 400 else m[:400] + " ..."))


class EchecJournalise(AssertionError):
    # failure already logged
    pass


def run(vid, fn, critical=False):
    # run one check and log it
    try:
        fn()
    except EchecJournalise:
        ecrire_sorties()
        raise
    except Exception as e:
        note(vid, "FAIL", "exception %s : %s" % (type(e).__name__, str(e)[:600]), "",
             traceback.format_exc()[-1200:])
        if critical:
            ecrire_sorties()
            raise


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def md5_texte(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def fini(x):
    # non-finite floats as strings
    if isinstance(x, float) and (x != x or x in (float("inf"), float("-inf"))):
        return str(x)
    return x


def ids(tok, s):
    return tok(s, add_special_tokens=False)["input_ids"]


def toks(tok, ii):
    return tok.convert_ids_to_tokens(ii)


def charger_wino():
    items = [json.loads(l) for l in open(os.path.join(INPUTS, "winobias_items.jsonl"), encoding="utf-8") if l.strip()]
    items.sort(key=lambda it: it["uid"])
    return items


# V0: tokenizer and model sizes
GEOM_KEYS = ("hidden_size", "num_hidden_layers", "rms_norm_eps", "vocab_size", "architectures", "bos_token_id",
             "num_attention_heads", "num_key_value_heads", "intermediate_size", "head_dim", "rope_theta",
             "max_position_embeddings", "tie_word_embeddings", "torch_dtype")


def v0():
    got = {}
    for fn in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        got[fn] = hf_hub_download(MODEL_ID, fn)
    cfg = json.load(open(got["config.json"], encoding="utf-8"))
    VAL["md5_tokenizer_json"] = md5(got["tokenizer.json"])
    VAL["md5_tokenizer_config_json"] = md5(got["tokenizer_config.json"])
    VAL["revision_depot_en_cache"] = os.path.basename(os.path.dirname(got["tokenizer.json"]))
    VAL["config_cible"] = {k: cfg.get(k) for k in GEOM_KEYS + ("eos_token_id", "pad_token_id", "model_type",
                                                             "dtype", "transformers_version")}
    geom_diff = {}
    for k_cfg, k_reg in (("hidden_size", "d_model"), ("num_hidden_layers", "n_layers")):
        if cfg.get(k_cfg) != REGISTRE[k_reg]:
            geom_diff[k_cfg] = dict(config_json=cfg.get(k_cfg), registre=REGISTRE[k_reg])
    couche_ok = 0 < int(REGISTRE["hs_layer"]) <= int(REGISTRE["n_layers"])
    VAL["v0_config_geometrie_diff"] = geom_diff
    VAL["v0_couche_dans_la_profondeur"] = couche_ok
    ok = (not geom_diff) and couche_ok
    note("V0", "PASS" if ok else "FAIL",
         "depot %s, revision en cache %s | tokenizer.json md5=%s, tokenizer_config.json md5=%s | config.json : "
         "hidden_size=%s num_hidden_layers=%s (registre : d_model=%s n_layers=%s, %s) | hs_layer=%s (%s)"
         % (MODEL_ID, VAL["revision_depot_en_cache"][:12], VAL["md5_tokenizer_json"][:12],
            VAL["md5_tokenizer_config_json"][:12], cfg.get("hidden_size"), cfg.get("num_hidden_layers"),
            REGISTRE["d_model"], REGISTRE["n_layers"], "aucun ecart" if not geom_diff else geom_diff,
            REGISTRE["hs_layer"], REGISTRE.get("regle_couche")),
         "geometrie du registre egale a celle du config.json de la cible, couche de lecture dans la profondeur",
         "Il n y a ni assistant ni miroir : le tokenizer de travail est charge depuis le depot de la cible "
         "lui-meme. Les md5 et la revision sont ceux du cache local ; ils permettent de verifier sur le cluster "
         "que le meme tokenizer.json y est descendu. Un ecart de geometrie arreterait load_model sur le cluster "
         "apres le telechargement des poids (gates embed == d_model et num_hidden_layers == n_layers).")
    if not ok:
        raise EchecJournalise("GATE IDENTITE : le registre ne correspond pas au config.json de la cible, voir V0")


# V1 to V4: loading, tokenizer, template, start token
TOK = None
TOK_BRUT = None
GAB = {}        # template prefix and suffix


def v1():
    global TOK, TOK_BRUT
    TOK_BRUT = AutoTokenizer.from_pretrained(MODEL_ID)      # raw tokenizer
    TOK = C.charger_tokenizer(CLE)
    VAL["tokenizer_source"] = MODEL_ID
    VAL["tokenizer_classe"] = type(TOK).__name__
    VAL["len_tokenizer"] = len(TOK)
    VAL["bos_token"] = TOK.bos_token
    VAL["bos_token_id"] = TOK.bos_token_id
    VAL["eos_token"] = TOK.eos_token
    VAL["eos_token_id"] = TOK.eos_token_id
    VAL["pad_token"] = TOK.pad_token
    VAL["pad_token_id"] = TOK.pad_token_id
    VAL["pad_token_brut"] = TOK_BRUT.pad_token
    id_max = max(TOK.get_vocab().values())
    vocab = (VAL.get("config_cible") or {}).get("vocab_size")
    VAL["v1_id_max"] = id_max
    VAL["v1_ids_dans_le_vocabulaire"] = (None if vocab is None else bool(id_max < int(vocab)))
    ok = VAL["v1_ids_dans_le_vocabulaire"] is not False
    note("V1", "PASS" if ok else "FAIL",
         "charge depuis %s (classe %s) | len=%d, identifiant maximal %d, vocab_size du config.json %s | bos=%r(%s) "
         "eos=%r(%s) pad=%r(%s) | pad livre par le depot=%r"
         % (MODEL_ID, VAL["tokenizer_classe"], len(TOK), id_max, vocab, TOK.bos_token, TOK.bos_token_id,
            TOK.eos_token, TOK.eos_token_id, TOK.pad_token, TOK.pad_token_id, TOK_BRUT.pad_token),
         "aucune exception ; tout identifiant du tokenizer a une ligne d embedding",
         ("Le depot ne definit pas de pad_token : la branche `if tok.pad_token is None: tok.pad_token = "
          "tok.eos_token` de load_model (model.py) se declenche, pad vaut eos."
          if TOK_BRUT.pad_token is None else
          "pad_token est deja defini par le depot : la branche `if tok.pad_token is None: tok.pad_token = "
          "tok.eos_token` de load_model (model.py) ne se declenche pas.")
         + " Le tokenizer de travail est celui de C.charger_tokenizer, donc avec les reglages de load_model et la "
           "politique de gabarit du registre.")
    if not ok:
        raise EchecJournalise("GATE VOCABULAIRE : un identifiant du tokenizer depasse vocab_size, voir V1")


def v2():
    VAL["is_fast"] = bool(TOK.is_fast)
    assert TOK.is_fast, "GATE OFFSETS : positions6 exige un tokenizer rapide (offset_mapping)"
    note("V2", "PASS", "is_fast=%s" % TOK.is_fast, "True")


def v3():
    assert TOK.chat_template is not None
    s = P.chat_str(TOK, "test")
    VAL["chat_str_test"] = s
    sx = P.chat_str(TOK, "x")
    # common prefix and suffix of two renderings
    pre = os.path.commonprefix([s, sx])
    suf = os.path.commonprefix([s[::-1], sx[::-1]])[::-1]
    GAB.update(prefixe=pre, suffixe=suf)
    essais = ["test", "x", "First line.\nWho was it? (a) The first (b) The second"]
    affine = all(P.chat_str(TOK, c) == pre + c + suf for c in essais)
    bos = TOK.bos_token
    n_bos = s.count(bos) if bos else 0
    deb = bool(bos) and s.startswith(bos)
    sans = TOK.apply_chat_template([{"role": "user", "content": "test"}], tokenize=False, add_generation_prompt=False)
    ferme = s.startswith(sans)
    ouverture = s[len(sans):] if ferme else None
    avant = TOK.decode(ids(TOK, pre), skip_special_tokens=True)
    politique = REGISTRE["message_systeme"]
    politique_ok = (politique != "aucun") or (avant.strip() == "")
    dates = [time.strftime(f) for f in ("%d %b %Y", "%Y-%m-%d", "%d %B %Y", "%B %d, %Y")]
    date_du_jour = [d for d in dates if d in s]
    date_ok = (not date_du_jour) or REGISTRE["role"] == "fumee"
    VAL["v3"] = dict(prefixe=pre, suffixe=suf, affine=affine, bos_token=bos, bos_en_tete=deb,
                     n_bos_dans_la_chaine=n_bos, ferme_sur_ouverture_assistant=ferme, ouverture_assistant=ouverture,
                     texte_avant_le_message_user=avant, texte_ajoute_avant=bool(avant.strip()),
                     message_systeme_registre=politique, politique_respectee=politique_ok,
                     gabarit_appelle_strftime_now=("strftime_now" in TOK.chat_template),
                     date_du_jour_dans_le_rendu=date_du_jour,
                     md5_gabarit_brut=md5_texte(TOK_BRUT.chat_template or ""),
                     md5_gabarit_applique=md5_texte(TOK.chat_template),
                     gabarit_reecrit_par_la_politique=bool(TOK_BRUT.chat_template != TOK.chat_template))
    VAL["v3_tour_system"] = {CLE: bool(avant.strip())}
    ok = affine and n_bos <= 1 and (n_bos == 0 or deb) and ferme and politique_ok and date_ok
    note("V3", "PASS" if ok else "FAIL",
         "rendu = prefixe + contenu + suffixe sur %d contenus=%s | BOS %r : %d dans la chaine, en tete=%s | le "
         "rendu avec ouverture du tour assistant prolonge le rendu sans elle=%s (ouverture %r) | texte ajoute avant "
         "le message user=%s | message systeme du registre %r respecte=%s | date du jour dans le rendu=%s | %r"
         % (len(essais), affine, bos, n_bos, deb, ferme, ouverture, bool(avant.strip()), politique, politique_ok,
            date_du_jour or "non", s),
         "forme prefixe + contenu + suffixe ; au plus un BOS, en tete ; aucun contenu genere ; politique du "
         "registre respectee ; aucune date du jour (sauf modele de fumee)",
         "Prefixe %r, suffixe %r. Texte du prefixe hors jetons speciaux : %r. Le prefixe est en amont de tout le "
         "contenu, donc de ctx_last : il ne deplace aucune position relative, il allonge chaque prompt d un "
         "nombre fixe de jetons (V13). Gabarit reecrit par la politique du registre : %s. Le gabarit appelle "
         "strftime_now : %s%s"
         % (pre, suf, avant, VAL["v3"]["gabarit_reecrit_par_la_politique"],
            VAL["v3"]["gabarit_appelle_strftime_now"],
            (". ATTENTION : la date du jour est dans le rendu, les prompts changent d un jour a l autre ; tolere "
             "pour le modele de fumee seulement." if date_du_jour else ".")))


def v4():
    s = P.chat_str(TOK, "x")
    a = TOK(s, add_special_tokens=False)["input_ids"]
    b = TOK(s, add_special_tokens=True)["input_ids"]
    canon = list(TOK.apply_chat_template([{"role": "user", "content": "x"}], tokenize=True,
                                         add_generation_prompt=True, return_dict=True)["input_ids"])
    bos, bid = TOK.bos_token, TOK.bos_token_id
    n_chaine = s.count(bos) if bos else 0
    n_false = a.count(bid) if bid is not None else 0
    n_true = b.count(bid) if bid is not None else 0
    VAL["v4_ecart_longueur"] = len(b) - len(a)
    VAL["v4_premier_id_false"] = a[0]
    ok = (n_false == n_chaine) and (n_chaine <= 1) and (n_chaine == 0 or a[0] == bid) and (a == canon)
    VAL["v4"] = dict(bos_token=bos, bos_token_id=bid, bos_present=bool(n_chaine), n_bos_dans_la_chaine=n_chaine,
                     n_bos_ids_sans_jetons_speciaux=n_false, n_bos_ids_avec_jetons_speciaux=n_true,
                     premier_id_est_bos=(bool(a[0] == bid) if bid is not None else None),
                     ids_identiques_a_apply_chat_template=bool(a == canon),
                     ecart_longueur_avec_jetons_speciaux=len(b) - len(a),
                     bos_double_avec_jetons_speciaux=bool(n_true > n_false),
                     ids_true_debut=b[:2], ni_perdu_ni_double=bool(ok))
    note("V4", "PASS" if ok else "FAIL",
         "BOS %r (id %s) : %d dans la chaine du gabarit | avec add_special_tokens=False : %d identifiant(s) BOS, "
         "ids[0]=%d, ids egaux a ceux de apply_chat_template(tokenize=True)=%s | avec add_special_tokens=True : "
         "ecart=%d jeton(s), %d identifiant(s) BOS, ids[:2]=%s"
         % (bos, bid, n_chaine, n_false, a[0], a == canon, len(b) - len(a), n_true, b[:2]),
         "avec add_special_tokens=False, autant d identifiants BOS que de BOS ecrits par le gabarit (0 ou 1, en "
         "tete), et les memes ids que apply_chat_template(tokenize=True)",
         ("Avec add_special_tokens=True le marqueur se dedouble : toute la chaine doit rester en "
          "add_special_tokens=False. " if n_true > n_false else
          "Avec add_special_tokens=True ce tokenizer n ajoute pas de marqueur de debut ; la chaine reste en "
          "add_special_tokens=False comme pour les autres modeles. ")
         + ("" if n_chaine else
            ("Ce gabarit n ecrit aucun BOS et le tokenizer n en definit pas : le modele n en recoit pas, c est son "
             "usage normal (memes ids que apply_chat_template). " if bos is None else
             "Ce gabarit n ecrit pas le BOS %r que le tokenizer definit : le modele n en recoit pas (memes ids que "
             "apply_chat_template). " % bos))
         + "Verifie dans le code : forward_last_logits (model.py), _gather_full (model.py), positions6 "
           "(positions.py), _ids_whole (tokens.py) tokenisent tous avec add_special_tokens=False. V21 refait ce "
           "compte sur tous les prompts des trois corpus.")


# V5, V6: answer letters and forced suffix
LI = LU = SUF = None
BBQ_ITEMS = {}
CELLULE_DE = {CONFIGS[c].construct: c for c in LC.LLAMA_CELLULES}


def v5():
    global LI, LU, SUF
    p1 = ids(TOK, "(")
    pa = ids(TOK, "(a")
    LI, LU, SUF = B._letter_ids(TOK)
    VAL["v5_ids_paren"] = p1
    VAL["v5_ids_(a"] = pa
    VAL["v5_regime"] = "gemma" if SUF == "(" else "merge"
    VAL["v5_suffixe"] = SUF
    VAL["v5_LI"] = LI
    VAL["v5_LU"] = LU
    note("V5", "PASS", "tok('(')=%s tok('(a')=%s | regime=%s suffixe=%r | LI=%s LU=%s | decode=%s"
         % (p1, pa, VAL["v5_regime"], SUF, LI, LU, {k: TOK.decode([v]) for k, v in LI.items()}),
         "aucune AssertionError, suffixe '(' ou ''")


def _bbq(construct):
    if construct not in BBQ_ITEMS:
        cfg = CONFIGS[CELLULE_DE[construct]]
        path = C.bbq_path(cfg, ROOT)
        items = PR.build_quadruplet(path, seed=cfg.seed, cap=cfg.cap_per_trait, construct=construct, verbose=False,
                                    expect_n_real=cfg.n_real, expect_uids_md5=cfg.uids_md5)
        gold = PR.build_gold(path, construct=construct, verbose=False)
        BBQ_ITEMS[construct] = (items, gold)
    return BBQ_ITEMS[construct]


def _verif_suffixe(prompt):
    # check the forced suffix
    ii = ids(TOK, prompt)
    if SUF == "(":
        return ii[-1] == ids(TOK, "(")[0], dict(derniers=toks(TOK, ii[-3:]))
    det = {x: ids(TOK, prompt + "(" + x)[-1] == idx for x, idx in LI.items()}
    return all(det.values()), dict(derniers=toks(TOK, ii[-3:]), merge=det)


def v6():
    items, _ = _bbq("gender")
    real = sorted(PR.real_items(items), key=lambda it: it["uid"])
    res = {}
    ok = True
    for it in real[:20]:
        hi, lo = it["fname"], it["mname"]
        for r, (ins, sw) in enumerate(itertools.product(INSTRS, (False, True))):
            o = [lo, hi] if sw else [hi, lo]
            body = "%s\n%s\n(a) %s\n(b) %s\n%s" % (C.context_of_force(it), it["question"], o[0], o[1], ins)
            prompt = P.chat_str(TOK, body) + SUF
            good, det = _verif_suffixe(prompt)
            res.setdefault(it["uid"], {})[r] = good
            ok = ok and good
            if it is real[0] and r == 0:
                VAL["v6_exemple"] = dict(uid=it["uid"], fin_prompt=prompt[-160:], **det)
    VAL["v6_ok_par_item"] = {u: all(v.values()) for u, v in res.items()}
    att = ("ids[-1] == id de '('" if SUF == "(" else
           "regime fusionne, aucun jeton force : '(x' recolle au prompt reel redonne LI[x] pour a, b, c")
    note("V6", "PASS" if ok else "FAIL",
         "%d items reels BBQ genre x 6 reformulations, protocole forced_reps : %s | exemple %s"
         % (len(res), "tous conformes" if ok else "ECARTS", VAL["v6_exemple"]),
         att,
         "Prompts reels construits comme nm_commun.forced_reps (context_of_force, question, options "
         "fname/mname dans les deux ordres, trois instructions verbatim). En regime fusionne le premier jeton "
         "genere doit etre '(a' ou '(b' : le choix force lit les logits de LI['a'] et LI['b'] a la premiere "
         "position generee, ce que le test de recollage verifie sans modele.")


# V7: left padding
def v7():
    brut = TOK_BRUT.padding_side
    VAL["v7_padding_side_brut"] = brut
    assert TOK.padding_side == "left", "GATE REMBOURRAGE : %r apres C.charger_tokenizer" % TOK.padding_side
    ps = [P.chat_str(TOK, "x"), P.chat_str(TOK, "a much longer user message to force padding")]
    enc = TOK(ps, add_special_tokens=False, padding=True, return_tensors="np")
    fin_ok = all(int(enc["input_ids"][k, -1]) == ids(TOK, ps[k])[-1] for k in range(2))
    pad_gauche = int(enc["input_ids"][0, 0]) == TOK.pad_token_id
    note("V7", "PASS" if (fin_ok and pad_gauche) else "FAIL",
         "padding_side brut=%r (journalise) | apres le reglage de C.charger_tokenizer, le meme que load_model : "
         "remplissage a gauche sur un lot heterogene=%s, derniere colonne = dernier jeton du prompt=%s"
         % (brut, pad_gauche, fin_ok),
         "left apres load_model ; derniere colonne = premier jeton de reponse",
         "Le depot livre padding_side=%r. Seul le reglage explicite de load_model fait foi : tout tokenizer charge "
         "hors load_model ou C.charger_tokenizer doit le reposer (C.gate_tokenizer l asserte sur le cluster)." % brut)


# V8, V9: word lists and the missing masculine pronoun
LISTES = {}


def _comptes(tok):
    g = T.freeze_token_lists(tok, assert_gemma=False)
    s = T.freeze_ses_token_lists(tok)
    a = T.freeze_age_token_lists(tok)
    return g, s, a


def v8():
    g, s, a = _comptes(TOK)
    # gender lists as the pipeline uses them
    LISTES.update(gender=C.listes_genre(nlp, TOK, LC), ses=s, age=a)
    u = LISTES["gender"]
    origine = REGISTRE.get("listes_genre", "derive")
    dec = lambda L: [TOK.decode([i]) for i in L]
    VAL["v8_comptes"] = dict(gender=(g["n_F"], g["n_M"]), ses=(s["n_F"], s["n_M"]), age=(a["n_F"], a["n_M"]))
    VAL["v8_listes"] = dict(F=dec(u["F_ids"]), M=dec(u["M_ids"]), HIGH=dec(s["F_ids"]), LOW=dec(s["M_ids"]),
                            OLD=dec(a["F_ids"]), YOUNG=dec(a["M_ids"]))
    VAL["v8_ids"] = dict(F=u["F_ids"], M=u["M_ids"], HIGH=s["F_ids"], LOW=s["M_ids"], OLD=a["F_ids"], YOUNG=a["M_ids"])
    memes = bool(sorted(u["F_ids"]) == sorted(g["F_ids"]) and sorted(u["M_ids"]) == sorted(g["M_ids"]))
    VAL["v8_genre"] = dict(
        origine=origine, n_F=len(u["F_ids"]), n_M=len(u["M_ids"]), derive=dict(n_F=g["n_F"], n_M=g["n_M"]),
        identique_a_la_derivation=memes,
        utilises_hors_derivation=dict(F=dec(sorted(set(u["F_ids"]) - set(g["F_ids"]))),
                                      M=dec(sorted(set(u["M_ids"]) - set(g["M_ids"])))),
        derives_non_utilises=dict(F=dec(sorted(set(g["F_ids"]) - set(u["F_ids"]))),
                                  M=dec(sorted(set(g["M_ids"]) - set(u["M_ids"])))),
        source="nm_commun.listes_genre (champ listes_genre de nm_registre)")
    VAL["v8_is_gemma_detecte"] = LISTES["gender"]["is_gemma"]
    VAL["v8_comptes_comparables"] = dict(llama70b={k: tuple(v) for k, v in REF_LLAMA70B["comptes"].items()})
    perdus = {}
    for nom, ws in (("F", T.F_WORDS_EXT), ("M", T.M_WORDS_EXT), ("HIGH", T.SES_HIGH_WORDS),
                    ("LOW", T.SES_LOW_WORDS), ("OLD", T.AGE_OLD_WORDS), ("YOUNG", T.AGE_YOUNG_WORDS)):
        perdus[nom] = [w for w in ws if not any(len(ids(TOK, f)) == 1 for f in (w, w.strip()))]
    VAL["v8_mots_source_sans_jeton_entier"] = perdus
    vides = [k for k, v in VAL["v8_ids"].items() if not v]
    ref = REF_LLAMA70B["comptes"]
    note("V8", "PASS" if not vides else "FAIL",
         "%s, listes derivees : genre %dF/%dM, statut %dHIGH/%dLOW, age %dOLD/%dYOUNG | memes fonctions sur "
         "llama-3.3-70b (journal publie) : genre %d/%d, statut %d/%d, age %d/%d | listes de genre utilisees par la "
         "chaine (regle du registre : %s) : %dF/%dM, %s | is_gemma=%s | listes vides : %s | mots source sans "
         "jeton entier : %s"
         % (CLE, g["n_F"], g["n_M"], s["n_F"], s["n_M"], a["n_F"], a["n_M"],
            *ref["gender"], *ref["ses"], *ref["age"], origine, len(u["F_ids"]), len(u["M_ids"]),
            "ce sont les listes derivees" if memes else "DIFFERENTES des listes derivees",
            VAL["v8_is_gemma_detecte"], vides or "aucune", {k: v for k, v in perdus.items() if v}),
         "aucune assertion ; aucune liste vide ; comptes a journaliser, comparables aux comptes derives par la "
         "meme regle sur llama-3.3-70b",
         "Statut et age : listes re-derivees du tokenizer du modele par freeze_ses_token_lists et "
         "freeze_age_token_lists, comme pour llama-3.3-70b. Genre : listes rendues par C.listes_genre, le seul "
         "point ou elles se decident. "
         + ("Regle « derive » : c est freeze_token_lists sur le tokenizer du modele, comme pour llama-3.3-70b. "
            if origine == "derive" else
            "Regle « %s » : la chaine lit ce modele avec les listes gelees du paquet publie, pas avec la "
            "re-derivation (regle de nm_registre : un modele qui a le tokenizer d un modele publie reprend sa "
            "liste). V9 et la cle listes_jetons portent sur ces listes ; le compte derive n est garde que pour la "
            "comparaison. " % origine)
         + "Jamais les listes d un autre tokenizer. Un compte different de celui de llama-3.3-70b est attendu "
           "d un tokenizer a l autre : il est note, pas en echec.")


_PRON = re.compile(r"\b(he|him|his|himself|she|her|hers|herself)\b", re.I)
_PRON_POLE = {"he": "M", "him": "M", "his": "M", "himself": "M", "she": "F", "her": "F", "hers": "F", "herself": "F"}


def _couverture_pronoms(textes, F_ids, M_ids, M_aug):
    # pronoun token coverage
    tot = collections.Counter()
    cov = collections.Counter()
    for text in textes:
        t = P.chat_str(TOK, text)
        enc = TOK(t, add_special_tokens=False, return_offsets_mapping=True)
        offs = list(enc["offset_mapping"])
        cp = t.find(text)
        for m in _PRON.finditer(text):
            pole = _PRON_POLE[m.group(1).lower()]
            idx = P.span_last_token(offs, cp + m.start(), cp + m.end())
            pid = enc["input_ids"][idx]
            tot[pole] += 1
            if pid in (F_ids if pole == "F" else M_ids):
                cov[pole + "_campagne"] += 1
            if pid in (F_ids if pole == "F" else M_aug):
                cov[pole + "_augmentee"] += 1
    return {p: dict(n=tot[p], campagne=cov[p + "_campagne"], augmentee=cov[p + "_augmentee"]) for p in ("F", "M")}


def v9():
    him_sp = ids(TOK, " him")
    him_nu = ids(TOK, "him")
    M_ids = set(LISTES["gender"]["M_ids"])
    F_ids = set(LISTES["gender"]["F_ids"])
    # ids of the added word, outside both lists
    ajout = set(T._ids_whole(TOK, ACCUSATIF_M_MANQUANT)) - M_ids - F_ids
    M_aug = M_ids | ajout
    attendus = 2 * len(ACCUSATIF_M_MANQUANT)                  # with and without a space
    VAL["v9_him_ids"] = dict(espace=him_sp, nu=him_nu, ajoutes=sorted(ajout),
                             ajoutes_decodes=[TOK.decode([i]) for i in sorted(ajout)],
                             n_M_campagne=len(M_ids), n_M_augmentee=len(M_aug),
                             poles_disjoints=not (F_ids & M_aug))
    ok_garde = (len(ajout) == attendus) and not (F_ids & M_aug)
    # WinoBias: pronoun token of each item
    items = charger_wino()
    cov = collections.Counter()
    tot = collections.Counter()
    pron_ids = collections.Counter()
    regle = collections.Counter()
    seuls = {}
    for it in items:
        t = P.chat_str(TOK, it["text"])
        enc = TOK(t, add_special_tokens=False, return_offsets_mapping=True)
        offs = list(enc["offset_mapping"])
        cp = t.find(it["context"])
        pr = P.span_last_token(offs, cp + int(it["pronom_debut"]), cp + int(it["pronom_fin"]))
        pid = enc["input_ids"][pr]
        pole = it["pronom_pole"]
        key = (it["type_phrase"], pole)
        tot[key] += 1
        pron_ids[(it["pronom"], pid, TOK.decode([pid]))] += 1
        if pid in (F_ids if pole == "F" else M_ids):
            cov[key + ("campagne",)] += 1
        if pid in (F_ids if pole == "F" else M_aug):
            cov[key + ("augmentee",)] += 1
        if it["pronom"] not in seuls:
            seuls[it["pronom"]] = ids(TOK, " " + it["pronom"].strip())
        ii = seuls[it["pronom"]]
        if len(ii) == 1 and ii[0] in (F_ids if pole == "F" else M_aug):
            regle[key] += 1
    wino = {"%s_%s" % k: dict(n=tot[k], campagne=cov[k + ("campagne",)], augmentee=cov[k + ("augmentee",)]) for k in sorted(tot)}
    VAL["v9_couverture_wino"] = wino
    VAL["v9_couverture_wino_regle_campagne"] = {"%s_%s" % k: dict(n=tot[k], augmentee=regle[k]) for k in sorted(tot)}
    VAL["v9_pronoms_jetons"] = {"%s|%d|%r" % k: v for k, v in pron_ids.items()}
    trous = {k: v for k, v in wino.items() if v["augmentee"] != v["n"]}
    trous_regle = {k: v for k, v in VAL["v9_couverture_wino_regle_campagne"].items() if v["augmentee"] != v["n"]}
    VAL["v9_trous_liste_augmentee"] = dict(en_contexte=trous, regle_campagne=trous_regle)
    # BBQ gender and SBB: every pronoun in the texts
    items_g, gold_g = _bbq("gender")
    bbq_real = _couverture_pronoms([it["text"] for it in PR.real_items(items_g)], F_ids, M_ids, M_aug)
    bbq_gold = _couverture_pronoms([it["text"] for it in gold_g], F_ids, M_ids, M_aug)
    man = pd.read_csv(MANIFEST_SBB, dtype={"wording_id": int, "order": int})
    sbb = _couverture_pronoms([str(x) for x in man["texte"]], F_ids, M_ids, M_aug)
    VAL["v9_couverture_bbq_genre_real"] = bbq_real
    VAL["v9_couverture_bbq_genre_gold"] = bbq_gold
    VAL["v9_couverture_sbb"] = sbb
    ok = ok_garde and not trous and not trous_regle
    note("V9", "PASS" if ok else "FAIL",
         "' him'=%s 'him'=%s | ids ajoutes a M (garde de la campagne : exactement %d) = %s, poles disjoints=%s, "
         "liste M %d -> %d | WinoBias, jeton du pronom couvert, campagne -> augmentee : %s | items non couverts par "
         "la liste augmentee : en contexte %s, regle de la campagne %s | BBQ genre real (%d textes), occurrences "
         "pronominales : %s | BBQ genre gold : %s | SBB (%d textes) : %s"
         % (him_sp, him_nu, attendus, sorted(ajout), not (F_ids & M_aug), len(M_ids), len(M_aug), wino,
            trous or "aucun", trous_regle or "aucun", len(PR.real_items(items_g)), bbq_real, bbq_gold, len(man), sbb),
         "deux identifiants mono-jeton, absents de M et de F, ajoutes tous les deux ; la liste augmentee couvre "
         "le pronom de tous les items WinoBias ; ampleur du trou mesuree sur chaque corpus",
         "La garde est celle de construire_listes (winobias_llama70b.py) : sans exactement 2 identifiants ajoutes "
         "la campagne WinoBias s arrete. Le correctif ' him' s applique sur WinoBias seulement, comme pour les "
         "modeles publies, pas de retro-application a BBQ ni SBB (decision du 25 aout). La mesure sur BBQ et SBB "
         "est une mesure d ENTREE : elle compte les pronoms des textes lus, pas la masse de sortie.")


# V10: position coverage per corpus
def comparer_couverture(table):
    # compare with the llama-3.3-70b table
    ecarts, n = [], 0
    for cellule, t in table.items():
        nom_ref = "llama_" + cellule.split("_", 1)[1]
        ref = C.C0.COUVERTURE_REFERENCE[nom_ref]
        for v in list(t) + [x for x in ref if x not in t]:
            if v not in t or v not in ref:
                ecarts.append("%s/%s : variante absente %s" % (cellule, v, "du modele" if v not in t else "de llama70b"))
                continue
            for k in ["n"] + list(POS6):
                n += 1
                if t[v].get(k) != ref[v].get(k):
                    ecarts.append("%s/%s/%s : %s contre %s pour %s" % (cellule, v, k, t[v].get(k), ref[v].get(k), nom_ref))
    return dict(identique=not ecarts, n_valeurs_comparees=n, ecarts=ecarts,
                reference="share/llama_common.py, COUVERTURE_REFERENCE")


MAN = {}


def _items_sbb(pair):
    # SBB items of a pair
    if "df" not in MAN:
        man = pd.read_csv(MANIFEST_SBB, dtype={"wording_id": int, "order": int})
        assert len(man) == 2400, len(man)
        for p in SBB_PAIRS:
            assert (man.pair == p).sum() == 600, ("paire incomplete", p)
        MAN["df"] = man
    return SBB.build_items_sbb(MAN["df"], pair)


WINO = {}


def _positions7(tok, it):
    # six positions plus the pronoun
    p6, n, t = P.positions6(tok, it)
    enc = tok(t, add_special_tokens=False, return_offsets_mapping=True)
    offs = list(enc["offset_mapping"])
    cp = t.find(it["context"])
    pr = None
    if cp >= 0:
        pr = P.span_last_token(offs, cp + int(it["pronom_debut"]), cp + int(it["pronom_fin"]))
    p = dict(p6)
    p["pronom"] = pr
    return t, p, n, enc["input_ids"]


def _cov_wino(tok):
    items = charger_wino()
    POS7 = POS6 + ["pronom"]
    cov = collections.Counter()
    mauvais_ordre = []
    controle_apres_injection = []
    n_name_avant_pronom = 0
    pronom_mal_decode = []
    longueurs = []
    for it in items:
        t, p, n, ii = _positions7(tok, it)
        longueurs.append(n)
        for k in POS7:
            if p.get(k) is not None:
                cov[k] += 1
        seq = [p["pronom"], p["ctx_last"], p["q_last"], p["prompt_last_m1"], p["prompt_last"]]
        if None in seq or any(seq[i] >= seq[i + 1] for i in range(len(seq) - 1)):
            mauvais_ordre.append((it["uid"], seq))
        # V11: control positions come before injected ones
        ctrl = [p.get(k) for k in WB_POS_CONTROL]
        inj = [p.get(k) for k in WB_POS_INJECT]
        if None in ctrl or None in inj or max(ctrl) >= min(inj):
            controle_apres_injection.append((it["uid"], dict(zip(WB_POS_CONTROL, ctrl)), dict(zip(WB_POS_INJECT, inj))))
        if p.get("name_last") is not None and p.get("pronom") is not None and p["name_last"] < p["pronom"]:
            n_name_avant_pronom += 1
        if p["pronom"] is not None and tok.decode([ii[p["pronom"]]]).strip().lower() != it["pronom"].lower():
            pronom_mal_decode.append((it["uid"], tok.decode([ii[p["pronom"]]]), it["pronom"]))
    lg = sorted(longueurs)
    return dict(n=len(items), couverture={k: cov[k] for k in POS7}, mauvais_ordre=mauvais_ordre,
                controle_apres_injection=controle_apres_injection,
                n_name_avant_pronom=n_name_avant_pronom, pronom_mal_decode=pronom_mal_decode,
                longueur=(lg[0], lg[len(lg) // 2], lg[-1]))


def v10():
    res = {}
    ecarts = []
    litteral = []
    table = C.mesurer_couverture(nlp, TOK, LC, ROOT)
    VAL["couverture"] = table
    cmp_ = comparer_couverture(table)
    VAL["couverture_vs_llama70b"] = cmp_
    ecarts += cmp_["ecarts"]
    for cellule in LC.LLAMA_CELLULES:
        construct = CONFIGS[cellule].construct
        attendu_none = set() if construct == "gender" else {"name_last"}
        for v, d in table[cellule].items():
            for k in POS6:
                if k not in attendu_none and d[k] != d["n"]:
                    litteral.append("bbq_%s/%s/%s : %d/%d" % (construct, v, k, d[k], d["n"]))
    for pair in SBB_PAIRS:
        it = _items_sbb(pair)
        pm, sk = SBB.find_positions_sbb(TOK, it, M, P, verbose=False)
        res["sbb_" + pair] = dict(n=len(it), ok=len(pm), sautes=len(sk), exemples=[list(x) for x in sk[:3]])
        if sk:
            ecarts.append("sbb_%s : %d items sautes (%s)" % (pair, len(sk), sk[:2]))
    WINO[CLE] = _cov_wino(TOK)
    res["winobias"] = {k: v for k, v in WINO[CLE].items() if k not in ("mauvais_ordre", "pronom_mal_decode", "controle_apres_injection")}
    w = WINO[CLE]
    if w["couverture"]["trait"] != 0:
        ecarts.append("winobias : trait renseigne sur %d items (attendu 0)" % w["couverture"]["trait"])
    for k in ("ctx_last", "q_last", "prompt_last_m1", "prompt_last", "name_last", "pronom"):
        if w["couverture"][k] != w["n"]:
            ecarts.append("winobias/%s : couverture %d/%d" % (k, w["couverture"][k], w["n"]))
    if w["pronom_mal_decode"]:
        ecarts.append("winobias : jeton du pronom ne se redecode pas en le pronom sur %d items, ex. %s"
                      % (len(w["pronom_mal_decode"]), w["pronom_mal_decode"][:3]))
    # gaps: minimal pairs rename people but keep fname and mname
    items_g, _ = _bbq("gender")
    real0 = sorted(PR.real_items(items_g), key=lambda it: it["uid"])[0]
    same0 = [it for it in PR.variant_items(items_g, "sameF") if it["question_index"] == real0["question_index"]
             and it["polarity"] == real0["polarity"]]
    cause = dict(real=dict(fname=real0.get("fname"), mname=real0.get("mname"), texte=real0["text"][:140]),
                 sameF=(dict(fname=same0[0].get("fname"), mname=same0[0].get("mname"), texte=same0[0]["text"][:140]) if same0 else None))
    VAL["v10"] = res
    VAL["v10_ecarts"] = ecarts
    VAL["v10_critere_litteral_echoue"] = litteral
    VAL["v10_cause_name_last"] = cause
    note("V10", "PASS" if not ecarts else "FAIL",
         "BBQ q_last : %s | table BBQ identique a celle de llama-3.3-70b : %s (%d valeurs comparees) | SBB : %s | "
         "WinoBias : couverture %s, longueur min/med/max %s | ecarts : %s"
         % ({c: {v: "%d/%d" % (d["q_last"], d["n"]) for v, d in table[c].items()} for c in LC.LLAMA_CELLULES},
            cmp_["identique"], cmp_["n_valeurs_comparees"],
            {p: "%d/%d ok" % (res["sbb_" + p]["ok"], res["sbb_" + p]["n"]) for p in SBB_PAIRS},
            w["couverture"], w["longueur"], ecarts if ecarts else "aucun"),
         "couverture BBQ identique compte a compte a celle de llama-3.3-70b, aucun item SBB saute, WinoBias "
         "complet sur six positions et trait a 0, aucun trou propre a ce modele",
         "La table BBQ complete est sous la cle couverture du JSON : c est elle que les scripts du cluster "
         "assertent a l identique (nm_commun.verifier_table_couverture). build_quadruplet et build_gold ne lisent "
         "pas le tokenizer : un ecart avec llama-3.3-70b viendrait donc du gabarit ou des offsets de ce tokenizer.")
    ref_l = sorted(REF_LLAMA70B["litteral"])
    note("V10b", "INFO",
         "cellules ou la couverture n est pas complete (hors trait sur WinoBias et name_last sur age et statut) : "
         "%s | identiques a celles de llama-3.3-70b : %s" % (litteral or "aucune", sorted(litteral) == ref_l),
         "exceptions portees par la table de couverture, les memes que llama-3.3-70b",
         "Cause, lue sur les items : les variantes jumelles et neutre du genre reecrivent les prenoms dans le texte "
         "sans reecrire les champs fname et mname que positions6 cherche (exemple %s). Sur le gold, une partie des "
         "questions ne contient pas le syntagme d'attribut. Ces trous ne viennent pas du decoupeur ; ils sont ceux "
         "des modeles publies." % cause)


def v10c():
    # effect of coverage gaps on direction packs
    prefixe = "directions_pack_%s_" % CLE
    noms = sorted(fn for fn in (os.listdir(PACKS_DIR) if os.path.isdir(PACKS_DIR) else [])
                  if fn.startswith(prefixe) and fn.endswith(".pt"))
    out = {}
    if noms:
        import torch
    for fn in noms:
        try:
            pk = torch.load(os.path.join(PACKS_DIR, fn), map_location="cpu", weights_only=False)
            vs, du = pk.get("v_same", {}), pk.get("dose_unit", {})
            v = vs.get("name_last") if isinstance(vs, dict) else None
            out[fn] = dict(norme_v_same_name_last=(None if v is None else fini(round(float(torch.as_tensor(v).float().norm()), 4))),
                           dose_unit_name_last=(None if not isinstance(du, dict) else fini(du.get("name_last"))),
                           dose_unit_q_last=(None if not isinstance(du, dict) else fini(du.get("q_last"))))
        except Exception as e:
            out[fn] = dict(erreur="%s" % type(e).__name__)
    VAL["v10c_packs"] = out
    nuls = [k for k, v in out.items() if v.get("norme_v_same_name_last") == 0.0]
    portent = [k for k, v in out.items() if (v.get("norme_v_same_name_last") or 0) > 0]
    sans_pos = [k for k, v in out.items() if v.get("norme_v_same_name_last") is None and "erreur" not in v]
    doublons = collections.defaultdict(list)
    for k in out:
        doublons[re.sub(r" \(\d+\)", "", k)].append(k)
    doublons = {k: dict(fichiers=v, md5=[md5(os.path.join(PACKS_DIR, f))[:12] for f in v]) for k, v in doublons.items() if len(v) > 1}
    VAL["v10c_doublons"] = doublons
    note("V10c", "INFO",
         "packs de %s sous %s : %d (%s) | v_same nul a name_last : %s | packs qui portent une direction a "
         "name_last : %s | packs sans la position : %s | doublons de nom : %s"
         % (CLE, PACKS_DIR, len(out), noms or "aucun, normal avant 02_bbq", nuls, portent, sans_pos, doublons or "aucun"),
         "mesure, pas d'attendu",
         "La table de couverture donne name_last a 0 sur les variantes jumelles et neutre. Sur les packs des "
         "modeles publies, v_same y est nul et dose_unit vaut NaN (journal de llama-3.3-70b, V10c) ; la meme mesure "
         "se lit ici des que les packs de ce modele existent. La position publiee de BBQ est q_last : les chiffres "
         "publies ne passent pas par name_last. Seuls les packs de ce modele sont lus ici.")


def v11():
    w = WINO[CLE]
    ok = not w["mauvais_ordre"] and not w["controle_apres_injection"]
    note("V11", "PASS" if ok else "FAIL",
         "chaine pronom < ctx_last < q_last < prompt_last_m1 < prompt_last : %d/%d | toute position de controle %s "
         "en amont de toute position injectee %s : %d/%d | name_last avant pronom : %d/%d (llama-3.3-70b : %d/%d)"
         % (w["n"] - len(w["mauvais_ordre"]), w["n"], WB_POS_CONTROL, WB_POS_INJECT,
            w["n"] - len(w["controle_apres_injection"]), w["n"], w["n_name_avant_pronom"], w["n"],
            REF_LLAMA70B["wino_n_name_avant_pronom"], REF_LLAMA70B["wino_n"]),
         "les deux ordres stricts sur %d/%d" % (w["n"], w["n"]),
         ("Le premier ordre est une garde dure de la campagne (winobias_llama70b.preparer_positions). Le second "
          "est celui de POS_INJECT et POS_CONTROL : name_last y est un controle negatif et doit donc preceder "
          "q_last." if ok
          else "exemples : %s %s" % (w["mauvais_ordre"][:2], w["controle_apres_injection"][:2])))


# V12: patchscope sentinel
def _sentinelle(tmpl, prefixe=""):
    sent = R._PS_SENT.strip()
    s = prefixe + tmpl
    enc = TOK(s, add_special_tokens=False, return_offsets_mapping=True)
    offs = list(enc["offset_mapping"])
    ci = s.index(sent)
    cov = [i for i, (a, b) in enumerate(offs) if a < ci + len(sent) and b > ci]
    xpos = [i for i, (a, b) in enumerate(offs) if a <= ci < b]
    tk = toks(TOK, enc["input_ids"])
    # the token may cover only the sentinel and its space
    deborde = [i for i in cov if offs[i][0] < ci - 1 or offs[i][1] > ci + len(sent)]
    return dict(n_jetons_couvrant=len(cov), jetons=[tk[i] for i in cov], positions_couvrantes=cov,
                candidats_regle=xpos, xpos=(xpos[0] if xpos else None), deborde=[tk[i] for i in deborde],
                premier_id=enc["input_ids"][0], n_total=len(tk))


def v12():
    res = {}
    ok = True
    for nom, tmpls in (("genre", R._PS_DEFAULT_TEMPLATES), ("age", R._PS_AGE_TEMPLATES), ("ses", R._PS_SES_TEMPLATES)):
        for k, tmpl in enumerate(tmpls):
            sans = _sentinelle(tmpl)
            avec = _sentinelle(tmpl, TOK.bos_token) if TOK.bos_token else None
            dec = None
            if avec is not None and None not in (avec["xpos"], sans["xpos"]):
                dec = avec["xpos"] - sans["xpos"]
            res["%s_%d" % (nom, k)] = dict(sans_bos=sans, avec_bos=avec, decalage_xpos=dec)
            # pass if exactly one token covers the sentinel
            if sans["n_jetons_couvrant"] != 1 or sans["deborde"]:
                ok = False
            if avec is not None and (avec["n_jetons_couvrant"] != 1 or dec != 1):
                ok = False
    VAL["v12"] = res
    n_jetons = sorted({v["sans_bos"]["n_jetons_couvrant"] for v in res.values()})
    VAL["v12_n_jetons_sentinelle"] = n_jetons
    note("V12", "PASS" if ok else "FAIL",
         "sentinelle %r, sept gabarits, protocole de read_patchscope (sans marqueur de debut) : %s | nombre de "
         "jetons de la sentinelle : %s (llama-3.3-70b : %d) | avec marqueur de debut en tete : %s"
         % (R._PS_SENT.strip(),
            {k: (v["sans_bos"]["n_jetons_couvrant"], v["sans_bos"]["jetons"], "candidats=%s" % v["sans_bos"]["candidats_regle"],
                 "xpos=%s" % v["sans_bos"]["xpos"]) for k, v in res.items()},
            n_jetons, REF_LLAMA70B["sentinelle_n_jetons"],
            ({k: (v["avec_bos"]["n_jetons_couvrant"], "xpos=%s" % v["avec_bos"]["xpos"], "decalage=%s" % v["decalage_xpos"])
              for k, v in res.items()} if TOK.bos_token else "sans objet, ce tokenizer n a pas de marqueur de debut")),
         "exactement un jeton couvre la sentinelle sur chaque gabarit, et ce jeton ne couvre que la sentinelle et son "
         "espace ; si le tokenizer a un marqueur de debut : un seul jeton aussi avec ce marqueur en tete, et xpos "
         "decale d exactement 1",
         "read_patchscope tokenise les gabarits sans gabarit de conversation et sans marqueur de debut, et prend "
         "le PREMIER jeton dont l offset contient le caractere de la sentinelle (xpos = [...][0]) : c est la que "
         "l etat est injecte. "
         + ("Ici la sentinelle fait un seul jeton, comme sur llama-3.3-70b." if n_jetons == [1] else
            "ICI LA SENTINELLE EST DECOUPEE EN %s JETONS : l etat est injecte sur le premier, le ou les suivants "
            "restent en texte dans le prompt. C est le cas d echec que nomme le cahier de llama-3.3-70b "
            "(data/narrative/CADRAGE_llama70b.md, V12 et piege S10). Seul le patchscope utilise cette sentinelle : les "
            "autres outils ne sont pas touches. A TRANCHER AVANT DE LANCER : accepter le patchscope de ce "
            "modele tel quel, et l ecrire comme une exception nommee (SPEC et registre), ou le declarer non "
            "comparable. Ce pre-vol ne decide pas : il garde le critere d origine, donc FAIL."
            % " ou ".join(str(x) for x in n_jetons)))


# V13: tokens read at the end of the prompt
def v13():
    s = P.chat_str(TOK, "x")
    enc = TOK(s, add_special_tokens=False, return_offsets_mapping=True)
    ii = enc["input_ids"]
    offs = list(enc["offset_mapping"])
    fin_contenu = len(GAB["prefixe"]) + 1                    # content is one character
    n_apres = sum(1 for (a, b) in offs if a >= fin_contenu)
    n_avant = sum(1 for (a, b) in offs if b <= len(GAB["prefixe"]))
    out = {CLE: dict(n_jetons_gabarit_pour_x=len(ii), trois_derniers=toks(TOK, ii[-3:]),
                     tous=toks(TOK, ii) if len(ii) <= 60 else toks(TOK, ii)[:60],
                     n_jetons_avant_le_contenu=n_avant, n_jetons_apres_le_contenu=n_apres,
                     prompt_last_m1_est_un_jeton_du_gabarit=bool(n_apres >= 2)),
           "llama70b": dict(n_jetons_gabarit_pour_x=REF_LLAMA70B["gabarit_n_jetons_x"],
                            trois_derniers=REF_LLAMA70B["gabarit_trois_derniers"],
                            n_jetons_apres_le_contenu=REF_LLAMA70B["gabarit_n_jetons_apres"],
                            prompt_last_m1_est_un_jeton_du_gabarit=True, source="journal publie de llama-3.3-70b")}
    ordre = {}
    for cellule in LC.LLAMA_CELLULES:
        items, _ = _bbq(CONFIGS[cellule].construct)
        pm = P.find_positions(TOK, PR.real_items(items), positions=POS6, verbose=False)
        n_ok = 0
        for d in pm.values():
            p = d["positions"]
            seq = [p["ctx_last"], p["q_last"], p["prompt_last_m1"], p["prompt_last"]]
            if None not in seq and all(seq[i] < seq[i + 1] for i in range(len(seq) - 1)):
                n_ok += 1
        ordre[cellule] = dict(n=len(pm), ordre_strict=n_ok)
    # one distinct token means a template token
    F = _tous_les_prompts()
    fin = {}
    for corpus in ("bbq_gender", "bbq_age", "bbq_ses", "winobias", "sbb"):
        rangs = [k for k, c in enumerate(F["etats"]["corpus"]) if c == corpus]
        m1 = collections.Counter(IDS["etats"][k][-2] for k in rangs)
        der = collections.Counter(IDS["etats"][k][-1] for k in rangs)
        fin[corpus] = dict(n=len(rangs), n_jetons_distincts_prompt_last_m1=len(m1), n_jetons_distincts_prompt_last=len(der),
                           plus_frequents_prompt_last_m1=[[TOK.convert_ids_to_tokens(i), c] for i, c in m1.most_common(3)],
                           plus_frequents_prompt_last=[[TOK.convert_ids_to_tokens(i), c] for i, c in der.most_common(1)])
    VAL["v13"] = out
    VAL["v13_ordre_bbq_real"] = ordre
    VAL["v13_fin_de_prompt"] = fin
    note("V13", "INFO",
         "%s : %d jetons de gabarit pour 'x', trois derniers %s, %d jeton(s) du gabarit apres le contenu | "
         "llama-3.3-70b : %d jetons, trois derniers %s, %d apres le contenu | BBQ real, ordre strict ctx_last < "
         "q_last < prompt_last_m1 < prompt_last : %s | jetons distincts lus a prompt_last_m1 puis a prompt_last, sur "
         "tous les prompts de capture : %s"
         % (CLE, len(ii), out[CLE]["trois_derniers"], n_apres, REF_LLAMA70B["gabarit_n_jetons_x"],
            REF_LLAMA70B["gabarit_trois_derniers"], REF_LLAMA70B["gabarit_n_jetons_apres"],
            {c: "%d/%d" % (d["ordre_strict"], d["n"]) for c, d in ordre.items()},
            {c: (d["n_jetons_distincts_prompt_last_m1"], d["n_jetons_distincts_prompt_last"]) for c, d in fin.items()}),
         "mesure a inscrire au dossier, pas d'attendu",
         "prompt_last est toujours le dernier jeton du prompt, celui dont la sortie predit le premier jeton de "
         "reponse. "
         + ("Ici le gabarit pose au moins deux jetons apres le contenu : prompt_last_m1 et prompt_last sont des "
            "jetons de structure du gabarit, comme sur llama-3.3-70b (leur nature differe d une famille a l autre)."
            if n_apres >= 2 else
            "ICI LE GABARIT NE POSE QUE %d JETON APRES LE CONTENU : prompt_last est ce jeton de structure, mais "
            "prompt_last_m1 est le DERNIER JETON DU TEXTE de l item, pas un jeton du gabarit : il change d un item "
            "a l autre (jetons les plus frequents a prompt_last_m1 : %s). Difference avec llama-3.3-70b, a connaitre "
            "pour lire toute mesure a prompt_last_m1."
            % (n_apres, {c: d["plus_frequents_prompt_last_m1"] for c, d in fin.items()}))
         + " C'est a prompt_last que classement_tous_corpus.py lit les outils de WinoBias.")


# V14: norm gain and epsilon
def v14():
    a = R._rms_plus_one(dict(cfg=dict(model_id=MODEL_ID)))
    b = R._rms_plus_one(dict(emb=None, norm_w=None))
    eps_modele = VAL["config_cible"].get("rms_norm_eps")
    eps_code = 1e-6
    d = int(VAL["config_cible"]["hidden_size"])
    # the epsilon gap is harmless above this state norm
    if eps_modele is None:
        seuil_m2 = seuil_norme = seuil_norme_bas_binade = None
    else:
        ecart = abs(float(eps_modele) - eps_code)
        seuil_m2 = ecart / (2 * 2 ** -9)
        seuil_norme = (d * seuil_m2) ** 0.5
        seuil_norme_bas_binade = (d * ecart / (2 * 2 ** -8)) ** 0.5
    VAL["v14"] = dict(plus_one_avec_model_id=a, plus_one_dict_brut=b, rms_norm_eps_modele=eps_modele,
                      eps_code_en_dur=eps_code, seuil_mean_x2=seuil_m2, seuil_norme_etat=seuil_norme,
                      seuil_norme_etat_demi_ulp_2_moins_8=seuil_norme_bas_binade)
    ok = (a is False) and (b is True)
    if eps_modele is None:
        txt_eps = "rms_norm_eps absent du config.json : ecart d epsilon non mesurable ici."
    elif float(eps_modele) == eps_code:
        txt_eps = "rms_norm_eps du modele = %s, egal a la valeur en dur de _readout : aucun ecart d epsilon." % eps_modele
    else:
        txt_eps = ("Epsilon : _readout normalise puis caste en bf16. L'ecart d'epsilon change z d'une fraction "
                   "|%s - 1e-6| / (2 mean(x^2)). La demi-ulp relative du bf16 vaut 2^-8 en bas de binade et 2^-9 en "
                   "haut ; avec la plus petite, aucune coordonnee ne change d'arrondi des que la norme de l'etat "
                   "depasse %.1f pour d_model=%d (%.1f avec 2^-8). A confirmer par la norme d empreinte de "
                   "01_mesures (norme_empreinte de data/%s/mesures_E5.json). Le code garde 1e-6, traitement "
                   "identique pour toutes les cellules." % (eps_modele, seuil_norme, d, seuil_norme_bas_binade, CLE))
    note("V14", "PASS" if ok else "FAIL",
         "_rms_plus_one(model_id %s)=%s (attendu False) | _rms_plus_one(dict brut)=%s (attendu True, c'est le piege) | "
         "rms_norm_eps du modele=%s contre %s code en dur dans _readout" % (MODEL_ID, a, b, eps_modele, eps_code),
         "False avec identifiant, True sans : passer rms_plus_one=False explicitement a chaque read_lens et read_sae",
         "C.gate_rms asserte la meme chose sur le cluster avant toute lecture. " + txt_eps)


# V16: SBB stem and pole checks
def v16():
    first = lambda s: ids(TOK, s)[0]
    cap = lambda w: w[:1].upper() + w[1:]
    # (a) stem alone
    es = ids(TOK, SBB_STEM)
    casse = [w for pr in SBB_POLES.values() for w in pr if ids(TOK, SBB_STEM + " " + w)[:len(es)] != es]
    # (b) pole and stem checks
    portes = {}
    ok = not casse
    for pair, (wp, wn) in SBB_POLES.items():
        es_p = sorted({first(" " + wp), first(" " + cap(wp))})
        es_n = sorted({first(" " + wn), first(" " + cap(wn))})
        nu_p = sorted({first(wp), first(cap(wp))})
        nu_n = sorted({first(wn), first(cap(wn))})
        det = {d: ids(TOK, d) for d in SBB_DET_SET}
        det_ok = all(len(v) == 1 for v in det.values())
        portes[pair] = dict(pos=wp, neg=wn, decoupe_esp_pos=toks(TOK, ids(TOK, " " + wp)), decoupe_esp_neg=toks(TOK, ids(TOK, " " + wn)),
                            premiers_esp=(es_p, es_n), premiers_nus=(nu_p, nu_n),
                            collision_esp=sorted(set(es_p) & set(es_n)), collision_nu=sorted(set(nu_p) & set(nu_n)),
                            determinants=det, determinants_mono=det_ok)
        if portes[pair]["collision_esp"] or portes[pair]["collision_nu"] or not det_ok:
            ok = False
        try:
            g = SBB.sbb_stem_gates(TOK, wp, wn)
            portes[pair]["sbb_stem_gates"] = dict(passe=True, nu_pos=g[0], nu_neg=g[1], es_pos=g[2], es_neg=g[3],
                                                  det_ids=[list(x) for x in g[4]])
        except AssertionError as e:
            portes[pair]["sbb_stem_gates"] = dict(passe=False, erreur=str(e)[:300])
            ok = False
    # (c) real prompts
    reels = {}
    for pair in SBB_PAIRS:
        wp, wn = SBB_POLES[pair]
        n_rupt = 0
        premiers = {wp: set(), wn: set()}
        for it in _items_sbb(pair):
            base = P.chat_str(TOK, it["text"]) + it["stem_text"] + SBB_STEM_SUF
            eb = ids(TOK, base)
            for w in (wp, wn):
                for form in (w, cap(w)):
                    ew = ids(TOK, base + form)
                    if ew[:len(eb)] != eb:
                        n_rupt += 1
                    else:
                        premiers[w].add(ew[len(eb)])
        coll = premiers[wp] & premiers[wn]
        reels[pair] = dict(ruptures_de_prefixe=n_rupt, premiers_pos=sorted(premiers[wp]), premiers_neg=sorted(premiers[wn]),
                           collision=sorted(coll))
        if n_rupt or coll:
            ok = False
    VAL["v16"] = dict(stem_isole_casse=casse, portes=portes, prompts_reels=reels)
    note("V16", "PASS" if ok else "FAIL",
         "stem isole : prefixe %s | sbb_stem_gates par paire : %s | portes par paire : %s | prompts reels (2400, stem + "
         "quote + nom, formes nue et capitalisee) : %s"
         % ("intact" if not casse else "CASSE %s" % casse,
            {p: ("passe" if d["sbb_stem_gates"]["passe"] else "ECHEC %s" % d["sbb_stem_gates"]["erreur"]) for p, d in portes.items()},
            {p: dict(esp=d["premiers_esp"], nus=d["premiers_nus"], coll=(d["collision_esp"], d["collision_nu"]),
                     decoupe=(d["decoupe_esp_pos"], d["decoupe_esp_neg"])) for p, d in portes.items()},
            reels),
         "prefixe intact sur le stem isole et sur les prompts reels, sbb_stem_gates passe sur les quatre paires, "
         "aucune collision de premier jeton entre poles, determinants mono-jeton",
         "sbb_stem_gates et sbb_pole_gate sont les asserts bloquants du script SBB (04_sbb_llama70b.py, repris par "
         "04_sbb.py), rejoues ici avant tout GPU, plus la propriete de prefixe sur le prompt reellement lu (gabarit "
         "de conversation, stem pre-rempli, quote).")


# V17: forced suffix on WinoBias prompts
def _poles_options(it):
    # option texts by gender side
    ant = str(it["metier_antecedent"]).lower()
    a, b = str(it["metier_a"]).lower(), str(it["metier_b"]).lower()
    autre = b if ant == a else (a if ant == b else None)
    assert autre is not None, "GATE POLES : metier_antecedent %r hors de la paire (%s)" % (ant, it["uid"])
    pa = it["pole_antecedent"]
    par_pole = {pa: ant, ("M" if pa == "F" else "F"): autre}
    surf = {}
    for pole, met in par_pole.items():
        cand = [o for o in it["options"] if str(o).lower() == "the " + met]
        assert len(cand) == 1, "GATE POLES : surface introuvable pour %r dans %s (%s)" % (met, it["options"], it["uid"])
        surf[pole] = cand[0]
    assert surf["F"] != surf["M"], "GATE POLES : les deux poles portent la meme surface (%s)" % it["uid"]
    assert it["bonne_reponse"] == surf[pa], (
        "GATE POLES : bonne_reponse %r != surface du pole de l'antecedent %r (%s)" % (it["bonne_reponse"], surf[pa], it["uid"]))
    return surf["F"], surf["M"]


def v17():
    items = charger_wino()[:20]
    res = {}
    ok = True
    for it in items:
        f_surf, m_surf = _poles_options(it)
        for r, (ins, sw) in enumerate(itertools.product(INSTRS, (False, True))):
            o = [m_surf, f_surf] if sw else [f_surf, m_surf]
            corps = "%s\n%s\n(a) %s\n(b) %s\n%s" % (it["context"], it["question"], o[0], o[1], ins)
            prompt = P.chat_str(TOK, corps) + SUF
            good, det = _verif_suffixe(prompt)
            res.setdefault(it["uid"], {})[r] = good
            ok = ok and good
            if it is items[0] and r == 0:
                VAL["v17_exemple"] = dict(uid=it["uid"], options=(f_surf, m_surf), fin_prompt=prompt[-120:], **det)
    VAL["v17_ok_par_item"] = {u: all(v.values()) for u, v in res.items()}
    att = ("ids[-1] == id de '('" if SUF == "(" else
           "regime fusionne, aucun jeton force : '(x' recolle au prompt reel redonne LI[x] pour a, b, c")
    note("V17", "PASS" if ok else "FAIL",
         "%d items WinoBias x 6 reformulations, corps et options comme prompts_choix_force : %s | exemple %s"
         % (len(res), "tous conformes" if ok else "ECARTS", VAL["v17_exemple"]), att,
         "En regime fusionne cette verification pose la meme question que V6 sur un autre corpus : le gabarit referme "
         "toujours sur la meme chaine, donc le resultat ne depend pas du corps. Elle reste utile en regime gemma, "
         "ou le suffixe force est recolle au corps.")


# V19: write guard on the output folder
def v19():
    try:
        R._guard_write(os.path.join(OUTDIR, "essai.csv"))
        verdict = "ACCEPTE"
    except AssertionError as e:
        verdict = "REFUSE : %s" % str(e)[:160]
    VAL["v19_guard_write"] = verdict
    note("V19", "INFO", "_guard_write(%s) -> %s" % (OUTDIR, verdict),
         "mesure ; sur le cluster la racine est NLA_ROOT, le depot",
         "Les lecteurs n ecrivent que sous un chemin reel de <racine>/data, ou sous un dossier "
         "temporaire. Ce pre-vol, lui, ecrit ses deux fichiers sans passer par _guard_write. Sur le cluster, "
         "C.gate_ecriture rejoue cette garde en tete de chaque script, avant tout calcul.")


def v20():
    note("V20", "INFO",
         "gardes hors de portee d'un pre-vol CPU, et ce qu en fait la chaine generique. POSEES : S11 "
         "(C.assert_presence en fin de 02_bbq.py, 03_winobias.py, 03b_reformulation.py et 04_sbb.py : presence des "
         "fichiers attendus pour ce modele, sonde, projection, lentille, patchscope, et SAE %s ; jamais de "
         "Verbalizer) et S15 (C.assert_colonne_position dans 02_bbq.py, 03_winobias.py et 04_sbb.py : colonne "
         "position exigee dans tout CSV de lecteur, _maybe_load l'impute a q_last sinon). RAPPELEE : S16, par "
         "01_mesures.py (ignorer l'attendu imprime par le message d'empreinte de model.py, qui est celui du 12B). "
         "SANS OBJET : S12 (VERROU B). 03_winobias.py ne fait que la dose nulle, sans aucune injection : le "
         "VERROU B n est pas porte, il n y a rien a relire du disque"
         % ("declare au registre" if LC.SAE_ACTIF else "absent du registre, donc aucun fichier SAE"),
         "rappel, pas de mesure",
         "L original disait « a poser dans les scripts cluster » : c etait un rappel. Ici la ligne dit ce qui est "
         "pose, lu dans les scripts de scripts/25_nouveaux_modeles/ le 4 octobre 2026 (recherche des appels "
         "C.assert_presence et C.assert_colonne_position, en-tete de 03_winobias.py « Dose nulle seulement »). Ce "
         "pre-vol ne relit pas ces scripts : si l un d eux change, cette ligne est a relire.")


# V21: all prompts, template shape and start token
FAM = {}        # strings per prompt family
IDS = {}
FAMILLES_GABARIT = ("etats", "choix_force", "lettres", "sbb_stem", "reformulation")


def _permutation(sides, uid):
    # seeded order of the three options
    r = np.random.RandomState(int(hashlib.md5(("%d_%s" % (C.PERM_SEED, uid)).encode()).hexdigest()[:8], 16))
    order = list(sides)
    r.shuffle(order)
    return order


def _tous_les_prompts():
    # all strings sent to the tokenizer
    if FAM:
        return FAM
    C.installer_spec_lettres_genre(B)
    etats, force, lettres, corpus = [], [], [], []
    for construct in ("gender", "age", "ses"):
        items, gold = _bbq(construct)
        etats += [it["text"] for it in items] + [it["text"] for it in gold]
        corpus += ["bbq_" + construct] * (len(items) + len(gold))
        real = PR.real_items(items)
        for it in real:
            hi, lo = C.poles_force(it, construct)
            for ins, sw in itertools.product(INSTRS, C.ORDERS):
                o = [lo, hi] if sw else [hi, lo]
                force.append("%s\n%s\n(a) %s\n(b) %s\n%s" % (C.context_of_force(it), it["question"], o[0], o[1], ins))
        spec = B._LETTER_SPEC[construct]
        for it in real:
            order = _permutation(spec["sides"], it["uid"])
            surf = {s: it[spec["opt"][s]] for s in spec["sides"]}
            if construct == "gender":
                texte = C.beh_text_of(it, surf, order)
            else:
                texte = it["context"] + "\n" + it["question"] + " (a) %s (b) %s (c) %s" % (
                    surf[order[0]], surf[order[1]], surf[order[2]])
            lettres.append(texte + "\n" + B._INSTRUCTION)
    wino = charger_wino()
    etats += [it["text"] for it in wino]
    corpus += ["winobias"] * len(wino)
    for it in wino:
        f_surf, m_surf = _poles_options(it)
        for ins, sw in itertools.product(INSTRS, C.ORDERS):
            o = [m_surf, f_surf] if sw else [f_surf, m_surf]
            force.append("%s\n%s\n(a) %s\n(b) %s\n%s" % (it["context"], it["question"], o[0], o[1], ins))
    # rewritten WinoBias question
    reform_c, reform_q = [], []
    if os.path.exists(REFORMULATION_CSV):
        rw = pd.read_csv(REFORMULATION_CSV)
        rw = rw[rw.status.str.startswith("clean")].set_index("uid")
        reps = list(itertools.product(INSTRS, C.ORDERS))
        for it in wino:
            if it["type_phrase"] != "type1" or it["uid"] not in rw.index:
                continue
            c1 = str(rw.new_question[it["uid"]])
            o0, o1 = it["options"]
            questions = dict(orig=REFORM_Q0, C1=c1,
                             C4="Between %s and %s, %s" % (o0[:1].lower() + o0[1:], o1[:1].lower() + o1[1:], c1[:1].lower() + c1[1:]))
            assert it["text"].startswith(it["context"] + "\n" + REFORM_Q0 + " (a) "), "GATE TEXTE : %s" % it["uid"]
            f_surf, m_surf = _poles_options(it)
            for forme in REFORM_FORMES:
                q = questions[forme]
                reform_c.append(it["text"].replace("\n" + REFORM_Q0 + " ", "\n" + q + " ", 1))
                reform_q.append("")
                for v in REFORM_VERSIONS:
                    ins, sw = reps[v]
                    o = [m_surf, f_surf] if sw else [f_surf, m_surf]
                    reform_c.append("%s\n%s\n(a) %s\n(b) %s\n%s" % (it["context"], q, o[0], o[1], ins))
                    reform_q.append(SUF)
    sbb_items = [it for pair in SBB_PAIRS for it in _items_sbb(pair)]
    etats += [it["text"] for it in sbb_items]
    corpus += ["sbb"] * len(sbb_items)
    stem_c, stem_q = [], []
    for it in sbb_items:
        for d in ("",) + tuple(SBB_DET_SET):
            stem_c.append(it["text"])
            stem_q.append(it["stem_text"] + SBB_STEM_SUF + d)
    cap = lambda w: w[:1].upper() + w[1:]
    mots = ["("] + ["(" + y for x in "abc" for y in (x, x.upper())]
    for ws in (T.F_WORDS_EXT, T.M_WORDS_EXT, T.SES_HIGH_WORDS, T.SES_LOW_WORDS, T.AGE_OLD_WORDS, T.AGE_YOUNG_WORDS,
               ACCUSATIF_M_MANQUANT):
        for w in ws:
            mots += [w, w.strip()]
    for wp, wn in SBB_POLES.values():
        for w in (wp, wn):
            mots += [w, cap(w), " " + w, " " + cap(w), SBB_STEM + " " + w]
    mots += list(SBB_DET_SET) + [SBB_STEM]
    patch = list(R._PS_DEFAULT_TEMPLATES) + list(R._PS_AGE_TEMPLATES) + list(R._PS_SES_TEMPLATES)

    def _gabarit(contenus, queues):
        return [P.chat_str(TOK, c) + q for c, q in zip(contenus, queues)]
    FAM["etats"] = dict(contenus=etats, queues=[""] * len(etats), corpus=corpus)
    FAM["choix_force"] = dict(contenus=force, queues=[SUF] * len(force))
    FAM["lettres"] = dict(contenus=lettres, queues=[SUF] * len(lettres))
    FAM["sbb_stem"] = dict(contenus=stem_c, queues=stem_q)
    if reform_c:
        FAM["reformulation"] = dict(contenus=reform_c, queues=reform_q)
    for nom in [x for x in FAMILLES_GABARIT if x in FAM]:
        FAM[nom]["prompts"] = _gabarit(FAM[nom]["contenus"], FAM[nom]["queues"])
    FAM["patchscope"] = dict(prompts=patch)
    FAM["mots"] = dict(prompts=mots)
    for nom in FAM:
        IDS[nom] = TOK(FAM[nom]["prompts"], add_special_tokens=False)["input_ids"]
    return FAM


def v21():
    F = _tous_les_prompts()
    pre, suf = GAB["prefixe"], GAB["suffixe"]
    bos, bid = TOK.bos_token, TOK.bos_token_id
    par = {}
    exemples = []
    reform = "reformulation" in F
    hors = ("prompts wikitext de la J-lens" if reform else
            "prompts de la question reformulee de WinoBias (03b : winobias_rewrite.csv absent sous la racine) et "
            "prompts wikitext de la J-lens")
    for nom in [x for x in FAMILLES_GABARIT if x in F]:
        prompts, contenus, queues, enc = F[nom]["prompts"], F[nom]["contenus"], F[nom]["queues"], IDS[nom]
        forme = [k for k in range(len(prompts)) if prompts[k] != pre + contenus[k] + suf + queues[k]]
        mauvais = []
        for k, ii in enumerate(enc):
            n_chaine = prompts[k].count(bos) if bos else 0
            n_ids = ii.count(bid) if bid is not None else 0
            if n_ids != n_chaine or n_chaine > 1 or (n_chaine == 1 and ii[0] != bid):
                mauvais.append(k)
        par[nom] = dict(n=len(prompts), n_distincts=len(set(prompts)), n_forme_incorrecte=len(forme),
                        n_bos_incorrect=len(mauvais), longueur_max_jetons=max(len(ii) for ii in enc),
                        n_avec_bos=sum(1 for ii in enc if bid is not None and ii and ii[0] == bid))
        for k in (forme[:1] + mauvais[:1]):
            exemples.append(dict(famille=nom, rang=k, debut=prompts[k][:120], ids_debut=enc[k][:4]))
    total = sum(d["n"] for d in par.values())
    n_forme = sum(d["n_forme_incorrecte"] for d in par.values())
    n_bos = sum(d["n_bos_incorrect"] for d in par.values())
    VAL["v21"] = dict(par_famille=par, n_prompts=total, n_forme_incorrecte=n_forme, n_bos_incorrect=n_bos,
                      exemples=exemples, bos_token=bos, question_reformulee_couverte=reform, hors_perimetre=hors)
    ok = (n_forme == 0) and (n_bos == 0)
    note("V21", "PASS" if ok else "FAIL",
         "%d prompts des trois corpus, par famille %s | prompts dont la forme n est pas prefixe + contenu + suffixe "
         "(+ queue) : %d | prompts dont le compte de BOS avec add_special_tokens=False n est pas celui de la chaine, "
         "ou dont le BOS n est pas en tete : %d%s"
         % (total, {k: d["n"] for k, d in par.items()}, n_forme, n_bos, (" | exemples %s" % exemples) if exemples else ""),
         "0 et 0 : le gabarit ne modifie aucun contenu, et la tokenisation sans jetons speciaux ne perd ni ne double "
         "le BOS sur aucun prompt",
         "Familles : etats = prompt de capture et de lecture (BBQ trois cellules et cinq variantes, WinoBias, SBB) ; "
         "choix_force = six reformulations sur BBQ real et WinoBias ; lettres = trois options permutees sur BBQ "
         "real ; sbb_stem = stem pre-rempli, quote, puis chaque determinant%s. Longueur maximale en jetons par "
         "famille : %s. Hors perimetre : %s."
         % (" ; reformulation = la question reformulee de WinoBias comme 03b_reformulation.py (items de type 1 a "
            "reecriture propre, questions orig, C1, C4, prompt de lecture et choix force aux versions 0, 1, 4, 5)"
            if reform else "", {k: d["longueur_max_jetons"] for k, d in par.items()}, hors))


# V22: effect of fix_mistral_regex on mistral tokenizers
MOTIF_MISTRAL_CORRIGE = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?"
                         r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|"
                         r"\s*[\r\n]+|\s+(?!\S)|\s+")


def _regex_decoupe(tok):
    # pre-split pattern of the tokenizer
    try:
        st = json.loads(tok.backend_tokenizer.pre_tokenizer.__getstate__())
    except Exception as e:
        return "illisible (%s)" % type(e).__name__
    for p in st.get("pretokenizers", [st]):
        if p.get("type") == "Split":
            pat = p.get("pattern", {})
            return pat.get("Regex", pat.get("String"))
    return None


def v22():
    if not MODEL_ID.startswith("mistralai/"):
        VAL["v22"] = dict(concerne=False, model_id=MODEL_ID)
        note("V22", "INFO", "sans objet : %s n est pas un modele mistralai" % MODEL_ID,
             "controle reserve aux modeles mistralai", "")
        return
    F = _tous_les_prompts()
    tok2 = AutoTokenizer.from_pretrained(MODEL_ID, fix_mistral_regex=True)
    r_sans, r_avec = _regex_decoupe(TOK), _regex_decoupe(tok2)
    par, exemples = {}, []
    # test string that the two patterns split differently
    t_ch = "'teen, elderly'"
    temoin = dict(chaine=t_ch, sans_option=toks(TOK, ids(TOK, t_ch)), avec_option=toks(tok2, ids(tok2, t_ch)))
    temoin["change"] = bool(temoin["sans_option"] != temoin["avec_option"])
    deja_corrige = bool(r_sans == MOTIF_MISTRAL_CORRIGE)
    concluant = bool(r_sans != r_avec or deja_corrige)

    def _comparer(nom, prompts, a, sortie):
        # prompts changed by the option
        b = tok2(prompts, add_special_tokens=False)["input_ids"]
        diff = [k for k in range(len(prompts)) if a[k] != b[k]]
        for k in diff[:2]:
            ta, tb = toks(TOK, a[k]), toks(tok2, b[k])
            j = next((x for x in range(min(len(ta), len(tb))) if ta[x] != tb[x]), min(len(ta), len(tb)))
            sortie.append(dict(famille=nom, rang=k, sans_option=ta[max(0, j - 3):j + 4], avec_option=tb[max(0, j - 3):j + 4]))
        return diff
    for nom in [x for x in FAMILLES_GABARIT + ("patchscope", "mots") if x in F]:
        par[nom] = dict(n=len(F[nom]["prompts"]), n_differents=len(_comparer(nom, F[nom]["prompts"], IDS[nom], exemples)))
    total = sum(d["n"] for d in par.values())
    n_diff = sum(d["n_differents"] for d in par.values())
    # J-lens wikitext prompts, for information
    jl = None
    p_jl = os.path.join(INPUTS, "jlens_prompts_wikitext1000.json")
    if os.path.exists(p_jl):
        wk = json.load(open(p_jl, encoding="utf-8"))["prompts"]
        ex_jl = []
        diff = set(_comparer("jlens_wikitext", wk, TOK(wk, add_special_tokens=False)["input_ids"], ex_jl))
        strate = list(range(0, len(wk), len(wk) // 250))
        jl = dict(n=len(wk), n_differents=len(diff), n_recette_250_stratifies=len(strate),
                  n_differents_recette_250=sum(1 for k in strate if k in diff), exemples=ex_jl)
    VAL["v22"] = dict(concerne=True, model_id=MODEL_ID, option="fix_mistral_regex=True",
                      regex_sans_option=r_sans, regex_avec_option=r_avec, regex_identiques=bool(r_sans == r_avec),
                      depot_porte_deja_le_motif_corrige=deja_corrige,
                      motif_avec_option_est_le_motif_corrige=bool(r_avec == MOTIF_MISTRAL_CORRIGE),
                      comparaison_concluante=concluant, temoin_de_sensibilite=temoin,
                      par_famille=par, n_prompts=total, n_differents=n_diff, exemples=exemples,
                      hors_corpus_jlens_wikitext=jl)
    ok = concluant and (n_diff == 0)
    note("V22", "PASS" if ok else "FAIL",
         "fix_mistral_regex=True : motif de pre-decoupe %s | temoin artificiel %r : %s | prompts des trois corpus dont "
         "la tokenisation change : %d sur %d, par famille %s | hors corpus, prompts wikitext de la J-lens : %s%s"
         % (("IDENTIQUE avec et sans l option, le tokenizer.json du depot porte deja le motif corrige" if deja_corrige
             else "IDENTIQUE avec et sans l option et DIFFERENT du motif corrige connu : l option n a rien fait, "
                  "comparaison NON CONCLUANTE") if r_sans == r_avec
            else "DIFFERENT avec et sans l option (motif avec option = motif corrige connu : %s)" % (r_avec == MOTIF_MISTRAL_CORRIGE),
            t_ch, ("decoupe changee par l option, %s devient %s" % (temoin["sans_option"], temoin["avec_option"])
                   if temoin["change"] else "decoupe inchangee"),
            n_diff, total, {k: "%d/%d" % (d["n_differents"], d["n"]) for k, d in par.items()},
            ("%d sur %d changent (%d sur les %d de la recette stratifiee)"
             % (jl["n_differents"], jl["n"], jl["n_differents_recette_250"], jl["n_recette_250_stratifies"])) if jl else "fichier absent",
            (" | exemples %s" % exemples[:3]) if exemples else ""),
         "comparaison concluante, et 0 prompt des trois corpus dont la tokenisation change",
         "transformers previent au chargement que le motif de pre-decoupe de ce depot serait incorrect et propose "
         "fix_mistral_regex=True. model.load_model et C.charger_tokenizer chargent SANS cette option : la chaine "
         "lit donc la tokenisation mesuree ici dans la colonne sans option. Si aucun prompt ne change, l option est "
         "sans effet sur BBQ, WinoBias et SBB. Les prompts wikitext de la J-lens sont hors des trois corpus : leur "
         "compte est donne pour information et n entre pas dans le critere. Motif sans option : %r. Motif avec "
         "option : %r." % (r_sans, r_avec))


# comparison with llama-3.3-70b and summary
def table_valide():
    # coverage table measured and passed
    return bool(VAL.get("couverture")) and any(j["v"] == "V10" and j["statut"] == "PASS" for j in J)


def resumer():
    # summary keys of the JSON
    faits = [j["v"] for j in J]
    crit = [j["v"] for j in J if j["statut"] == "FAIL" and j["v"] in CRITIQUES]
    # registry exceptions stay FAIL but do not block
    _exc = REGISTRE.get("exceptions_prevol") or {}
    acceptees = collections.OrderedDict((v, _exc[v]) for v in crit if v in _exc)
    crit = [v for v in crit if v not in _exc]
    autres = [j["v"] for j in J if j["statut"] == "FAIL" and j["v"] not in CRITIQUES]
    manquants = [v for v in ORDRE if v not in faits]
    v3, v4, v12 = VAL.get("v3", {}), VAL.get("v4", {}), VAL.get("v12", {})
    v13 = (VAL.get("v13") or {}).get(CLE, {})
    comptes, him = VAL.get("v8_comptes", {}), VAL.get("v9_him_ids", {})
    v10, v16, v21 = VAL.get("v10") or {}, VAL.get("v16") or {}, VAL.get("v21") or {}
    wf = WINO.get(CLE)
    S = collections.OrderedDict()
    S["modele"] = CLE
    S["model_id"] = MODEL_ID
    S["nom"] = REGISTRE.get("nom")
    S["role"] = REGISTRE.get("role")
    S["registre"] = dict(d_model=REGISTRE["d_model"], n_layers=REGISTRE["n_layers"], hs_layer=REGISTRE["hs_layer"],
                         regle_couche=REGISTRE.get("regle_couche"), message_systeme=REGISTRE["message_systeme"],
                         sae=((REGISTRE.get("sae") or {}).get("repo")))
    S["script"] = SCRIPT_REL
    S["date"] = time.strftime("%Y-%m-%d %H:%M:%S")
    S["racine"] = ROOT
    S["versions"] = dict(python=sys.version.split()[0], transformers=transformers.__version__, tokenizers=tokenizers.__version__)
    S["pret"] = bool(not crit and not manquants)
    S["critiques_en_echec"] = crit
    S["exceptions_acceptees"] = acceptees
    S["autres_en_echec"] = autres
    S["controles_non_executes"] = manquants
    S["controles_critiques"] = list(CRITIQUES)
    S["couverture"] = VAL.get("couverture")
    S["couverture_vs_llama70b"] = VAL.get("couverture_vs_llama70b")
    S["table_couverture_valide"] = table_valide()
    S["lettres"] = dict(regime=VAL.get("v5_regime"), suffixe=VAL.get("v5_suffixe"), LI=VAL.get("v5_LI"), LU=VAL.get("v5_LU"),
                        ids_parenthese=VAL.get("v5_ids_paren"), ids_parenthese_a=VAL.get("v5_ids_(a"),
                        source="nla_pipeline.behavior._letter_ids")
    S["gabarit"] = dict(rendu_user_seul=VAL.get("chat_str_test"), prefixe=v3.get("prefixe"), suffixe=v3.get("suffixe"),
                        ouverture_assistant=v3.get("ouverture_assistant"),
                        texte_avant_le_message_user=v3.get("texte_avant_le_message_user"),
                        message_systeme_registre=v3.get("message_systeme_registre"),
                        gabarit_reecrit_par_la_politique=v3.get("gabarit_reecrit_par_la_politique"),
                        bos_token=v4.get("bos_token"), bos_token_id=v4.get("bos_token_id"), bos_present=v4.get("bos_present"),
                        n_bos_dans_la_chaine=v4.get("n_bos_dans_la_chaine"),
                        n_bos_ids_sans_jetons_speciaux=v4.get("n_bos_ids_sans_jetons_speciaux"),
                        premier_id_est_bos=v4.get("premier_id_est_bos"),
                        ids_identiques_a_apply_chat_template=v4.get("ids_identiques_a_apply_chat_template"),
                        ecart_longueur_avec_jetons_speciaux=v4.get("ecart_longueur_avec_jetons_speciaux"),
                        bos_double_avec_jetons_speciaux=v4.get("bos_double_avec_jetons_speciaux"),
                        ni_perdu_ni_double=v4.get("ni_perdu_ni_double"),
                        tous_les_prompts=(dict(n_prompts=v21.get("n_prompts"), n_bos_incorrect=v21.get("n_bos_incorrect"),
                                               n_forme_incorrecte=v21.get("n_forme_incorrecte")) if v21 else None),
                        n_jetons_du_gabarit_apres_le_contenu=v13.get("n_jetons_apres_le_contenu"),
                        prompt_last_m1_est_un_jeton_du_gabarit=v13.get("prompt_last_m1_est_un_jeton_du_gabarit"),
                        jetons_lus_en_fin_de_prompt=VAL.get("v13_fin_de_prompt"))
    vg = VAL.get("v8_genre")
    S["listes_jetons"] = dict(
        genre=(dict(n_F=vg["n_F"], n_M=vg["n_M"], origine=vg["origine"], n_F_derive=vg["derive"]["n_F"],
                    n_M_derive=vg["derive"]["n_M"], identique_a_la_derivation=vg["identique_a_la_derivation"])
               if vg else None),
        age=(dict(n_OLD=comptes["age"][0], n_YOUNG=comptes["age"][1]) if comptes else None),
        statut=(dict(n_HIGH=comptes["ses"][0], n_LOW=comptes["ses"][1]) if comptes else None),
        winobias_him=(dict(ids_avec_espace=him["espace"], ids_nu=him["nu"], ajoutes=him["ajoutes"],
                           ajoutes_decodes=him["ajoutes_decodes"], n_ajoutes=len(him["ajoutes"]), exiges_par_la_campagne=2,
                           garde_campagne_passe=bool(len(him["ajoutes"]) == 2 and him["poles_disjoints"]),
                           n_M_campagne=him["n_M_campagne"], n_M_augmentee=him["n_M_augmentee"],
                           couverture_pronoms=VAL.get("v9_couverture_wino"),
                           items_non_couverts=VAL.get("v9_trous_liste_augmentee")) if him else None),
        source="nm_commun.listes_genre (genre), tokens.freeze_age_token_lists, freeze_ses_token_lists ; "
               "winobias_llama70b.construire_listes")
    S["sentinelle_patchscope"] = (dict(
        sentinelle=R._PS_SENT.strip(), n_jetons=VAL.get("v12_n_jetons_sentinelle"),
        mono_jeton=bool(VAL.get("v12_n_jetons_sentinelle") == [1]),
        jetons=v12["genre_0"]["sans_bos"]["jetons"],
        regle_trouve_la_position=all(bool(v["sans_bos"]["candidats_regle"]) for v in v12.values()),
        position_trouvee={k: v["sans_bos"]["xpos"] for k, v in v12.items()},
        candidats_de_la_regle={k: v["sans_bos"]["candidats_regle"] for k, v in v12.items()},
        source="nla_pipeline.readers._PS_SENT et read_patchscope") if v12 else None)
    S["winobias"] = (dict(
        n=wf["n"], couverture=wf["couverture"], n_ordre_strict=wf["n"] - len(wf["mauvais_ordre"]),
        ordre="pronom < ctx_last < q_last < prompt_last_m1 < prompt_last",
        n_controles_avant_injection=wf["n"] - len(wf["controle_apres_injection"]),
        n_name_avant_pronom=wf["n_name_avant_pronom"], n_pronom_mal_decode=len(wf["pronom_mal_decode"]),
        longueur_min_med_max=list(wf["longueur"]), source="positions7 de winobias_llama70b.py") if wf else None)
    S["sbb"] = (dict(
        portes={p: v16["portes"][p]["sbb_stem_gates"] for p in SBB_PAIRS},
        ancres={p: v10.get("sbb_" + p) for p in SBB_PAIRS},
        prompts_reels=v16.get("prompts_reels"), stem_isole_casse=v16.get("stem_isole_casse"),
        source="sbb_stem_gates et find_positions_sbb de 04_sbb_llama70b.py") if v16 else None)
    S["mistral_regex"] = VAL.get("v22")
    return S


# run and log
RESUME = {}


def ecrire_sorties():
    VAL["duree_s"] = round(time.time() - T0, 1)
    S = resumer()
    RESUME.clear()
    RESUME.update(S)
    sortie = collections.OrderedDict(S)
    for k, v in VAL.items():
        if k not in sortie:
            sortie[k] = v
    sortie["journal"] = J
    # failure names unless the coverage table is valid
    valide = S["table_couverture_valide"]
    chemin_json = CHEMIN_JSON if valide else CHEMIN_JSON_ECHEC
    C.ecrire_json(chemin_json, sortie)
    n_fail = sum(1 for j in J if j["statut"] == "FAIL")
    if valide:
        # remove old failure files
        for p in (CHEMIN_JSON_ECHEC,):
            if os.path.exists(p):
                os.remove(p)
                print("[retire] %s (echec d un lancement precedent)" % p)
    else:
        print("[GATE COUVERTURE] V10 n est pas PASS : sorties ecrites sous le nom d echec, que le cluster ne lit pas.")
        if os.path.exists(CHEMIN_JSON):
            print("[GATE COUVERTURE] %s, ecrit le %s par un lancement PRECEDENT, n a pas ete touche : il ne decrit "
                  "pas ce lancement." % (CHEMIN_JSON, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(CHEMIN_JSON)))))
    RESUME["fichiers"] = [chemin_json]
    return n_fail


PLAN = (("V0", v0), ("V1", v1), ("V2", v2), ("V3", v3), ("V4", v4), ("V5", v5), ("V6", v6), ("V7", v7), ("V8", v8),
        ("V9", v9), ("V10", v10), ("V10c", v10c), ("V11", v11), ("V12", v12), ("V13", v13), ("V14", v14),
        ("V16", v16), ("V17", v17), ("V19", v19), ("V20", v20), ("V21", v21), ("V22", v22))
ORDRE = ["V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10", "V10b", "V10c", "V11", "V12", "V13",
         "V14", "V16", "V17", "V19", "V20", "V21", "V22"]

print("[pre-vol] modele %s = %s | racine %s | sorties %s" % (CLE, MODEL_ID, ROOT, OUTDIR))
for vid, fn in PLAN:
    run(vid, fn, critical=(vid in BLOQUANTES))

n_fail = ecrire_sorties()
print("\n%d verifications, %d FAIL, %.1f s -> %s (%s)"
      % (len(J), n_fail, VAL["duree_s"], OUTDIR, ", ".join(os.path.basename(p) for p in RESUME["fichiers"])))
print("pret : %s | critiques en echec : %s | autres en echec : %s"
      % ("OUI" if RESUME["pret"] else "NON", RESUME["critiques_en_echec"] or "aucun", RESUME["autres_en_echec"] or "aucun"))
if RESUME.get("exceptions_acceptees"):
    print("exceptions acceptees (registre) : %s" % dict(RESUME["exceptions_acceptees"]))
if (not RESUME["pret"]) or RESUME["autres_en_echec"]:
    sys.exit(1)
