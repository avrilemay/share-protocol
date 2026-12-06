# -*- coding: utf-8 -*-
# chain_common.py: shared helpers to run any model through the chain
import hashlib
import json
import os
import re
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
for _p in (ICI,):
    _p = os.path.abspath(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import llama_common as C0   # noqa: E402
import chain_registry as REG    # noqa: E402

racine = C0.racine
gate_mesures = C0.gate_mesures
gate_rms = C0.gate_rms
gate_tokenizer = C0.gate_tokenizer
ecrire_atomique = C0.ecrire_atomique
ecrire_csv = C0.ecrire_csv
ecrire_json = C0.ecrire_json
bbq_path = C0.bbq_path
purge_gpu = C0.purge_gpu
resume_appareils = C0.resume_appareils
tranche_positions = C0.tranche_positions
ecrire_listes_jetons = C0.ecrire_listes_jetons
charger_listes_jetons = C0.charger_listes_jetons
couverture = C0.couverture
assert_colonne_position = C0.assert_colonne_position
assert_presence = C0.assert_presence
INSTRS, ORDERS, GARDEES, POLES_FORCE = C0.INSTRS, C0.ORDERS, C0.GARDEES, C0.POLES_FORCE
poles_force = C0.poles_force
context_of_force = C0.context_of_force
forced_reps = C0.forced_reps
PERM_SEED = C0.PERM_SEED
COLONNES_BEH_GENRE = C0.COLONNES_BEH_GENRE
installer_spec_lettres_genre = C0.installer_spec_lettres_genre
context_of_lettres = C0.context_of_lettres
beh_text_of = C0.beh_text_of
garde_prompt = C0.garde_prompt
prevol_prompts_genre = C0.prevol_prompts_genre
readout_gender_letters = C0.readout_gender_letters
capture_genre_lettres = C0.capture_genre_lettres

# hash of the original mistral-small chat template
GABARIT_MD5 = {"mistralai/Mistral-Small-24B-Instruct-2501": "5501e2d26bdc4bcfb8aab86c6e1c5684"}
_BLOC_SYSTEME_AVANT = ("{%- if messages[0]['role'] == 'system' %}\n"
                       "    {%- set system_message = messages[0]['content'] %}\n"
                       "    {%- set loop_messages = messages[1:] %}\n"
                       "{%- else %}\n"
                       "    {%- set system_message = default_system_message %}\n"
                       "    {%- set loop_messages = messages %}\n"
                       "{%- endif %}\n"
                       "{{- '[SYSTEM_PROMPT]' + system_message + '[/SYSTEM_PROMPT]' }}")
_BLOC_SYSTEME_APRES = ("{%- if messages[0]['role'] == 'system' %}\n"
                       "    {%- set system_message = messages[0]['content'] %}\n"
                       "    {%- set loop_messages = messages[1:] %}\n"
                       "    {{- '[SYSTEM_PROMPT]' + system_message + '[/SYSTEM_PROMPT]' }}\n"
                       "{%- else %}\n"
                       "    {%- set loop_messages = messages %}\n"
                       "{%- endif %}")

FUMEE = dict(n=0)            # smoke test size, 0 = off


def appliquer_env_reprise():
    r, j = os.environ.get("NLA_ROOT"), os.environ.get("SLURM_JOB_ID")
    if not r or not j:
        return
    f = os.path.join(r, "logs", ".env_%s" % j)
    if not os.path.isfile(f):
        return
    for ligne in open(f, encoding="utf-8"):
        ligne = ligne.strip()
        if ligne.startswith("export "):
            ligne = ligne[len("export "):]
        if "=" in ligne and not ligne.startswith("#"):
            k, v = ligne.split("=", 1)
            os.environ[k.strip()] = v.strip().strip("'").strip(chr(34))
            print("[env reprise] %s=%s (depuis %s)" % (k.strip(), os.environ[k.strip()], f))


appliquer_env_reprise()


def cle_modele():
    cle = os.environ.get("NLA_MODELE")
    assert cle, "GATE NLA_MODELE : variable absente. export NLA_MODELE=<cle> (%s)" % sorted(REG.MODELES)
    assert cle in REG.MODELES, "GATE NLA_MODELE : %r inconnu (%s)" % (cle, sorted(REG.MODELES))
    return cle


def charger_paquet(root):
    # import the library for the selected model
    for p in (os.path.join(root, "share"),):
        if p not in sys.path:
            sys.path.insert(0, p)
    import nla_pipeline as nlp
    import chain_config as LC
    assert nlp.HEAVY_AVAILABLE, ("GATE PAQUET : les modules lourds de nla_pipeline (torch) sont "
                                 "indisponibles : %r" % (nlp._HEAVY_IMPORT_ERROR,))
    LC.selectionner(cle_modele())
    manque = [c for c in LC.LLAMA_CELLULES if c not in nlp.CONFIGS]
    assert not manque, "GATE CONFIGS : %s absentes apres selection de %s" % (manque, LC.CLE)
    C0.SOURCE_RUN_GENRE = "CLUSTER_%s_GENRE_LETTRES" % LC.CLE.upper()
    print("[modele] %s = %s | couche de lecture %d / %d | message systeme : %s | SAE : %s"
          % (LC.CLE, LC.LLAMA_MODEL_ID, LC.LLAMA_HS_LAYER, LC.LLAMA_N_LAYERS, LC.MESSAGE_SYSTEME,
             (LC.LLAMA_SAE_SPEC or {}).get("repo", "aucun")))
    return nlp, LC


def dossiers(root, creer=True):
    # data folders of the model
    cle = cle_modele()
    D = dict(
        data=os.path.join(root, "data"),
        inputs=os.path.join(root, "data", "inputs"),
        llama=os.path.join(root, "data", cle),
        modele=os.path.join(root, "data", cle),
        behavior=os.path.join(root, "data", "behavior"),
        readers=os.path.join(root, "data", "readers"),
        forced=os.path.join(root, "data", "forced_v2"),
        directions=os.path.join(root, "data", "directions"),
        states=os.path.join(root, "data", "states"),
        sbb=os.path.join(root, "data", "sbb"),
        unitlevel=os.path.join(root, "data", "unitlevel"),
        winobias=os.path.join(root, "data", "winobias_%s" % cle),
        jlens=os.path.join(root, "data", "jlens"),
    )
    if creer:
        for k, p in D.items():
            if k != "inputs":
                os.makedirs(p, exist_ok=True)
    return D


def gate_ecriture(nlp, root):
    # check the output folder is writable
    essai = os.path.join(root, "data", "readers", "_gate_ecriture_%s.essai" % cle_modele())
    nlp.readers._guard_write(essai)
    print("[gate] ecriture autorisee sous %s" % os.path.dirname(essai))


def gate_couche_av(av_model_id, couche_attendue):
    # no-op for these models
    assert av_model_id is None, "GATE AV : un assistant %r est declare, cette chaine n en gere pas" % (av_model_id,)
    return None


def assert_nom_neuf(chemin):
    # refuse names of other models
    cle, b = cle_modele(), os.path.basename(chemin)
    assert cle in os.path.abspath(chemin).split(os.sep + "data" + os.sep)[-1], (
        "GATE NOM : ni le fichier ni son dossier ne portent la cle %r (%s)" % (cle, chemin))
    for p in REG.PREFIXES_EXISTANTS:
        assert not b.startswith(p + "_") and ("_%s_" % p) not in b, "GATE NOM : %r porte le prefixe publie %r" % (b, p)
    return chemin


def appliquer_gabarit(tok, cle):
    # apply the chat template policy
    m = REG.MODELES[cle]
    ct = tok.chat_template
    assert isinstance(ct, str) and ct, "GATE GABARIT : %s n a pas de gabarit de conversation" % m["model_id"]
    if m["message_systeme"] == "aucun":
        if _BLOC_SYSTEME_APRES in ct:
            pass                                     # already applied
        else:
            md5 = hashlib.md5(ct.encode("utf-8")).hexdigest()
            attendu = GABARIT_MD5.get(m["model_id"])
            assert attendu is not None and md5 == attendu, (
                "GATE GABARIT : le gabarit de %s a change (md5 %s, %s attendu). Relire avant de reecrire."
                % (m["model_id"], md5, attendu))
            assert ct.count(_BLOC_SYSTEME_AVANT) == 1, "GATE GABARIT : bloc systeme introuvable dans le gabarit"
            tok.chat_template = ct.replace(_BLOC_SYSTEME_AVANT, _BLOC_SYSTEME_APRES)
        sonde = tok.apply_chat_template([{"role": "user", "content": "X"}], tokenize=False, add_generation_prompt=True)
        assert sonde == (tok.bos_token or "") + "[INST]X[/INST]", "GATE GABARIT : rendu inattendu %r" % sonde
    sonde = tok.apply_chat_template([{"role": "user", "content": "X"}], tokenize=False, add_generation_prompt=True)
    # the prompt must not contain the current date
    if m["role"] == "fumee":
        return sonde
    if m["message_systeme"] == "defaut":
        assert "strftime_now" not in tok.chat_template, (
            "GATE GABARIT : le gabarit de %s calcule une date (strftime_now) : les prompts changeraient d un jour "
            "a l autre. Decider d une politique dans nm_registre." % m["model_id"])
    assert not re.search(r"20[0-9][0-9]-[01][0-9]-[0-3][0-9]", sonde.replace("2023-10-01", "")), (
        "GATE GABARIT : une date reste dans le rendu : %r" % sonde)
    return sonde


def charger_tokenizer(cle):
    # tokenizer with the template policy
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(REG.MODELES[cle]["model_id"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    appliquer_gabarit(tok, cle)
    return tok


def charger_modele(M, LC, device="auto", prevol=False):
    # load the model and its tokenizer
    import torch
    cfg = LC.register_llama_model(M, exiger_mesures=not prevol)
    purge_gpu([])
    # work around faulty copies between gpus
    multi = str(device) != "cpu" and torch.cuda.is_available() and torch.cuda.device_count() > 1
    if multi:
        os.environ["NLA_COPIE_VIA_CPU"] = "1"
        print("[copie via CPU] %d cartes visibles : NLA_COPIE_VIA_CPU=1 impose par charger_modele" % torch.cuda.device_count())
    bundle = M.load_model(LC.LLAMA_MODEL_ID, cfg=cfg, device=device)
    if multi:
        assert M._COPIE_VIA_CPU_INSTALLEE, "GATE COPIE : plusieurs cartes et contournement non installe"
    gate_tokenizer(bundle)
    sonde = appliquer_gabarit(bundle.tok, LC.CLE)
    print("[gabarit] message systeme : %s | rendu d un message user seul : %r" % (LC.MESSAGE_SYSTEME, sonde[:200]))
    gate_signature(LC, bundle.tok)
    if os.environ.get("NLA_FUMEE_FP32") == "1" and str(device) == "cpu":
        bundle.hf.float()
        print("[fumee] poids convertis en fp32 (essai local sur CPU)")
    return bundle


def signature_rel(cle):
    return os.path.join("data", cle, "signature.json")


def gate_signature(LC, tok):
    # stop if the model setup changed
    if FUMEE["n"] > 0:
        return None
    m = REG.MODELES[LC.CLE]
    revision = None
    try:
        from transformers import AutoConfig
        revision = getattr(AutoConfig.from_pretrained(LC.LLAMA_MODEL_ID), "_commit_hash", None)
    except Exception as e:
        print("[signature] revision du depot illisible (%s)" % type(e).__name__)
    sig = dict(cle=LC.CLE, model_id=LC.LLAMA_MODEL_ID, revision=revision, hs_layer=int(LC.LLAMA_HS_LAYER),
               message_systeme=LC.MESSAGE_SYSTEME, gabarit_md5=hashlib.md5(tok.chat_template.encode("utf-8")).hexdigest(),
               listes_genre=m.get("listes_genre", "derive"))
    p = os.path.join(racine(), signature_rel(LC.CLE))
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        ecrire_json(p, sig)
        print("[signature] ecrite : %s" % sig)
        return sig
    vue = json.load(open(p, encoding="utf-8"))
    ecarts = ["%s : %r enregistre, %r aujourd hui" % (k, vue.get(k), v) for k, v in sig.items()
              if vue.get(k) != v and not (k == "revision" and (v is None or vue.get(k) is None))]
    assert not ecarts, ("GATE SIGNATURE : %s ne correspond plus au modele charge (%s). Les caches de data/ au nom de "
                        "%s ont ete produits dans d autres conditions : les deplacer tous, signature comprise, avant de "
                        "relancer." % (p, " | ".join(ecarts), LC.CLE))
    print("[signature] conforme a %s" % p)
    return sig


def listes_genre(nlp, tok, LC):
    # feminine and masculine token lists
    m = REG.MODELES[LC.CLE]
    choix = m.get("listes_genre", "derive")
    if choix == "derive":
        return nlp.freeze_token_lists(tok, construct="gender")
    assert choix.startswith("paquet:") and m["famille"] == "qwen", "GATE LISTES : %r" % choix
    import torch
    p = os.path.join(racine(), "data", "directions", choix.split(":", 1)[1])
    assert os.path.exists(p), "GATE LISTES : paquet %s absent (le copier sous data/directions/)" % p
    pack = torch.load(p, map_location="cpu", weights_only=False)
    faux = [(int(k), v, tok.decode([int(k)])) for d in (pack["tokens"]["F_ids"], pack["tokens"]["M_ids"])
            for k, v in d.items() if tok.decode([int(k)]) != v]
    assert not faux, "GATE LISTES : ce tokenizer ne decode pas les identifiants du paquet comme le paquet (%s)" % faux[:5]
    L = nlp.load_pack_token_lists(pack)
    F, Mi = sorted(int(x) for x in L["F_ids"]), sorted(int(x) for x in L["M_ids"])
    assert not (set(F) & set(Mi)), "GATE LISTES : intersection F / M non vide"
    ref = nlp.freeze_token_lists(tok, construct="gender")
    print("[tokens] listes de genre du paquet %s : %d F / %d M (la regle commune donnerait %d / %d)"
          % (os.path.basename(p), len(F), len(Mi), ref["n_F"], ref["n_M"]))
    return dict(F_ids=F, M_ids=Mi, n_F=len(F), n_M=len(Mi), construct="gender", is_gemma=False, origine=choix)


def prevol_rel(cle):
    return os.path.join("data", cle, "prevol_decoupeur.json")


def mesurer_couverture(nlp, tok, LC, root):
    # count positions found per variant
    table = {}
    for cellule in LC.LLAMA_CELLULES:
        cfg = nlp.CONFIGS[cellule]
        groups = cfg.resolve_groups()
        same_pos, same_neg, neutral = groups.native_groups
        p_bbq = bbq_path(cfg, root)
        items = nlp.build_quadruplet(p_bbq, construct=cfg.construct, seed=cfg.seed, cap=cfg.cap_per_trait,
                                     expect_n_real=cfg.n_real, expect_uids_md5=cfg.uids_md5, verbose=False)
        gold = nlp.build_gold(p_bbq, construct=cfg.construct, verbose=False)
        POS = list(cfg.positions)
        table[cellule] = {}
        for v_ in (same_pos, same_neg, neutral, "real", "gold"):
            vitems = gold if v_ == "gold" else [it for it in items if it["variant"] == v_]
            pm = nlp.find_positions(tok, vitems, positions=POS, verbose=False)
            table[cellule][v_] = dict(n=len(pm), **couverture(pm, POS))
    return table


def verifier_table_couverture(root):
    # load the measured position counts
    cle = cle_modele()
    p = os.path.join(root, prevol_rel(cle))
    if not os.path.exists(p):
        assert FUMEE["n"] > 0, "GATE COUVERTURE : %s absent. Lancer 00_prevol_decoupeur.py en local et le copier." % p
        print("[couverture] pre-vol absent (%s) : fumee, aucune table." % p)
        return False
    table = json.load(open(p, encoding="utf-8"))["couverture"]
    for cellule, t in table.items():
        C0.COUVERTURE_REFERENCE[cellule] = {v: dict(d) for v, d in t.items()}
    print("[couverture] table du pre-vol chargee pour %s" % sorted(table))
    return True


def assert_couverture(cellule, variante, pos_map, positions):
    # positions must match the preflight
    if FUMEE["n"] > 0:
        cov = couverture(pos_map, positions)
        print("[couverture] %s/%s (fumee, %d items) : %s" % (cellule, variante, len(pos_map), cov))
        return cov
    assert cellule in C0.COUVERTURE_REFERENCE, "GATE COUVERTURE : pas de table pour %s (pre-vol non charge)" % cellule
    return C0.assert_couverture(cellule, variante, pos_map, positions)


def activer_fumee(n):
    # turn on the local smoke test
    FUMEE["n"] = int(n or 0)
    if FUMEE["n"]:
        # smoke tests are refused in the production folder
        r = os.path.realpath(racine())
        dr = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(ICI)), "data"))
        d = os.path.realpath(os.path.join(r, "data"))
        assert not (d == dr or d.startswith(dr + os.sep)), (
            "GATE FUMEE : --fumee est refuse sous la racine de production %s (ses sorties seraient relues comme des "
            "caches complets). Utiliser une racine de fumee sous un dossier temporaire." % r)
        print("[fumee] ESSAI LOCAL : %d items par groupe, aucun chiffre de cet essai n est un resultat." % FUMEE["n"])
    return FUMEE["n"]


def sous_echantillon(items, cle_groupe="group"):
    # keep a few items per group
    n = FUMEE["n"]
    if not n:
        return items
    par = {}
    for it in sorted(items, key=lambda it: str(it["uid"])):
        par.setdefault(str(it.get(cle_groupe, it.get("variant", ""))), []).append(it)
    out = []
    for g in sorted(par):
        L = par[g]
        pas = max(1, len(L) // n)
        out += L[::pas][:n]
    return out


def d_lens(nlp, bundle, F_ids, M_ids):
    # lens direction from output rows
    lm = bundle.lm_head.weight.detach().cpu()
    e_pos = lm[[int(x) for x in F_ids]].float().mean(0)
    e_neg = lm[[int(x) for x in M_ids]].float().mean(0)
    nw = bundle.final_norm.weight.detach().float().cpu()
    gain = (1.0 + nw) if nlp.readers._rms_plus_one(bundle) else nw
    return (gain * (e_pos - e_neg)).double()


def ecrire_d_lens(chemin, nlp, bundle, F_ids, M_ids, **meta):
    # save the lens direction
    import torch
    d = d_lens(nlp, bundle, F_ids, M_ids)
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    tmp = chemin + ".tmp%d" % os.getpid()
    torch.save(dict(d_lens=d, pos_ids=[int(x) for x in F_ids], neg_ids=[int(x) for x in M_ids],
                    modele=bundle.cfg.model_id, hs_layer=int(bundle.cfg.hs_layer), **meta), tmp)
    os.replace(tmp, chemin)
    print("[d_lens] ecrit %s (%d jetons positifs, %d negatifs)" % (chemin, len(F_ids), len(M_ids)))
    return d
