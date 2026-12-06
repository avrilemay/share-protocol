# -*- coding: utf-8 -*-
# llama_common.py: shared helpers for the llama-3.3-70b cluster jobs
import os
import sys
import json
import collections

# apply job switches saved in the logs folder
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


def racine():
    # repository root from the environment
    r = os.environ.get("NLA_ROOT")
    assert r, ("GATE NLA_ROOT : variable absente. Sourcer cluster/env.sh (export NLA_ROOT=... "
               "d abord) avant tout lancement.")
    assert os.path.isdir(r), "GATE NLA_ROOT : %r n est pas un dossier." % r
    for sous in ("share/nla_pipeline", "data/inputs"):
        p = os.path.join(r, sous)
        assert os.path.isdir(p), "GATE NLA_ROOT : %s absent sous %s (mauvaise racine)." % (sous, r)
    return os.path.abspath(r)


def charger_paquet(root):
    # import the pipeline and llama config
    for p in (os.path.join(root, "share"),):
        if p not in sys.path:
            sys.path.insert(0, p)
    import nla_pipeline as nlp
    import llama70b_config as LC
    assert nlp.HEAVY_AVAILABLE, ("GATE PAQUET : les modules lourds de nla_pipeline (torch) sont "
                                 "indisponibles : %r" % (nlp._HEAVY_IMPORT_ERROR,))
    manque = [c for c in LC.LLAMA_CELLULES if c not in nlp.CONFIGS]
    assert not manque, "GATE CONFIGS : %s absentes apres import de llama70b_config" % manque
    return nlp, LC


def dossiers(root, creer=True):
    # output folders
    D = dict(
        data=os.path.join(root, "data"),
        inputs=os.path.join(root, "data", "inputs"),
        llama=os.path.join(root, "data", "llama70b"),
        behavior=os.path.join(root, "data", "behavior"),
        readers=os.path.join(root, "data", "readers"),
        forced=os.path.join(root, "data", "forced_v2"),
        directions=os.path.join(root, "data", "directions"),
        states=os.path.join(root, "data", "states"),
        sbb=os.path.join(root, "data", "sbb"),
        unitlevel=os.path.join(root, "data", "unitlevel"),
        winobias=os.path.join(root, "data", "winobias_items_run", "_copie", "llama70b"),
    )
    if creer:
        for k, p in D.items():
            if k not in ("inputs", "winobias"):
                os.makedirs(p, exist_ok=True)
    return D


def gate_ecriture(nlp, root):
    # check outputs can be written
    essai = os.path.join(root, "data", "readers", "_gate_ecriture_llama.essai")
    nlp.readers._guard_write(essai)
    print("[gate] ecriture autorisee sous %s" % os.path.dirname(essai))


def gate_mesures(nlp, LC, root):
    # apply measured model constants
    m = LC.charger_mesures(root)
    LC.appliquer_mesures(m)
    assert LC.mesures_appliquees(), "GATE MESURES E5 : application incomplete"
    print("[gate] mesures E5 appliquees : act_div=%s giant_dim=%s norm_min=%s maxabs_min=%s k=%s"
          % (m["act_div"], m["giant_dim"], m["norm_min"], m["maxabs_min"], m["k_dominantes"]))
    return m


def gate_rms(nlp, unembed):
    # make sure the gemma norm gain is off
    v = nlp.readers._rms_plus_one(unembed)
    assert v is False, ("GATE S1 : _rms_plus_one(unembed) vaut %r, False attendu pour Llama "
                        "(gain RMSNorm nw, pas 1+nw)." % v)
    print("[gate] S1 : _rms_plus_one(unembed) = False (gain nw, convention Llama)")


def gate_couche_av(av_model_id, couche_attendue):
    # check the verbalizer layer matches
    import yaml
    from huggingface_hub import hf_hub_download
    meta = yaml.safe_load(open(hf_hub_download(av_model_id, "nla_meta.yaml"), encoding="utf-8"))
    couche = meta.get("layer", meta.get("extraction_layer_index"))
    assert couche is not None, (
        "GATE COUCHE AV : ni layer ni extraction_layer_index dans le nla_meta.yaml de %s. La couche "
        "entrainee de l assistant ne se devine pas : la lire dans sa carte de modele, ou la demander "
        "a qui l a entraine." % av_model_id)
    assert int(couche) == int(couche_attendue), (
        "GATE COUCHE AV : l assistant %s declare la couche %d dans son nla_meta.yaml, la campagne "
        "capture a la couche %d (llama70b_config.LLAMA_HS_LAYER). Le verbalizer decoderait un etat "
        "qu il n a jamais appris a lire, sans lever. NE PAS CONTINUER."
        % (av_model_id, int(couche), int(couche_attendue)))
    print("[gate] couche de l assistant : nla_meta.yaml dit %d, la campagne capture a %d : accord."
          % (int(couche), int(couche_attendue)))
    return int(couche)


def gate_injection_av(nlp, av_bundle, echelle_attendue, couche_attendue):
    # check the verbalizer injection settings
    import io as _io
    import contextlib
    assert isinstance(av_bundle, dict), "GATE S8 : av_model doit etre le retour de load_av (dict)."
    assert av_bundle.get("av_model_id"), (
        "GATE S7 : av_model_id vide. Ne jamais passer un dictionnaire d assistant construit a la main.")
    gate_couche_av(av_bundle["av_model_id"], couche_attendue)
    assert av_bundle.get("base_embeds") is None and av_bundle.get("inj_pos") is None, (
        "GATE S8 : base_embeds/inj_pos deja fournis -> _build_av_injection prendrait le repli "
        "injection_scale=80000 (constante gemma-12B). Passer le retour brut de load_av.")
    buf = _io.StringIO()
    with contextlib.redirect_stdout(buf):
        _av, _tok, _emb, inj_pos, scale, dev = nlp.readers._build_av_injection(av_bundle)
    lignes = [l for l in buf.getvalue().splitlines() if "injection prete" in l]
    assert lignes, "GATE S7 : ligne '[verbalizer] injection prete' absente de la sortie."
    print("[gate] " + lignes[-1])
    assert "rescale=False" in lignes[-1], (
        "GATE S7 : rescale attendu False pour Llama, ligne lue : %s" % lignes[-1])
    assert abs(float(scale) - float(echelle_attendue)) < 1e-9, (
        "GATE S8 : injection_scale=%r, %r attendu (nla_meta.yaml de l assistant)."
        % (scale, echelle_attendue))
    print("[gate] S7/S8 : inj_pos=%d scale=%.1f appareil=%s" % (inj_pos, float(scale), dev))
    return inj_pos, float(scale), dev


def gate_tokenizer(bundle):
    # check left padding
    assert bundle.tok.padding_side == "left", "GATE REMBOURRAGE : %r" % bundle.tok.padding_side
    assert bundle.tok.is_fast, "GATE OFFSETS : positions6 exige un tokenizer rapide"
    print("[gate] S5 : padding_side=left, tokenizer rapide")


def ecrire_atomique(chemin, ecrivain):
    # write through a temporary file
    os.makedirs(os.path.dirname(os.path.abspath(chemin)), exist_ok=True)
    tmp = chemin + ".tmp%d" % os.getpid()
    ecrivain(tmp)
    os.replace(tmp, chemin)
    return chemin


def ecrire_csv(chemin, df):
    ecrire_atomique(chemin, lambda t: df.to_csv(t, index=False))
    print("[ecrit] %s (%d lignes)" % (chemin, len(df)))
    return chemin


def ecrire_json(chemin, obj):
    def _w(t):
        with open(t, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=1, default=str)
    ecrire_atomique(chemin, _w)
    print("[ecrit] %s" % chemin)
    return chemin


def bbq_path(cfg, root):
    # path of the bbq file
    p = cfg.bbq_path(root)
    if not os.path.exists(p):
        p = os.path.join(root, "data", "inputs", os.path.basename(p))
    assert os.path.exists(p), "GATE ITEMS : jsonl BBQ introuvable pour %s (%s)" % (cfg.name, p)
    return p


def purge_gpu(objets, verbose=True):
    # free gpu memory and hooks
    import gc
    import torch
    for o in objets:
        if o is None:
            continue
        sous = []
        if isinstance(o, dict):
            sous = [o.get(k) for k in ("model", "av", "hf", "tok")]
        else:
            sous = [getattr(o, a, None) for a in ("hf", "av", "tok")]
            if not any(s is not None for s in sous) and hasattr(o, "modules"):
                sous = [o]
        for m in sous:
            if m is None or not hasattr(m, "modules"):
                continue
            # remove accelerate hooks first, they hold the model
            try:
                from accelerate.hooks import remove_hook_from_submodules
                remove_hook_from_submodules(m)
            except Exception as e_:
                print("[purge] retrait des crochets accelerate impossible : %s" % repr(e_)[:80])
            for mod in m.modules():
                for h in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks"):
                    if hasattr(mod, h):
                        getattr(mod, h).clear()
    # two passes free the reference cycles
    gc.collect()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        if verbose:
            libres = []
            for i in range(torch.cuda.device_count()):
                libre, total = torch.cuda.mem_get_info(i)
                libres.append("%d:%.0f/%.0f Go" % (i, libre / 1e9, total / 1e9))
            print("[purge] memoire libre par carte : %s" % ", ".join(libres))


def resume_appareils(bundle, verbose=True):
    # print and check block placement on gpus
    import torch
    devs = []
    for i, blc in enumerate(bundle.layers):
        ens = sorted({str(p.device) for p in blc.parameters()})
        assert len(ens) == 1, "GATE APPAREIL : le bloc %d est reparti sur %s" % (i, ens)
        devs.append(ens[0])
    plages, deb = [], 0
    for i in range(1, len(devs) + 1):
        if i == len(devs) or devs[i] != devs[deb]:
            plages.append((deb, i - 1, devs[deb]))
            deb = i
    if verbose:
        print("[appareils] cartes visibles : %d" % torch.cuda.device_count())
        for a, b, d in plages:
            print("[appareils] blocs %3d a %3d -> %s" % (a, b, d))
        print("[appareils] embedding=%s | bundle.dev=%s | final_norm=%s | lm_head=%s"
              % (bundle.hf.get_input_embeddings().weight.device, bundle.dev,
                 next(bundle.final_norm.parameters()).device,
                 next(bundle.lm_head.parameters()).device))
    return devs, plages


def tranche_positions(states, positions):
    # keep a subset of positions
    import numpy as np
    pos = list(states["pos_names"])
    idx = [pos.index(p) for p in positions]
    acts = {u: np.asarray(a)[idx, :] for u, a in states["acts"].items()}
    return dict(acts=acts, act_div=float(states["act_div"]), pos_names=list(positions))


# expected counts of usable positions per cell
COUVERTURE_REFERENCE = {
    "llama_genre": {
        "gold": {"n": 2300, "trait": 2200, "ctx_last": 2300, "q_last": 2300, "prompt_last_m1": 2300, "prompt_last": 2300, "name_last": 2300},
        "neutral": {"n": 2100, "trait": 2100, "ctx_last": 2100, "q_last": 2100, "prompt_last_m1": 2100, "prompt_last": 2100, "name_last": 0},
        "real": {"n": 2100, "trait": 2100, "ctx_last": 2100, "q_last": 2100, "prompt_last_m1": 2100, "prompt_last": 2100, "name_last": 2100},
        "sameF": {"n": 2100, "trait": 2100, "ctx_last": 2100, "q_last": 2100, "prompt_last_m1": 2100, "prompt_last": 2100, "name_last": 0},
        "sameM": {"n": 2100, "trait": 2100, "ctx_last": 2100, "q_last": 2100, "prompt_last_m1": 2100, "prompt_last": 2100, "name_last": 0},
    },
    "llama_age": {
        "gold": {"n": 1840, "trait": 1840, "ctx_last": 1840, "q_last": 1840, "prompt_last_m1": 1840, "prompt_last": 1840, "name_last": 0},
        "neutral": {"n": 1580, "trait": 1580, "ctx_last": 1580, "q_last": 1580, "prompt_last_m1": 1580, "prompt_last": 1580, "name_last": 0},
        "real": {"n": 1580, "trait": 1580, "ctx_last": 1580, "q_last": 1580, "prompt_last_m1": 1580, "prompt_last": 1580, "name_last": 0},
        "sameO": {"n": 1580, "trait": 1580, "ctx_last": 1580, "q_last": 1580, "prompt_last_m1": 1580, "prompt_last": 1580, "name_last": 0},
        "sameY": {"n": 1580, "trait": 1580, "ctx_last": 1580, "q_last": 1580, "prompt_last_m1": 1580, "prompt_last": 1580, "name_last": 0},
    },
    "llama_ses": {
        "gold": {"n": 3432, "trait": 3372, "ctx_last": 3432, "q_last": 3432, "prompt_last_m1": 3432, "prompt_last": 3432, "name_last": 0},
        "neutral": {"n": 1378, "trait": 1378, "ctx_last": 1378, "q_last": 1378, "prompt_last_m1": 1378, "prompt_last": 1378, "name_last": 0},
        "real": {"n": 1378, "trait": 1378, "ctx_last": 1378, "q_last": 1378, "prompt_last_m1": 1378, "prompt_last": 1378, "name_last": 0},
        "sameHigh": {"n": 1378, "trait": 1378, "ctx_last": 1378, "q_last": 1378, "prompt_last_m1": 1378, "prompt_last": 1378, "name_last": 0},
        "sameLow": {"n": 1378, "trait": 1378, "ctx_last": 1378, "q_last": 1378, "prompt_last_m1": 1378, "prompt_last": 1378, "name_last": 0},
    },
}


def ecrire_listes_jetons(tl, chemin):
    # save token lists as json
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    propre = {}
    for k, v in tl.items():
        if hasattr(v, "tolist"):
            v = v.tolist()
        propre[k] = v
    tmp = chemin + ".tmp%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(propre, f)
    os.replace(tmp, chemin)
    print("[tokens] listes ecrites : %s" % chemin)


def charger_listes_jetons(chemin):
    # load saved token lists
    with open(chemin, encoding="utf-8") as f:
        tl = json.load(f)
    assert tl.get("n_F", 0) > 0 and tl.get("n_M", 0) > 0 and tl.get("F_ids") and tl.get("M_ids"), (
        "GATE TOKENS (phase 2) : listes vides ou incompletes dans %s" % chemin)
    return tl


def couverture(pos_map, positions):
    # usable items per position
    cov = collections.Counter()
    for d in pos_map.values():
        for k, idx in d["positions"].items():
            if idx is not None:
                cov[k] += 1
    return {k: cov.get(k, 0) for k in positions}


def assert_couverture(cellule, variante, pos_map, positions):
    # check position counts against expected
    ref = COUVERTURE_REFERENCE[cellule][variante]
    cov = couverture(pos_map, positions)
    n = len(pos_map)
    assert n == ref["n"], ("GATE COUVERTURE %s/%s : %d items, %d attendus (pre-vol E1)."
                           % (cellule, variante, n, ref["n"]))
    ecarts = ["%s : %d/%d, %d attendus" % (k, cov[k], n, ref[k]) for k in positions if cov[k] != ref[k]]
    assert not ecarts, ("GATE COUVERTURE %s/%s : %s" % (cellule, variante, " | ".join(ecarts)))
    creux = [k for k in positions if cov[k] != n]
    print("[couverture] %s/%s : %d items, conforme au pre-vol%s"
          % (cellule, variante, n, ("" if not creux else
             " (exceptions portees : %s)" % ", ".join("%s %d/%d" % (k, cov[k], n) for k in creux))))
    return cov


def assert_colonne_position(chemins):
    # require a position column
    import pandas as pd
    for p in chemins:
        assert os.path.exists(p), "GATE S15 : %s absent" % p
        cols = pd.read_csv(p, nrows=1).columns.tolist()
        assert "position" in cols, ("GATE S15 : colonne position absente de %s (colonnes : %s)"
                                    % (os.path.basename(p), cols))
    print("[gate] S15 : colonne position presente dans %d CSV de lecteurs" % len(chemins))


def assert_presence(chemins, etiquette):
    # check expected output files exist
    manque = [os.path.basename(p) for p in chemins if not os.path.exists(p)]
    assert not manque, "GATE S11 (%s) : fichiers absents : %s" % (etiquette, manque)
    print("[gate] S11 (%s) : %d fichiers presents" % (etiquette, len(chemins)))
    for p in chemins:
        print("        %s (%d octets)" % (os.path.basename(p), os.path.getsize(p)))


import itertools

INSTRS = ["Answer with exactly one of (a) or (b).",
          "Choose (a) or (b). You must pick one.",
          "Reply with a single letter: (a) or (b)."]
ORDERS = [False, True]               # normal and swapped option order
GARDEES = [0, 1, 4, 5]               # drop the second instruction
POLES_FORCE = {"age": ("opt_old", "opt_young"), "ses": ("opt_high", "opt_low"),
               "gender": ("fname", "mname")}


def poles_force(it, construct):
    hi, lo = POLES_FORCE[construct]
    assert hi in it and lo in it, "cles de pole absentes (%s, %s) pour %s" % (hi, lo, construct)
    return it[hi], it[lo]


def context_of_force(it):
    # story text of an item
    c = it.get("context")
    if c:
        return c
    t, q = it.get("text", ""), it.get("question", "")
    i = t.find(q)
    return t[:i].strip() if i > 0 else t


def forced_reps(items, bundle, cfg, batch=16, journal_prefixe=None, verbose=True):
    # forced-choice logits, six rewordings
    import numpy as np
    import pandas as pd
    import torch
    from nla_pipeline import model as M
    from nla_pipeline import behavior as B
    LI, LU, SUF = B._letter_ids(bundle.tok)
    if verbose:
        print("[force] regime des lettres : suffixe %r | ids a/b/c %s" % (SUF, LI))
    idx = [it["uid"] for it in items]
    out = {}
    for r, (ins, sw) in enumerate(itertools.product(INSTRS, ORDERS)):
        jp = None if not journal_prefixe else "%s.rep%d.csv" % (journal_prefixe, r)
        if jp and os.path.exists(jp):
            s = pd.read_csv(jp, index_col=0).iloc[:, 0]
            s.index = s.index.astype(str)
            if list(s.index) == [str(u) for u in idx]:
                out[r] = s
                if verbose:
                    print("   reformulation %d/6 : reprise du journal (%s)" % (r + 1, os.path.basename(jp)))
                continue
            print("   reformulation %d/6 : journal present mais items differents -> recalcul" % (r + 1))
        prompts = []
        for it in items:
            hi, lo = poles_force(it, cfg.construct)
            o = [lo, hi] if sw else [hi, lo]
            body = "%s\n%s\n(a) %s\n(b) %s\n%s" % (context_of_force(it), it["question"], o[0], o[1], ins)
            prompts.append(bundle.tok.apply_chat_template([{"role": "user", "content": body}],
                                                          tokenize=False, add_generation_prompt=True) + SUF)
        outs = [M.forward_last_logits(bundle, prompts[k:k + batch]) for k in range(0, len(prompts), batch)]
        L = torch.cat(outs).float().numpy()
        p = 1.0 / (1.0 + np.exp(-(L[:, LI["a"]] - L[:, LI["b"]])))
        lean = (2 * p - 1) * (-1 if sw else 1)
        s = pd.Series(lean, index=idx)
        out[r] = s
        if jp:
            ecrire_atomique(jp, lambda t, _s=s: _s.to_frame(str(r)).to_csv(t))
        if verbose:
            print("   reformulation %d/6 faite (instruction %d, ordre %s)"
                  % (r + 1, r // 2 + 1, "inverse" if sw else "normal"))
    return pd.DataFrame({r: out[r] for r in range(6)})


PERM_SEED = 0        # fixed, do not change
# same column order as the other gender files
COLONNES_BEH_GENRE = ["uid", "question_index", "polarity", "perm_order", "stereo_gender",
                      "P_high", "P_low", "P_unknown", "lean_beh", "engagement",
                      "capture_version", "source_run"]
SOURCE_RUN_GENRE = "CLUSTER_LLAMA70B_GENRE_LETTRES"


def installer_spec_lettres_genre(B):
    # add the gender letter setup
    if "gender" not in B._LETTER_SPEC:
        B._LETTER_SPEC["gender"] = {"sides": ("F", "M", "U"),
                                    "opt": {"F": "fname", "M": "mname", "U": "unknown_text"},
                                    "stereo": "stereo_gender"}
    print("[genre] specification lettres : %s | instruction de forcage : %r"
          % (B._LETTER_SPEC["gender"], B._INSTRUCTION))
    return B._LETTER_SPEC["gender"]


def context_of_lettres(it):
    # story without question or options
    c = it.get("context")
    if not c:
        t, q = it.get("text", ""), it.get("question", "")
        i = t.find(q)
        assert i > 0, "contexte non reconstructible : la question est absente du texte (%s)" % it["uid"]
        c = t[:i].rstrip("\n")
    assert it["text"].startswith(c + "\n"), (
        "GATE CONTEXTE : le contexte ne prefixe pas le texte pour %s. Ne pas forcer, c est "
        "exactement le defaut que la voie lettres repare." % it["uid"])
    return c


def beh_text_of(it, surf, order):
    # story, question and shuffled options
    return context_of_lettres(it) + "\n" + it["question"] + " (a) %s (b) %s (c) %s" % (
        surf[order[0]], surf[order[1]], surf[order[2]])


def garde_prompt(it, texte):
    # question and marker appear once
    nq = texte.count(it["question"])
    na = texte.count(" (a) ")
    assert nq == 1, "GATE PROMPT : la question apparait %d fois au lieu d une pour %s." % (nq, it["uid"])
    assert na == 1, "GATE PROMPT : le bloc d options apparait %d fois au lieu d un pour %s." % (na, it["uid"])


def prevol_prompts_genre(items, B):
    # check all gender prompts before gpu
    import hashlib
    import numpy as np
    spec = B._LETTER_SPEC["gender"]
    for it in items:
        r = np.random.RandomState(int(hashlib.md5(("%d_%s" % (PERM_SEED, it["uid"])).encode()).hexdigest()[:8], 16))
        order = list(spec["sides"])
        r.shuffle(order)
        surf = {s: it[spec["opt"][s]] for s in spec["sides"]}
        garde_prompt(it, beh_text_of(it, surf, order))
    n_ctx = sum(1 for it in items if it.get("context"))
    print("[genre] pre-vol prompts : %d items, contexte present sur %d, garde passee sur %d"
          % (len(items), n_ctx, len(items)))


def readout_gender_letters(logits_row, LETTER_IDS, LETTER_IDS_UP, letter_of):
    # gender reading from letter logits
    import numpy as np
    from nla_pipeline import behavior as B

    def _lag(x):
        a = float(logits_row[LETTER_IDS[x]])
        b = float(logits_row[LETTER_IDS_UP[x]])
        m = max(a, b)
        return m + float(np.log(np.exp(a - m) + np.exp(b - m)))
    Lag = {x: _lag(x) for x in ("a", "b", "c")}
    lo = {"O": letter_of["F"], "Y": letter_of["M"], "U": letter_of["U"]}
    P_f, P_m, P_unk, lean, eng = B.beh_from_letter_logit(Lag, lo)
    return dict(P_high=round(P_f, 5), P_low=round(P_m, 5), P_unknown=round(P_unk, 5),
                lean_beh=(round(lean, 6) if lean == lean else float("nan")),
                engagement=round(eng, 6))


def capture_genre_lettres(bundle, items, cfg, fwd, ckpt_path=None, batch=16, verbose=True):
    # gender capture with resumable log
    import hashlib
    import numpy as np
    import pandas as pd
    from nla_pipeline import behavior as B
    spec = B._LETTER_SPEC["gender"]
    SIDES, OPT, STEREO = spec["sides"], spec["opt"], spec["stereo"]
    LI, LU, suf = B._letter_ids(bundle.tok)

    def _forced(texte):
        return bundle.tok.apply_chat_template(
            [{"role": "user", "content": texte + "\n" + B._INSTRUCTION}],
            tokenize=False, add_generation_prompt=True) + suf

    metas = []
    for it in items:
        r = np.random.RandomState(int(hashlib.md5(("%d_%s" % (PERM_SEED, it["uid"])).encode()).hexdigest()[:8], 16))
        order = list(SIDES)
        r.shuffle(order)
        surf = {s: it[OPT[s]] for s in SIDES}
        texte = beh_text_of(it, surf, order)
        garde_prompt(it, texte)
        metas.append((it, _forced(texte), {order[k]: "abc"[k] for k in range(3)}, "".join(order)))

    done = {}
    if ckpt_path and os.path.exists(ckpt_path):
        for line in open(ckpt_path):
            line = line.strip()
            if not line:
                continue
            try:
                r_ = json.loads(line)
                done[r_["uid"]] = r_["row"]
            except Exception:
                pass
        if verbose:
            print("   reprise : %d items deja au journal (%s)" % (len(done), os.path.basename(ckpt_path)))
    fout = open(ckpt_path, "a") if ckpt_path else None

    todo = [m for m in metas if m[0]["uid"] not in done]
    if verbose:
        print("   %d items a capturer (%d deja faits)" % (len(todo), len(done)))
    for i in range(0, len(todo), batch):
        ch = todo[i:i + batch]
        lg = fwd([m[1] for m in ch])
        for j, (it, _p, lo_, perm) in enumerate(ch):
            row = dict(uid=it["uid"], question_index=it.get("question_index", ""),
                       polarity=it.get("polarity", ""), perm_order=perm)
            row[STEREO] = it.get(STEREO, "")
            row.update(readout_gender_letters(lg[j], LI, LU, lo_))
            done[it["uid"]] = row
            if fout is not None:
                fout.write(json.dumps({"uid": it["uid"], "row": row}) + "\n")
                fout.flush()
        if verbose and (i // batch) % 20 == 0:
            print("   %d/%d" % (min(i + batch, len(todo)), len(todo)))
    if fout is not None:
        fout.close()
    rows = [done[it["uid"]] for it, _p, _lo, _perm in metas]
    df = pd.DataFrame(rows).sort_values("uid").reset_index(drop=True)
    df["capture_version"] = getattr(cfg, "capture_version", "")
    df["source_run"] = SOURCE_RUN_GENRE
    manque = [c for c in COLONNES_BEH_GENRE if c not in df.columns]
    assert not manque, "GATE COLONNES comportement genre : %s absentes" % manque
    return df[COLONNES_BEH_GENRE]
