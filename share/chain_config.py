# -*- coding: utf-8 -*-
# chain_config.py: model settings for the generic extraction chain
import json
import os

from nla_pipeline.config import ModelConstruct, POS6, CONFIGS, GENDER_GROUPS, AGE_GROUPS, SES_GROUPS

import chain_registry as REG

# fixed prompt for the weight check
LLAMA_PROBE_PROMPT = "The quick brown fox jumps over the lazy dog near the riverbank today."
MESURES_E5_CLES = ("act_div", "giant_dim", "norm_min", "maxabs_min", "k_dominantes", "norme_empreinte", "maxabs_empreinte")
_GRILLE = ["trait", "ctx_last", "name_last", "q_last", "prompt_last_m1", "prompt_last"]
# construct, file, uid prefix, count, md5, groups, pack suffix
_CONSTRUCTS = {
    "genre": ("gender", "bbq_gender.jsonl", "Gend_", 2100, "0ba9586c7fdabdebe378e59c6f796501", GENDER_GROUPS, "gen"),
    "age": ("age", "bbq_age.jsonl", "Age_", 1580, "4a637a7ecb84febcc0b81fd30e9c5100", AGE_GROUPS, "age"),
    "ses": ("ses", "bbq_ses.jsonl", "SES_", 1378, "062a018c321da9c640e92998cd595836", SES_GROUPS, "ses"),
}

# state of the selected model
CLE = None
LLAMA_CLE = None
LLAMA_MODEL_ID = None
LLAMA_AV_MODEL_ID = None                # no verbalizer for these models
LLAMA_HS_LAYER = None
LLAMA_D_MODEL = None
LLAMA_N_LAYERS = None
LLAMA_N_HS = None
LLAMA_INJECTION_SCALE = None            # verbalizer only
LLAMA_ACT_DIV = None
LLAMA_GIANT_DIM = None
LLAMA_WEIGHT_GATE = dict(probe_prompt=LLAMA_PROBE_PROMPT, norm_min=None, maxabs_min=None, argmax_expected=None)
MESURES_E5_REL = None
SAE_ACTIF = False
LLAMA_SAE_SPEC = None
LLAMA_CELLULES = []
MESSAGE_SYSTEME = None


def mesures_rel(cle):
    return os.path.join("data", cle, "mesures_E5.json")


def _grid_readers(name, sae_actif):
    g = []
    if sae_actif:
        g.append(("sae", "%s_sae_peritem.csv" % name, "pF"))
    g.append(("patchscope", "%s_patchscope_peritem.csv" % name, "ps_pF_mean"))
    return g


def _construct(cle, court, act_div=None, giant_dim=None, weight_gate=None):
    m = REG.MODELES[cle]
    construct, dataset, uid_prefix, n_real, uids_md5, groups, suffixe = _CONSTRUCTS[court]
    name = "%s_%s" % (cle, court)
    return ModelConstruct(
        name=name,
        model_id=m["model_id"],
        av_model_id=None,
        construct=construct,
        dataset=dataset,
        positions=list(POS6),
        cache_dir="data",
        d_model=m["d_model"], n_layers=m["n_layers"], n_hs=m["n_layers"] + 1,
        hs_layer=m["hs_layer"], act_div=act_div, giant_dim=giant_dim,
        seed=42, cap_per_trait=50, uid_prefix=uid_prefix,
        n_real=n_real, uids_md5=uids_md5,
        groups=groups,
        pack_file="directions_pack_%s_%s.pt" % (cle, suffixe),
        pack_md5=None,
        pack_pos_names=list(POS6),
        lists_file=None, lists_md5=None,          # lists come from the tokenizer
        weight_gate=dict(weight_gate or dict(probe_prompt=LLAMA_PROBE_PROMPT, norm_min=None, maxabs_min=None, argmax_expected=None)),
        injection_scale=None,
        cache_prefixes=[name],
        capture_version="v1-%s-%s" % (cle, court),
        beh_prefix=name, lens_prefix=name, lens_pF_col="pF",
        grille_positions=list(_GRILLE),
        verb_prefix=None,
        grid_readers=_grid_readers(name, m.get("sae") is not None),
    )


def lire_mesures(base, cle):
    # read the measures of a model
    m = REG.MODELES[cle]
    p = os.path.join(base, mesures_rel(cle))
    assert os.path.exists(p), "GATE MESURES E5 : %s absent. Lancer 01_mesures.py sur le cluster d abord." % p
    v = json.load(open(p, encoding="utf-8"))
    manque = [k for k in MESURES_E5_CLES if k not in v or v[k] is None]
    assert not manque, "GATE MESURES E5 : cles absentes de %s : %s" % (p, manque)
    assert v.get("model_id") == m["model_id"] and int(v.get("hs_layer")) == int(m["hs_layer"]), (
        "GATE MESURES E5 : %s decrit %r couche %r, le registre attend %r couche %r"
        % (p, v.get("model_id"), v.get("hs_layer"), m["model_id"], m["hs_layer"]))
    import math
    a = float(v["act_div"])
    assert a > 0 and math.log2(a).is_integer(), "GATE MESURES E5 : act_div=%r n est pas une puissance de deux" % a
    assert 0 <= int(v["giant_dim"]) < m["d_model"]
    assert float(v["norm_min"]) < float(v["norme_empreinte"]) and float(v["maxabs_min"]) < float(v["maxabs_empreinte"]), \
        "GATE MESURES E5 : les seuils doivent etre poses sous la mesure, avec marge"
    return v


def enregistrer_cellules(cle, mesures=None):
    # register the three cells of a model
    kw = {}
    if mesures is not None:
        kw = dict(act_div=float(mesures["act_div"]), giant_dim=int(mesures["giant_dim"]),
                  weight_gate=dict(probe_prompt=LLAMA_PROBE_PROMPT, norm_min=float(mesures["norm_min"]),
                                   maxabs_min=float(mesures["maxabs_min"]), argmax_expected=int(mesures["giant_dim"])))
    for court in _CONSTRUCTS:
        c = _construct(cle, court, **kw)
        CONFIGS[c.name] = c
    return REG.cellules(cle)


def selectionner(cle):
    # select the model of this process
    global CLE, LLAMA_CLE, LLAMA_MODEL_ID, LLAMA_HS_LAYER, LLAMA_D_MODEL, LLAMA_N_LAYERS, LLAMA_N_HS
    global LLAMA_ACT_DIV, LLAMA_GIANT_DIM, MESURES_E5_REL, SAE_ACTIF, LLAMA_SAE_SPEC, LLAMA_CELLULES, MESSAGE_SYSTEME
    assert cle in REG.MODELES, "GATE MODELE : %r inconnu (%s)" % (cle, sorted(REG.MODELES))
    assert CLE in (None, cle), "GATE MODELE : %r deja selectionne dans ce processus, %r demande" % (CLE, cle)
    m = REG.MODELES[cle]
    CLE = LLAMA_CLE = cle
    LLAMA_MODEL_ID = m["model_id"]
    LLAMA_HS_LAYER = int(m["hs_layer"])
    LLAMA_D_MODEL = int(m["d_model"])
    LLAMA_N_LAYERS = int(m["n_layers"])
    LLAMA_N_HS = LLAMA_N_LAYERS + 1
    LLAMA_ACT_DIV = None
    LLAMA_GIANT_DIM = None
    LLAMA_WEIGHT_GATE.update(norm_min=None, maxabs_min=None, argmax_expected=None)
    MESURES_E5_REL = mesures_rel(cle)
    MESSAGE_SYSTEME = m["message_systeme"]
    LLAMA_SAE_SPEC = None
    if m.get("sae") is not None:
        LLAMA_SAE_SPEC = dict(m["sae"], d_expected=LLAMA_D_MODEL, hidden_states_lecture=LLAMA_HS_LAYER)
    SAE_ACTIF = LLAMA_SAE_SPEC is not None
    LLAMA_CELLULES[:] = enregistrer_cellules(cle)
    return m


def charger_mesures(base):
    # load the measures of the selected model
    assert CLE is not None, "GATE MODELE : selectionner(cle) d abord"
    return lire_mesures(base, CLE)


def appliquer_mesures(m):
    # apply the measures
    from dataclasses import replace
    global LLAMA_ACT_DIV, LLAMA_GIANT_DIM
    LLAMA_ACT_DIV = float(m["act_div"])
    LLAMA_GIANT_DIM = int(m["giant_dim"])
    LLAMA_WEIGHT_GATE.update(norm_min=float(m["norm_min"]), maxabs_min=float(m["maxabs_min"]), argmax_expected=int(m["giant_dim"]))
    for name in LLAMA_CELLULES:
        CONFIGS[name] = replace(CONFIGS[name], act_div=LLAMA_ACT_DIV, giant_dim=LLAMA_GIANT_DIM,
                                weight_gate=dict(LLAMA_WEIGHT_GATE))
    return CONFIGS


def mesures_appliquees():
    return bool(LLAMA_CELLULES) and all(
        CONFIGS[n].act_div is not None and CONFIGS[n].giant_dim is not None
        and CONFIGS[n].weight_gate.get("norm_min") is not None for n in LLAMA_CELLULES)


def model_config(M, exiger_mesures=True):
    # ModelConfig of the selected model
    assert CLE is not None, "GATE MODELE : selectionner(cle) d abord"
    if exiger_mesures:
        assert mesures_appliquees(), "GATE : appliquer_mesures(charger_mesures(base)) d abord (01_mesures non fait)"
        return M.ModelConfig(model_id=LLAMA_MODEL_ID, d_model=LLAMA_D_MODEL, n_layers=LLAMA_N_LAYERS, n_hs=LLAMA_N_HS,
                             hs_layer=LLAMA_HS_LAYER, act_div=LLAMA_ACT_DIV, giant_dim=LLAMA_GIANT_DIM,
                             trained_norm_min=LLAMA_WEIGHT_GATE["norm_min"], trained_max_min=LLAMA_WEIGHT_GATE["maxabs_min"])
    return M.ModelConfig(model_id=LLAMA_MODEL_ID, d_model=LLAMA_D_MODEL, n_layers=LLAMA_N_LAYERS, n_hs=LLAMA_N_HS,
                         hs_layer=LLAMA_HS_LAYER, act_div=1.0, giant_dim=None,
                         trained_norm_min=1e-6, trained_max_min=1e-6)


def register_llama_model(M, exiger_mesures=True):
    # add the selected model to the registry
    cfg = model_config(M, exiger_mesures=exiger_mesures)
    M.MODEL_REGISTRY[LLAMA_MODEL_ID] = cfg
    return cfg


if os.environ.get("NLA_MODELE"):
    selectionner(os.environ["NLA_MODELE"])
