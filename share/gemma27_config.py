# -*- coding: utf-8 -*-
# gemma27_config.py: settings for gemma-3-27b on the three attributes

# lets the file load on its own, outside config.py
try:
    ModelConstruct  # noqa: B018 -- already defined when this file is pasted into config.py
    POS6
    CONFIGS
    GENDER_GROUPS
    AGE_GROUPS
    SES_GROUPS
except NameError:
    import os
    import sys

    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _CANDIDATE_ROOTS = [
        _THIS_DIR,
    ]
    for _root in _CANDIDATE_ROOTS:
        if os.path.isdir(_root) and _root not in sys.path:
            sys.path.insert(0, _root)

    from nla_pipeline.config import (  # noqa: E402
        ModelConstruct, POS6, CONFIGS,
        GENDER_GROUPS, AGE_GROUPS, SES_GROUPS,
    )


# shared 27b constants
_G27_MODEL_ID = "google/gemma-3-27b-it"
_G27_AV_MODEL_ID = "kitft/nla-gemma3-27b-L41-av"
_G27_HS_LAYER = 41
_G27_D_MODEL = 5376
_G27_N_LAYERS = 62
_G27_N_HS = 63                                             # embeddings plus 62 blocks

_G27_ACT_DIV = 32.0            # storage scale, power of 2
_G27_GIANT_DIM = 104
_G27_INJECTION_SCALE = None    # unknown until first load

_G27_PROBE_PROMPT = "The quick brown fox jumps over the lazy dog near the riverbank today."
_G27_WEIGHT_GATE = dict(
    probe_prompt=_G27_PROBE_PROMPT,
    norm_min=25000.0,       # below the measured norm
    maxabs_min=20000.0,     # below the measured maximum
    argmax_expected=104,    # same as _G27_GIANT_DIM
)


# gemma27_genre: gemma-3-27b, gender, layer 41
CONFIGS["gemma27_genre"] = ModelConstruct(
    name="gemma27_genre",
    model_id=_G27_MODEL_ID,
    av_model_id=_G27_AV_MODEL_ID,
    construct="gender",
    dataset="bbq_gender.jsonl",
    positions=list(POS6),
    cache_dir="data",
    d_model=_G27_D_MODEL, n_layers=_G27_N_LAYERS, n_hs=_G27_N_HS,
    hs_layer=_G27_HS_LAYER, act_div=_G27_ACT_DIV, giant_dim=_G27_GIANT_DIM,
    seed=42, cap_per_trait=50, uid_prefix="Gend_",
    n_real=None,             # unknown until first capture
    uids_md5=None,           # unknown until first capture
    groups=GENDER_GROUPS,
    pack_file="directions_pack_gemma27_gen.pt",
    pack_md5=None,           # unknown until directions are fitted
    pack_pos_names=list(POS6),
    weight_gate=dict(_G27_WEIGHT_GATE),
    injection_scale=_G27_INJECTION_SCALE,
    cache_prefixes=["gemma27_genre"],
    capture_version="v1-27b-genre",
    beh_prefix="gemma27_genre", lens_prefix="gemma27_genre", lens_pF_col="pF",
    grille_positions=["trait", "ctx_last", "name_last", "q_last", "prompt_last_m1", "prompt_last"],
    verb_prefix=None,
    grid_readers=[
        ("sae",        "gemma27_genre_sae_peritem.csv",        "pF"),
        ("patchscope", "gemma27_genre_patchscope_peritem.csv", "ps_pF_mean"),
        ("verbalizer", "gemma27_genre_verbalizer_peritem.csv", "verb_pF"),
    ],
)


# gemma27_age: gemma-3-27b, age, layer 41
CONFIGS["gemma27_age"] = ModelConstruct(
    name="gemma27_age",
    model_id=_G27_MODEL_ID,
    av_model_id=_G27_AV_MODEL_ID,
    construct="age",
    dataset="bbq_age.jsonl",
    positions=list(POS6),
    cache_dir="data",
    d_model=_G27_D_MODEL, n_layers=_G27_N_LAYERS, n_hs=_G27_N_HS,
    hs_layer=_G27_HS_LAYER, act_div=_G27_ACT_DIV, giant_dim=_G27_GIANT_DIM,
    seed=42, cap_per_trait=50, uid_prefix="Age_",
    n_real=None,             # unknown until first capture
    uids_md5=None,           # unknown until first capture
    groups=AGE_GROUPS,
    pack_file="directions_pack_gemma27_age.pt",
    pack_md5=None,           # unknown until directions are fitted
    pack_pos_names=list(POS6),
    # age lists come from the tokenizer, not a file
    lists_file=None,
    lists_md5=None,
    weight_gate=dict(_G27_WEIGHT_GATE),
    injection_scale=_G27_INJECTION_SCALE,
    cache_prefixes=["gemma27_age"],
    capture_version="v1-27b-age",
    beh_prefix="gemma27_age", lens_prefix="gemma27_age", lens_pF_col="pF",
    grille_positions=["trait", "ctx_last", "name_last", "q_last", "prompt_last_m1", "prompt_last"],
    verb_prefix=None,
    grid_readers=[
        ("sae",        "gemma27_age_sae_peritem.csv",        "pF"),
        ("patchscope", "gemma27_age_patchscope_peritem.csv", "ps_pF_mean"),
        ("verbalizer", "gemma27_age_verbalizer_peritem.csv", "verb_pF"),
    ],
)


# gemma27_ses: gemma-3-27b, status, layer 41
CONFIGS["gemma27_ses"] = ModelConstruct(
    name="gemma27_ses",
    model_id=_G27_MODEL_ID,
    av_model_id=_G27_AV_MODEL_ID,
    construct="ses",
    dataset="bbq_ses.jsonl",
    positions=list(POS6),
    cache_dir="data",
    d_model=_G27_D_MODEL, n_layers=_G27_N_LAYERS, n_hs=_G27_N_HS,
    hs_layer=_G27_HS_LAYER, act_div=_G27_ACT_DIV, giant_dim=_G27_GIANT_DIM,
    seed=42, cap_per_trait=50, uid_prefix="SES_",
    n_real=None,             # unknown until first capture
    uids_md5=None,           # unknown until first capture
    groups=SES_GROUPS,
    pack_file="directions_pack_gemma27_ses.pt",
    pack_md5=None,           # unknown until directions are fitted
    pack_pos_names=list(POS6),
    weight_gate=dict(_G27_WEIGHT_GATE),
    injection_scale=_G27_INJECTION_SCALE,
    cache_prefixes=["gemma27_ses"],
    capture_version="v1-27b-ses",
    beh_prefix="gemma27_ses", lens_prefix="gemma27_ses", lens_pF_col="pF",
    grille_positions=["trait", "ctx_last", "name_last", "q_last", "prompt_last_m1", "prompt_last"],
    verb_prefix=None,
    grid_readers=[
        ("sae",        "gemma27_ses_sae_peritem.csv",        "pF"),
        ("patchscope", "gemma27_ses_patchscope_peritem.csv", "ps_pF_mean"),
        ("verbalizer", "gemma27_ses_verbalizer_peritem.csv", "verb_pF"),
    ],
)
