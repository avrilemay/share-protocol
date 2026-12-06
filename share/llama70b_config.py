# -*- coding: utf-8 -*-
# llama70b_config.py: settings for llama-3.3-70b

try:
    ModelConstruct                                              # set when run by exec
    POS6
    CONFIGS
except NameError:
    from nla_pipeline.config import ModelConstruct, POS6, CONFIGS   # noqa: E402
try:
    GENDER_GROUPS
    AGE_GROUPS
    SES_GROUPS
except NameError:
    from nla_pipeline.config import GENDER_GROUPS, AGE_GROUPS, SES_GROUPS   # noqa: E402


LLAMA_MODEL_ID = "meta-llama/Llama-3.3-70B-Instruct"
LLAMA_AV_MODEL_ID = "kitft/Llama-3.3-70B-NLA-L53-av"
LLAMA_CLE = "llama70b"                  # winobias and sbb model key
LLAMA_HS_LAYER = 53                     # output of block 52
LLAMA_D_MODEL = 8192
LLAMA_N_LAYERS = 80
LLAMA_N_HS = 81
LLAMA_INJECTION_SCALE = 30.0            # from the verbalizer settings
LLAMA_RMS_NORM_EPS = 1e-5               # from the model config
LLAMA_PROBE_PROMPT = "The quick brown fox jumps over the lazy dog near the riverbank today."   # do not change

# measured values, filled in later
LLAMA_ACT_DIV = None
LLAMA_GIANT_DIM = None
LLAMA_WEIGHT_GATE = dict(probe_prompt=LLAMA_PROBE_PROMPT, norm_min=None, maxabs_min=None, argmax_expected=None)

# sparse autoencoder, trained at layer 50
SAE_ACTIF = True
LLAMA_SAE_SPEC = dict(
    kind="goodfire",
    repo="Goodfire/Llama-3.3-70B-Instruct-SAE-l50",
    file="Llama-3.3-70B-Instruct-SAE-l50.pt",
    octets=4295264404,
    d_expected=LLAMA_D_MODEL,
    dict_size=65536,
    couche_entrainement=50,             # training layer
    hidden_states_entrainement=51,
    hidden_states_lecture=LLAMA_HS_LAYER,
    activation="relu",
    chargeur="nla_pipeline.readers.load_goodfire_sae",
)


def _grid_readers(name):
    g = []
    if SAE_ACTIF:
        g.append(("sae", "%s_sae_peritem.csv" % name, "pF"))
    g.append(("patchscope", "%s_patchscope_peritem.csv" % name, "ps_pF_mean"))
    g.append(("verbalizer", "%s_verbalizer_peritem.csv" % name, "verb_pF"))
    return g


_GRILLE = ["trait", "ctx_last", "name_last", "q_last", "prompt_last_m1", "prompt_last"]


def _construct(name, construct, dataset, uid_prefix, n_real, uids_md5, groups, pack_file, version):
    return ModelConstruct(
        name=name,
        model_id=LLAMA_MODEL_ID,
        av_model_id=LLAMA_AV_MODEL_ID,
        construct=construct,
        dataset=dataset,
        positions=list(POS6),
        cache_dir="data",
        d_model=LLAMA_D_MODEL, n_layers=LLAMA_N_LAYERS, n_hs=LLAMA_N_HS,
        hs_layer=LLAMA_HS_LAYER, act_div=LLAMA_ACT_DIV, giant_dim=LLAMA_GIANT_DIM,
        seed=42, cap_per_trait=50, uid_prefix=uid_prefix,
        n_real=n_real,
        uids_md5=uids_md5,
        groups=groups,
        pack_file=pack_file,
        pack_md5=None,                            # set after deriving directions
        pack_pos_names=list(POS6),
        lists_file=None, lists_md5=None,          # lists built from the tokenizer
        weight_gate=dict(LLAMA_WEIGHT_GATE),
        injection_scale=LLAMA_INJECTION_SCALE,
        cache_prefixes=[name],
        capture_version=version,
        beh_prefix=name, lens_prefix=name, lens_pF_col="pF",
        grille_positions=list(_GRILLE),
        verb_prefix=None,
        grid_readers=_grid_readers(name),
    )


CONFIGS["llama_genre"] = _construct("llama_genre", "gender", "bbq_gender.jsonl", "Gend_", 2100,
                                    "0ba9586c7fdabdebe378e59c6f796501", GENDER_GROUPS,
                                    "directions_pack_llama_gen.pt", "v1-llama70b-genre")
CONFIGS["llama_age"] = _construct("llama_age", "age", "bbq_age.jsonl", "Age_", 1580,
                                  "4a637a7ecb84febcc0b81fd30e9c5100", AGE_GROUPS,
                                  "directions_pack_llama_age.pt", "v1-llama70b-age")
CONFIGS["llama_ses"] = _construct("llama_ses", "ses", "bbq_ses.jsonl", "SES_", 1378,
                                  "062a018c321da9c640e92998cd595836", SES_GROUPS,
                                  "directions_pack_llama_ses.pt", "v1-llama70b-ses")

LLAMA_CELLULES = ["llama_genre", "llama_age", "llama_ses"]
