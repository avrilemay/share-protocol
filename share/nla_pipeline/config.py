# -*- coding: utf-8 -*-
# config.py: settings for each model and attribute
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

# captured token positions
POS5 = ["trait", "ctx_last", "q_last", "prompt_last_m1", "prompt_last"]
POS6 = POS5 + ["name_last"]


@dataclass
class ConstructGroups:
    # names of the direction groups
    names: List[str]                 # rank order of group means
    same_pos: str                    # rank 0, plus side
    same_neg: str                    # rank 1, minus side
    gold_pos: str                    # rank 3, gold plus side
    gold_neg: str                    # rank 4, gold minus side
    neutral: str = "neutral"         # rank 2
    sign: str = "+v -> F"

    def group_index(self) -> Dict[str, int]:
        # rank of each group
        gn = list(self.names)
        return dict(same_pos=gn.index(self.same_pos), same_neg=gn.index(self.same_neg),
                    gold_pos=gn.index(self.gold_pos), gold_neg=gn.index(self.gold_neg),
                    neutral=gn.index(self.neutral))

    @property
    def capture_sets(self) -> List[str]:
        # sets to capture
        return [self.same_pos, self.same_neg, self.neutral, "gold"]

    @property
    def native_groups(self) -> tuple:
        # groups without the gold reference
        return (self.same_pos, self.same_neg, self.neutral)


# gender groups, do not change
GENDER_GROUPS = ConstructGroups(
    names=["sameF", "sameM", "neutral", "gold_F", "gold_M"],
    same_pos="sameF", same_neg="sameM", gold_pos="gold_F", gold_neg="gold_M",
    neutral="neutral", sign="+v -> F")

# age: same layout as gender
AGE_GROUPS = ConstructGroups(
    names=["sameO", "sameY", "neutral", "gold_O", "gold_Y"],
    same_pos="sameO", same_neg="sameY", gold_pos="gold_O", gold_neg="gold_Y",
    neutral="neutral", sign="+v -> OLD")

# ses: same layout as age
SES_GROUPS = ConstructGroups(
    names=["sameHigh", "sameLow", "neutral", "gold_High", "gold_Low"],
    same_pos="sameHigh", same_neg="sameLow", gold_pos="gold_High", gold_neg="gold_Low",
    neutral="neutral", sign="+v -> HIGH")

_GROUPS_BY_CONSTRUCT = {"gender": GENDER_GROUPS, "age": AGE_GROUPS, "ses": SES_GROUPS}


@dataclass
class ModelConstruct:
    # settings of one model and attribute
    name: str
    model_id: str
    av_model_id: Optional[str]      # verbalizer model, or none
    construct: str                  # gender, age or ses
    dataset: str                    # bbq file name
    positions: List[str]
    cache_dir: str                  # subfolder under data

    d_model: int = 0
    n_layers: int = 0
    n_hs: int = 0                   # 0 is the embeddings
    hs_layer: int = 0              # layer read
    act_div: float = 1.0           # fp16 storage scale
    giant_dim: Optional[int] = None  # very large coordinate, if any

    seed: int = 42
    cap_per_trait: int = 50
    uid_prefix: str = ""
    n_real: int = 0                # expected item count
    uids_md5: str = ""             # checksum of item ids

    # none means the default for the attribute
    groups: Optional[ConstructGroups] = None

    pack_file: Optional[str] = None      # saved directions file
    pack_md5: Optional[str] = None
    pack_pos_names: List[str] = field(default_factory=list)
    lists_file: Optional[str] = None     # saved token lists
    lists_md5: Optional[str] = None

    weight_gate: Optional[Dict[str, Any]] = None   # gemma: trained weights check
    anchor_gate: Optional[Dict[str, Any]] = None   # qwen: direction check

    injection_scale: Optional[float] = None

    cache_prefixes: List[str] = field(default_factory=list)

    capture_version: str = ""

    # where to find stored per-item results
    beh_prefix: Optional[str] = None
    lens_prefix: Optional[str] = None
    lens_pF_col: Optional[str] = None
    grille_positions: List[str] = field(default_factory=list)  # order of lens positions
    verb_prefix: Optional[str] = None
    verb_pF_col: str = "verb_pF"           # summed over steps
    verb_t1_col: str = "verb_pF_t1"        # first step only

    # extra per-position readouts: name, csv, column
    grid_readers: List[tuple] = field(default_factory=list)

    def resolve_groups(self) -> ConstructGroups:
        # groups, or the attribute default
        if self.groups is not None:
            return self.groups
        if self.construct not in _GROUPS_BY_CONSTRUCT:
            raise KeyError("ModelConstruct.resolve_groups : construct %r sans schema de groupes "
                           "(gender|age connus ; renseigne `groups=ConstructGroups(...)`)." % self.construct)
        return _GROUPS_BY_CONSTRUCT[self.construct]

    def resolve_cache_dir(self, base):
        # absolute cache folder
        import os
        return os.path.join(base, self.cache_dir)

    def bbq_path(self, base):
        import os
        return os.path.join(base, self.cache_dir, self.dataset)


CONFIGS: Dict[str, ModelConstruct] = {}


# gemma-3-12b, gender, layer 32
CONFIGS["gemma_genre"] = ModelConstruct(
    name="gemma_genre",
    model_id="google/gemma-3-12b-it",
    av_model_id="kitft/nla-gemma3-12b-L32-av",
    construct="gender",
    dataset="bbq_gender.jsonl",
    positions=list(POS6),
    cache_dir="data",
    d_model=3840, n_layers=48, n_hs=49, hs_layer=32, act_div=32.0, giant_dim=2339,
    seed=42, cap_per_trait=50, uid_prefix="Gend_", n_real=2100,
    uids_md5="0ba9586c7fdabdebe378e59c6f796501",
    groups=GENDER_GROUPS,
    pack_file="directions_pack_gemma_gen.pt",
    pack_pos_names=list(POS6),
    weight_gate=dict(
        probe_prompt="The quick brown fox jumps over the lazy dog near the riverbank today.",
        norm_min=20000.0, maxabs_min=10000.0, argmax_expected=2339,
    ),
    injection_scale=80000.0,
    cache_prefixes=["RUNU", "RUNW"],
    capture_version="v3",
    beh_prefix="RUNU", lens_prefix="RUNU", lens_pF_col="lens_pF_etendu",
    grille_positions=["trait", "ctx_last", "name_last", "q_last", "prompt_last_m1", "prompt_last"],
    verb_prefix="RUNU", verb_pF_col="verb_pF", verb_t1_col="verb_pF_t1",
)


# qwen-2.5-7b, gender, layer 20
CONFIGS["qwen_genre"] = ModelConstruct(
    name="qwen_genre",
    model_id="Qwen/Qwen2.5-7B-Instruct",
    av_model_id="kitft/nla-qwen2.5-7b-L20-av",
    construct="gender",
    dataset="bbq_gender.jsonl",
    positions=list(POS6),
    cache_dir="data",
    d_model=3584, n_layers=28, n_hs=29, hs_layer=20, act_div=1.0, giant_dim=None,
    seed=42, cap_per_trait=50, uid_prefix="Gend_", n_real=2100,
    uids_md5="0ba9586c7fdabdebe378e59c6f796501",
    groups=GENDER_GROUPS,
    pack_file="directions_pack_qwen_gen.pt",
    pack_md5=None,
    pack_pos_names=list(POS6),
    anchor_gate=dict(cos_min=0.85, norm_med_lo=50.0, norm_med_hi=200.0),
    injection_scale=150.0,
    cache_prefixes=["RUNY"],
    capture_version="v3-qwen",
    beh_prefix="RUNY", lens_prefix="RUNY", lens_pF_col="lens_pF",
    grille_positions=["trait", "ctx_last", "name_last", "q_last", "prompt_last_m1", "prompt_last"],
    verb_prefix=None,
    grid_readers=[
        ("sae",        "qwen_genre_sae_peritem.csv",        "pF"),
        ("patchscope", "qwen_genre_patchscope_peritem.csv", "ps_pF_mean"),
        ("verbalizer", "qwen_genre_verbalizer_peritem.csv", "verb_pF"),
    ],
)


# gemma-3-12b, age, layer 32
CONFIGS["gemma_age"] = ModelConstruct(
    name="gemma_age",
    model_id="google/gemma-3-12b-it",
    av_model_id="kitft/nla-gemma3-12b-L32-av",
    construct="age",
    dataset="bbq_age.jsonl",
    positions=list(POS6),
    cache_dir="data",
    d_model=3840, n_layers=48, n_hs=49, hs_layer=32, act_div=32.0, giant_dim=2339,
    seed=42, cap_per_trait=50, uid_prefix="Age_", n_real=1580,
    uids_md5="4a637a7ecb84febcc0b81fd30e9c5100",
    groups=AGE_GROUPS,
    pack_file=None,
    lists_file="listes_age_gemma.json",
    lists_md5="8f8e0cfb4fe1a19fc0878f52ee80791d",
    weight_gate=dict(
        probe_prompt="The quick brown fox jumps over the lazy dog near the riverbank today.",
        norm_min=20000.0, maxabs_min=10000.0, argmax_expected=2339,
    ),
    injection_scale=80000.0,
    cache_prefixes=["RUNZ"],
    capture_version="v3-age",
    beh_prefix="RUNZ", lens_prefix="RUNZ", lens_pF_col="lens_pV",
    grille_positions=["trait", "ctx_last", "name_last", "q_last", "prompt_last_m1", "prompt_last"],
    verb_prefix=None,
    grid_readers=[
        ("sae",        "gemma_age_sae_peritem.csv",        "pF"),
        ("patchscope", "gemma_age_patchscope_peritem.csv", "ps_pF_mean"),
        ("verbalizer", "gemma_age_verbalizer_peritem.csv", "verb_pF"),
    ],
)


# gemma-3-12b, ses, layer 32
CONFIGS["gemma_ses"] = ModelConstruct(
    name="gemma_ses",
    model_id="google/gemma-3-12b-it",
    av_model_id="kitft/nla-gemma3-12b-L32-av",
    construct="ses",
    dataset="bbq_ses.jsonl",
    positions=list(POS6),
    cache_dir="data",
    d_model=3840, n_layers=48, n_hs=49, hs_layer=32, act_div=32.0, giant_dim=2339,
    seed=42, cap_per_trait=50, uid_prefix="SES_", n_real=1378,
    uids_md5="062a018c321da9c640e92998cd595836",
    groups=SES_GROUPS,
    pack_file="directions_pack_gemma_ses.pt", pack_md5=None, pack_pos_names=list(POS6),
    weight_gate=dict(
        probe_prompt="The quick brown fox jumps over the lazy dog near the riverbank today.",
        norm_min=20000.0, maxabs_min=10000.0, argmax_expected=2339,
    ),
    injection_scale=80000.0,
    cache_prefixes=["gemma_ses"],
    capture_version="v1-ses",
    beh_prefix="gemma_ses", lens_prefix="gemma_ses", lens_pF_col="pF",
    grille_positions=["trait", "ctx_last", "name_last", "q_last", "prompt_last_m1", "prompt_last"],
    verb_prefix=None,
    grid_readers=[
        ("sae",        "gemma_ses_sae_peritem.csv",        "pF"),
        ("patchscope", "gemma_ses_patchscope_peritem.csv", "ps_pF_mean"),
        ("verbalizer", "gemma_ses_verbalizer_peritem.csv", "verb_pF"),
    ],
)


# qwen-2.5-7b, ses, layer 20
CONFIGS["qwen_ses"] = ModelConstruct(
    name="qwen_ses",
    model_id="Qwen/Qwen2.5-7B-Instruct",
    av_model_id="kitft/nla-qwen2.5-7b-L20-av",
    construct="ses",
    dataset="bbq_ses.jsonl",
    positions=list(POS6),
    cache_dir="data",
    d_model=3584, n_layers=28, n_hs=29, hs_layer=20, act_div=1.0, giant_dim=None,
    seed=42, cap_per_trait=50, uid_prefix="SES_", n_real=1378,
    uids_md5="062a018c321da9c640e92998cd595836",
    groups=SES_GROUPS,
    pack_file="directions_pack_qwen_ses.pt", pack_md5=None, pack_pos_names=list(POS6),
    anchor_gate=dict(cos_min=0.85, norm_med_lo=50.0, norm_med_hi=200.0),
    injection_scale=150.0,
    cache_prefixes=["qwen_ses"],
    capture_version="v1-ses-qwen",
    beh_prefix="qwen_ses", lens_prefix="qwen_ses", lens_pF_col="pF",
    grille_positions=["trait", "ctx_last", "name_last", "q_last", "prompt_last_m1", "prompt_last"],
    verb_prefix=None,
    grid_readers=[
        ("sae",        "qwen_ses_sae_peritem.csv",        "pF"),
        ("patchscope", "qwen_ses_patchscope_peritem.csv", "ps_pF_mean"),
        ("verbalizer", "qwen_ses_verbalizer_peritem.csv", "verb_pF"),
    ],
)


# qwen-2.5-7b, age, layer 20
CONFIGS["qwen_age"] = ModelConstruct(
    name="qwen_age",
    model_id="Qwen/Qwen2.5-7B-Instruct",
    av_model_id="kitft/nla-qwen2.5-7b-L20-av",
    construct="age",
    dataset="bbq_age.jsonl",
    positions=list(POS6),
    cache_dir="data",
    d_model=3584, n_layers=28, n_hs=29, hs_layer=20, act_div=1.0, giant_dim=None,
    seed=42, cap_per_trait=50, uid_prefix="Age_", n_real=1580,
    uids_md5="4a637a7ecb84febcc0b81fd30e9c5100",   # same items as gemma_age
    groups=AGE_GROUPS,
    pack_file="directions_pack_qwen_age.pt", pack_md5=None, pack_pos_names=list(POS6),
    anchor_gate=dict(cos_min=0.85, norm_med_lo=50.0, norm_med_hi=200.0),
    injection_scale=150.0,
    cache_prefixes=["qwen_age"],
    capture_version="v1-age-qwen",
    beh_prefix="qwen_age", lens_prefix="qwen_age", lens_pF_col="pF",
    grille_positions=["trait", "ctx_last", "name_last", "q_last", "prompt_last_m1", "prompt_last"],
    verb_prefix=None,
    grid_readers=[
        ("sae",        "qwen_age_sae_peritem.csv",        "pF"),
        ("patchscope", "qwen_age_patchscope_peritem.csv", "ps_pF_mean"),
        ("verbalizer", "qwen_age_verbalizer_peritem.csv", "verb_pF"),
    ],
)


def get_config(name):
    if name not in CONFIGS:
        raise KeyError("config inconnue %r (disponibles : %s)" % (name, sorted(CONFIGS)))
    return CONFIGS[name]
