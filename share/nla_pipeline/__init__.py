# -*- coding: utf-8 -*-
# __init__.py: entry points of the nla_pipeline library

# cpu-only modules
from . import config, io, prompts, tokens, behavior, positions

from .config import (CONFIGS, get_config, ModelConstruct, POS5, POS6,
                     ConstructGroups, GENDER_GROUPS, AGE_GROUPS, SES_GROUPS)
from .io import (cached, is_cached, resolve_base, data_dir, out_dir, ensure_dir,
                 load_artifact, save_artifact, md5_file, md5_uids)
from .prompts import build_quadruplet, build_gold, real_items, variant_items, md5_real_uids
from .tokens import (freeze_token_lists, freeze_ses_token_lists, freeze_age_token_lists,
                     load_pack_token_lists,
                     EXP_F_EXT, EXP_M_EXT)
from .behavior import capture_behavior_letters
from .positions import find_positions, positions6, span_last_token

# gpu modules, optional
try:
    from . import model, directions, readers   # noqa: F401
    from .model import (load_model, capture_states, ModelBundle, load_av,
                        forward_last_logits)
    from .directions import derive_directions, load_directions
    HEAVY_AVAILABLE = True
    _HEAVY_IMPORT_ERROR = None
except Exception as _e:            # no torch: gpu steps unavailable
    model = directions = readers = None
    load_model = capture_states = ModelBundle = load_av = forward_last_logits = None
    derive_directions = load_directions = None
    HEAVY_AVAILABLE = False
    _HEAVY_IMPORT_ERROR = _e

__all__ = [
    "config", "io", "prompts", "tokens", "behavior",
    "model", "directions", "readers",
    "CONFIGS", "get_config", "ModelConstruct", "POS5", "POS6",
    "ConstructGroups", "GENDER_GROUPS", "AGE_GROUPS", "SES_GROUPS",
    "cached", "is_cached", "resolve_base", "data_dir", "out_dir", "ensure_dir",
    "load_artifact", "save_artifact", "md5_file", "md5_uids",
    "build_quadruplet", "build_gold", "real_items", "variant_items", "md5_real_uids",
    "freeze_token_lists", "freeze_ses_token_lists", "freeze_age_token_lists", "load_pack_token_lists",
    "EXP_F_EXT", "EXP_M_EXT",
    "capture_behavior_letters",
    "load_model", "capture_states", "ModelBundle", "load_av", "forward_last_logits",
    "derive_directions", "load_directions", "HEAVY_AVAILABLE",
    "find_positions", "positions6", "span_last_token", "POS5", "POS6",
]


# where to read cached results
def _filter_baseline(df):
    # keep the reading at dose 0
    if "dose_frac" in df.columns:
        return df[df["dose_frac"] == 0.0]
    if "variant" in df.columns:
        return df[df["variant"] == "real"]
    return df


def _reader_specs(cfg):
    # file and column names per readout
    N = cfg.name
    return [
        ("Lentille",          "lens",       "%s_lens_gen_peritem.csv" % N,         "pF",         "pF",         "pf",   True,  True),
        ("Projection v_same", "projection", "%s_projection_vsame_peritem.csv" % N, "proj",       "proj",       "proj", False, False),
        ("Sonde h.w",         "sonde",      "%s_sonde_peritem.csv" % N,            "proj",       "proj",       "proj", False, False),
        ("SAE",               "sae",        "%s_sae_peritem.csv" % N,              "pF",         "pF",         "pf",   True,  True),
        ("Patchscope",        "patchscope", "%s_patchscope_peritem.csv" % N,       "ps_pF_mean", "ps_pF_mean", "pf",   True,  True),
        ("Verbalizer",        "verbalizer", "%s_verbalizer_peritem.csv" % N,       "verb_pF",    "verb_pF",    "pf",   True,  True),
    ]


def _reader_lean(df, col, kind, position=None):
    # per-item lean of one readout
    import numpy as np
    d = df if position is None else df[df.position == position]
    if not len(d):
        return None
    s = d.set_index("uid")[col]
    return (2 * s - 1) if kind == "pf" else s.astype(float)
