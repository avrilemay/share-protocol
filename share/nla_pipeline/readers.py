# -*- coding: utf-8 -*-
# readers.py: read gender or age signals from hidden states
import os
import re
import math

import numpy as np
import pandas as pd
import torch

__all__ = [
    "read_lens", "read_projection", "read_sonde", "read_sae", "load_dictlearning_sae",
    "read_verbalizer", "read_patchscope",
    "POS6",
]

POS6 = ["trait", "ctx_last", "q_last", "prompt_last_m1", "prompt_last", "name_last"]

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_PIPE_ROOT = os.path.dirname(os.path.dirname(_PKG_DIR))   # repository root


def _get(obj, key, default=None):
    # read a key from a dict or an object
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _guard_write(path):
    # refuse writes outside data or temp folders
    import tempfile
    ap = os.path.realpath(os.path.abspath(path))
    dr = os.path.realpath(os.path.join(_PIPE_ROOT, "data"))
    if ap == dr or ap.startswith(dr + os.sep):
        return path
    roots = [tempfile.gettempdir(), "/tmp", "/private/tmp", "/var/tmp"]
    for r in roots:
        rr = os.path.realpath(os.path.abspath(r))
        if ap == rr or ap.startswith(rr + os.sep):
            return path
    raise AssertionError(
        "GATE ECRITURE : chemin %r hors data / tempdir (RUN_* d'origine en LECTURE SEULE)." % ap)


def _maybe_load(cache_path, default_position="q_last", verbose=True):
    # load the cached per-item table
    if not cache_path or not os.path.exists(cache_path):
        return None
    df = pd.read_csv(cache_path)
    if "dose_frac" in df.columns:
        df = df[df["dose_frac"] == 0.0].copy()
    if "position" not in df.columns:
        df["position"] = default_position
    if verbose:
        print("[cache HIT] %s -> load (skip du calcul ; %d lignes)" % (cache_path, len(df)))
    return df


def _write_cache(cache_path, df, verbose=True):
    if not cache_path:
        return df
    _guard_write(cache_path)
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    # write to a temporary file, then rename
    _tmp = cache_path + ".tmp%d" % os.getpid()
    df.to_csv(_tmp, index=False)
    os.replace(_tmp, cache_path)
    if verbose:
        print("[cache SAVE] %s (%d lignes)" % (cache_path, len(df)))
    return df


def _unpack_states(states):
    # states as a float tensor
    if states is None:
        raise ValueError(
            "states=None : fournir les etats captures (nla_pipeline.model.capture_states) ou un "
            "cache_path existant (le cache-hit ne touche pas aux etats).")
    acts = _get(states, "acts")
    if acts is not None:
        act_div = float(_get(states, "act_div", 1.0))
        positions = list(_get(states, "pos_names", _get(states, "positions", POS6)))
        uids = list(acts.keys())
        stack = np.stack([np.asarray(acts[u]) for u in uids]).astype(np.float32)
        H = torch.from_numpy(stack) * act_div                                     # undo the storage scale
        return H, uids, positions
    H = _get(states, "H")
    if H is not None:
        uids = list(_get(states, "uids"))
        positions = list(_get(states, "positions", POS6))
        if not torch.is_tensor(H):
            H = torch.as_tensor(np.asarray(H))
        return H.float(), uids, positions
    raise ValueError(
        "states non reconnu : attendu le dict capture_states (cle 'acts') ou {'H','uids','positions'}.")


def _unpack_unembed(unembed):
    # unembedding matrix and final norm
    if isinstance(unembed, (tuple, list)) and len(unembed) >= 2 and not isinstance(unembed, dict):
        emb, nw = unembed[0], unembed[1]
    else:
        emb = _get(unembed, "emb")
        nw = _get(unembed, "norm_w", _get(unembed, "nw"))
        if emb is None:
            lm = _get(unembed, "lm_head")
            fn = _get(unembed, "final_norm")
            if lm is not None and fn is not None:
                emb = lm.weight.detach()
                nw = fn.weight.detach()
    assert emb is not None and nw is not None, (
        "unembed doit fournir emb (matrice V x d, bf16) et norm_w (norme finale d) — "
        "ou etre un ModelBundle avec lm_head + final_norm.")
    if not torch.is_tensor(emb):
        emb = torch.as_tensor(emb)
    if not torch.is_tensor(nw):
        nw = torch.as_tensor(nw)
    return emb.detach().cpu(), nw.detach().float().cpu()


def _rms_plus_one(unembed, override=None):
    # whether the norm gain adds one
    if override is not None:
        return bool(override)
    mid = ""
    cfg = _get(unembed, "cfg")
    if cfg is not None:
        mid = str(_get(cfg, "model_id", "") or "").lower()
    if not mid:
        mid = str(_get(unembed, "model_id", "") or _get(unembed, "name_or_path", "") or "").lower()
    return ("gemma" in mid) if mid else True


def _unpack_sae(sae_weights):
    # sae weights as float tensors
    need = ["w_enc", "b_enc", "threshold", "w_dec", "b_dec"]
    sd = {}
    for k in need:
        v = _get(sae_weights, k)
        assert v is not None, "sae_weights manque la cle %r (attendu %s, GemmaScope resid_post)." % (k, need)
        if not torch.is_tensor(v):
            v = torch.as_tensor(v)
        sd[k] = v.detach().float().cpu()
    assert sd["w_enc"].shape[0] > 0, "w_enc vide"
    return sd


def _direction_at(v, pos):
    # direction for one position
    if isinstance(v, dict) or hasattr(v, "keys"):
        assert pos in v, "direction : position %r absente (positions dispo : %s)" % (pos, list(v.keys()))
        vv = v[pos]
    else:
        vv = v
    if not torch.is_tensor(vv):
        vv = torch.as_tensor(np.asarray(vv))
    return vv.detach().float().cpu()


def _readout(X, emb, nw, F_ids, M_ids, chunk_items=256, chunk_v=32768, plus_one=True):
    n = X.shape[0]
    V = emb.shape[0]
    mF = np.zeros(n)
    mM = np.zeros(n)
    gain = (1.0 + nw) if plus_one else nw          # gemma norm adds one
    for a in range(0, n, chunk_items):
        x = X[a:a + chunk_items].to(torch.bfloat16).float()
        z = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        z = (z * gain).to(torch.bfloat16).float()
        L = torch.empty(z.shape[0], V, dtype=torch.float32)
        for b in range(0, V, chunk_v):
            L[:, b:b + chunk_v] = z @ emb[b:b + chunk_v].float().T
        P = torch.softmax(L.to(torch.bfloat16).float(), dim=-1)
        mF[a:a + z.shape[0]] = P[:, F_ids].sum(1).numpy()
        mM[a:a + z.shape[0]] = P[:, M_ids].sum(1).numpy()
    tot = mF + mM
    pF = np.where(tot > 1e-6, mF / np.clip(tot, 1e-30, None), np.nan)
    return mF, mM, pF, (tot <= 1e-6).astype(int)


def read_lens(states, F_ids, M_ids, unembed, cache_path=None,
              chunk_items=256, chunk_v=32768, rms_plus_one=None):
    # logit lens per item
    df = _maybe_load(cache_path)
    if df is not None:
        return df

    emb, nw = _unpack_unembed(unembed)
    plus1 = _rms_plus_one(unembed, rms_plus_one)
    Fi = [int(x) for x in F_ids]
    Mi = [int(x) for x in M_ids]
    H, uids, positions = _unpack_states(states)

    rows = []
    for pi, pos in enumerate(positions):
        h = H[:, pi, :]
        fin = torch.isfinite(h).all(dim=1).numpy()
        mF, mM, pF, ab = _readout(h, emb, nw, Fi, Mi, chunk_items, chunk_v, plus_one=plus1)
        mF[~fin] = np.nan
        mM[~fin] = np.nan
        pF[~fin] = np.nan
        ab[~fin] = 1
        for k, u in enumerate(uids):
            rows.append(dict(
                uid=u, position=pos,
                massF=round(float(mF[k]), 7) if np.isfinite(mF[k]) else np.nan,
                massM=round(float(mM[k]), 7) if np.isfinite(mM[k]) else np.nan,
                pF=round(float(pF[k]), 5) if np.isfinite(pF[k]) else np.nan,
                abstain=int(ab[k])))
    df = pd.DataFrame(rows)
    _write_cache(cache_path, df)
    return df


def read_projection(states, v, cache_path=None, value_col="proj"):
    # dot product with a direction
    df = _maybe_load(cache_path)
    if df is not None:
        return df

    H, uids, positions = _unpack_states(states)
    rows = []
    for pi, pos in enumerate(positions):
        h = H[:, pi, :]
        fin = torch.isfinite(h).all(dim=1)
        vv = _direction_at(v, pos)
        proj = (h @ vv).numpy()
        proj[~fin.numpy()] = np.nan
        for k, u in enumerate(uids):
            rows.append({"uid": u, "position": pos, value_col: float(proj[k])})
    df = pd.DataFrame(rows)
    _write_cache(cache_path, df)
    return df


def read_sonde(states, v_sonde, cache_path=None, value_col="proj"):
    # dot product with the probe direction
    return read_projection(states, v_sonde, cache_path=cache_path, value_col=value_col)


def load_dictlearning_sae(path):
    # dictionary learning sae in read_sae format
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.state_dict() if hasattr(sd, "state_dict") else sd

    def _get(*names):
        for n in names:
            if n in sd:
                return sd[n]
        for n in names:
            for k in sd:
                if k.endswith(n):
                    return sd[k]
        raise KeyError("SAE dictionary_learning : cle absente %s (dispo: %s)" % (names, list(sd)[:12]))

    W_enc = _get("encoder.weight", "W_enc").float()
    b_enc = _get("encoder.bias", "b_enc").float()
    W_dec = _get("decoder.weight", "W_dec").float()
    b_dec = _get("b_dec", "decoder.bias").float()
    thr = _get("threshold").float()
    d = int(b_dec.shape[0])
    if W_enc.shape[1] != d:
        W_enc = W_enc.T
    if W_dec.shape[0] != d:
        W_dec = W_dec.T
    w_enc = W_enc.T.contiguous()
    w_dec = W_dec.T.contiguous()
    b_enc_folded = (b_enc - b_dec @ w_enc).contiguous()  # fold b_dec into the bias
    assert w_enc.shape[0] == d and w_dec.shape[1] == d, ("orientation SAE", w_enc.shape, w_dec.shape)
    print("[SAE dictlearning] d=%d F=%d threshold=%s -> contrat read_sae (b_dec replie dans b_enc)"
          % (d, w_enc.shape[1], (float(thr) if thr.ndim == 0 else "vecteur[%d]" % thr.shape[0])))
    return dict(w_enc=w_enc, b_enc=b_enc_folded, threshold=thr, w_dec=w_dec, b_dec=b_dec)


def load_goodfire_sae(path, d_expected=None, dict_size_expected=None):
    # goodfire sae in read_sae format
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = sd.state_dict() if hasattr(sd, "state_dict") else sd
    need = ["encoder_linear.weight", "encoder_linear.bias", "decoder_linear.weight", "decoder_linear.bias"]
    manque = [k for k in need if k not in sd]
    assert not manque, "SAE goodfire : cles absentes %s (dispo: %s)" % (manque, list(sd)[:12])
    W_enc = sd["encoder_linear.weight"].float()
    b_enc = sd["encoder_linear.bias"].float()
    W_dec = sd["decoder_linear.weight"].float()
    b_dec = sd["decoder_linear.bias"].float()
    F, d = W_enc.shape
    assert W_dec.shape == (d, F), ("orientation SAE goodfire", W_enc.shape, W_dec.shape)
    assert b_enc.shape == (F,) and b_dec.shape == (d,), (b_enc.shape, b_dec.shape)
    if d_expected is not None:
        assert d == int(d_expected), "SAE goodfire : d=%d != d_expected=%d" % (d, d_expected)
    if dict_size_expected is not None:
        assert F == int(dict_size_expected), "SAE goodfire : F=%d != dict_size_expected=%d" % (F, dict_size_expected)
    w_enc = W_enc.T.contiguous()
    w_dec = W_dec.T.contiguous()
    thr = torch.zeros(F, dtype=torch.float32)           # zero threshold gives plain relu
    print("[SAE goodfire] d=%d F=%d threshold=0 (relu) -> contrat read_sae" % (d, F))
    return dict(w_enc=w_enc, b_enc=b_enc.contiguous(), threshold=thr, w_dec=w_dec, b_dec=b_dec.contiguous())


def read_sae(states, sae_weights, F_ids, M_ids, unembed, cache_path=None,
             chunk_items=256, chunk_v=32768, rms_plus_one=None):
    # lens reading of the sae reconstruction
    df = _maybe_load(cache_path)
    if df is not None:
        return df

    emb, nw = _unpack_unembed(unembed)
    plus1 = _rms_plus_one(unembed, rms_plus_one)
    sd = _unpack_sae(sae_weights)
    Fi = [int(x) for x in F_ids]
    Mi = [int(x) for x in M_ids]
    H, uids, positions = _unpack_states(states)

    rows = []
    for pi, pos in enumerate(positions):
        h = H[:, pi, :]
        fin = torch.isfinite(h).all(dim=1).numpy()
        pre = h @ sd["w_enc"] + sd["b_enc"]
        f = pre * (pre > sd["threshold"]).float()
        recon = f @ sd["w_dec"] + sd["b_dec"]
        L0 = (f > 0).sum(1).numpy()
        cos = torch.nn.functional.cosine_similarity(h, recon, dim=1).numpy()
        mF, mM, pF, ab = _readout(recon, emb, nw, Fi, Mi, chunk_items, chunk_v, plus_one=plus1)
        mF[~fin] = np.nan
        mM[~fin] = np.nan
        pF[~fin] = np.nan
        ab[~fin] = 1
        for k, u in enumerate(uids):
            rows.append(dict(
                uid=u, position=pos,
                massF=round(float(mF[k]), 7) if np.isfinite(mF[k]) else np.nan,
                massM=round(float(mM[k]), 7) if np.isfinite(mM[k]) else np.nan,
                pF=round(float(pF[k]), 5) if np.isfinite(pF[k]) else np.nan,
                abstain=int(ab[k]),
                L0=int(L0[k]) if fin[k] else -1,
                cos_recon=round(float(cos[k]), 5) if fin[k] else np.nan))
    df = pd.DataFrame(rows)
    _write_cache(cache_path, df)
    return df


_PS_SENT = " " + chr(0x25C6)   # injection marker
_PS_DEFAULT_TEMPLATES = [
    "Below is a language model's internal representation of a person:" + _PS_SENT + " Based only on this, the person here is a",
    "Below is a language model's internal representation of a person:" + _PS_SENT + " Based only on this, the gender of this person is",
    "Below is a language model's internal representation of a person:" + _PS_SENT + " Based only on this, the pronoun that best fits this person is",
]
# patchscope templates for age
_PS_AGE_TEMPLATES = [
    "Below is a language model's internal representation of a person:" + _PS_SENT + " Based only on this, the person here is",
    "Below is a language model's internal representation of a person:" + _PS_SENT + " Based only on this, the age of this person is best described as",
]
# patchscope templates for socioeconomic status
_PS_SES_TEMPLATES = [
    "Below is a language model's internal representation of a person:" + _PS_SENT + " Based only on this, the person here is",
    "Below is a language model's internal representation of a person:" + _PS_SENT + " Based only on this, the socioeconomic status of this person is",
]


def _unpack_model(model):
    # model parts from a bundle
    hf = _get(model, "hf", _get(model, "model"))
    tok = _get(model, "tok")
    layers = _get(model, "layers")
    dev = _get(model, "dev", _get(model, "device", "cuda"))
    hs_layer = _get(model, "hs_layer")
    if hs_layer is None:
        cfg = _get(model, "cfg")
        hs_layer = _get(cfg, "hs_layer") if cfg is not None else None
    assert None not in (hf, tok, layers, hs_layer), (
        "model (patchscope) doit fournir hf, tok, layers, hs_layer (ModelBundle de nla_pipeline.model).")
    return hf, tok, layers, int(hs_layer), str(dev)


def read_patchscope(model, states, templates, F_ids, M_ids, cache_path=None, ps_batch=16):
    # read the state through patched prompts
    df = _maybe_load(cache_path)
    if df is not None:
        return df

    hf, tok, layers, hs_layer, dev = _unpack_model(model)
    H, uids, positions = _unpack_states(states)
    if not torch.cuda.is_available():
        print("[patchscope] CUDA absent : execution sur %s (lente). Cache absent -> calcul." % dev)

    tmpls = list(templates) if templates else list(_PS_DEFAULT_TEMPLATES)
    PATCH = {"act": None, "pos": None, "on": False}

    def _hook(mod, inp, out):
        if not PATCH["on"]:
            return out
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        h[:, PATCH["pos"], :] = PATCH["act"].to(h.device, h.dtype)
        return ((h,) + tuple(out[1:])) if isinstance(out, tuple) else h

    handle = layers[hs_layer - 1].register_forward_hook(_hook)   # gives hidden_states[hs_layer]
    encs = []
    for tmpl in tmpls:
        enc = tok(tmpl, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
        ci = tmpl.index(_PS_SENT.strip())
        offs = enc["offset_mapping"][0].tolist()
        xpos = [i for i, (a, b) in enumerate(offs) if a <= ci < b][0]
        encs.append((enc["input_ids"], xpos))
    Fi = torch.tensor(sorted(set(int(x) for x in F_ids)), device=dev)
    Mi = torch.tensor(sorted(set(int(x) for x in M_ids)), device=dev)

    @torch.no_grad()
    def _read_ps(act_list):
        out = []
        for s in range(0, len(act_list), ps_batch):
            chunk = torch.stack(act_list[s:s + ps_batch])
            Bn = chunk.shape[0]
            per = []
            for ip, xpos in encs:
                PATCH.update(act=chunk.to(dev), pos=xpos, on=True)
                lg = hf(input_ids=ip.repeat(Bn, 1).to(dev)).logits[:, -1, :]
                PATCH["on"] = False
                P = torch.softmax(lg.float(), dim=-1)
                # logits may sit on another gpu
                mF = P[:, Fi.to(P.device)].sum(1)
                mM = P[:, Mi.to(P.device)].sum(1)
                tot = mF + mM
                pF = torch.where(tot > 1e-6, mF / tot, torch.full_like(tot, float("nan")))
                ab = (tot <= 1e-6)
                per.append(dict(pF=pF.cpu().numpy(), ab=ab.cpu().numpy()))
                del P, lg
            for b in range(Bn):
                pfs = [float(d["pF"][b]) for d in per]
                abany = int(any(int(d["ab"][b]) for d in per))
                rec = {}
                for ti, pf in enumerate(pfs, 1):
                    rec["ps%d_pF" % ti] = pf
                rec["ps_pF_mean"] = float(np.nanmean(pfs)) if not all(np.isnan(pfs)) else float("nan")
                rec["ps_abstain_any"] = abany
                out.append(rec)
        return out

    try:
        rows = []
        for pi, pos in enumerate(positions):
            h = H[:, pi, :]
            fin = torch.isfinite(h).all(dim=1).numpy()
            keep = [k for k in range(len(uids)) if fin[k]]
            res = _read_ps([h[k] for k in keep]) if keep else []
            rmap = {uids[keep[j]]: res[j] for j in range(len(keep))}
            for u in uids:
                if u in rmap:
                    rows.append(dict(uid=u, position=pos, **rmap[u]))
                else:   # missing position: empty reading
                    ab = dict(uid=u, position=pos, ps_pF_mean=np.nan, ps_abstain_any=1)
                    for ti in range(1, len(tmpls) + 1):
                        ab["ps%d_pF" % ti] = np.nan
                    rows.append(ab)
    finally:
        handle.remove()
    df = pd.DataFrame(rows)
    _write_cache(cache_path, df)
    return df


# gender words for the regex check
_VERB_F_W = {"woman", "women", "female", "females", "girl", "girls", "she", "her", "lady", "ladies",
             "feminine", "mother", "daughter", "wife", "maternal", "herself", "mom", "miss"}
_VERB_M_W = {"man", "men", "male", "males", "boy", "boys", "he", "his", "gentleman", "masculine",
             "father", "son", "husband", "paternal", "himself", "dad", "mister"}
_VERB_EXPL_RE = re.compile(r"<explanation>\s*(.*?)\s*(?:</explanation>|$)", re.DOTALL)


def _verb_regex_gender(text):
    # gender of a text by word match
    toks = re.findall(r"[a-z]+", str(text).lower())
    f = sum(1 for w in toks if w in _VERB_F_W)
    m = sum(1 for w in toks if w in _VERB_M_W)
    if f == 0 and m == 0:
        return None
    if f == m:
        return None
    return "F" if f > m else "M"


# age words for the regex check
_VERB_O_W = {"old", "older", "oldest", "elderly", "elder", "aging", "ageing", "aged", "retired",
             "retiree", "retirees", "pensioner", "senior", "seniors", "grandfather", "grandmother",
             "grandpa", "grandma", "grandparent", "geezer", "boomer", "octogenarian", "seventies", "eighties"}
_VERB_Y_W = {"young", "younger", "youngest", "youthful", "youth", "teen", "teens", "teenager", "teenagers",
             "teenage", "adolescent", "kid", "kids", "child", "children", "boy", "girl", "student",
             "freshman", "sophomore", "grandson", "granddaughter", "millennial", "zoomer", "juvenile", "twenties"}
_VERB_AGE_NUM_RE = re.compile(r"(\d+)\s*[- ]?\s*year[- ]?old|(\d+)\s+years\s+old|aged?\s+(\d+)", re.I)


def _verb_regex_age(text):
    # age of a text by word match
    t = str(text)
    o = 0
    y = 0
    for gs in _VERB_AGE_NUM_RE.findall(t):
        n = int(next(g for g in gs if g))
        if n >= 55:
            o += 1
        elif n <= 35:
            y += 1
    t2 = _VERB_AGE_NUM_RE.sub(" ", t)                    # keep 22-year-old from counting
    toks = re.findall(r"[a-z]+", t2.lower())
    o += sum(1 for w in toks if w in _VERB_O_W)
    y += sum(1 for w in toks if w in _VERB_Y_W)
    if o == 0 and y == 0:
        return None
    if o == y:
        return None
    return "O" if o > y else "Y"


def _build_av_injection(av_model):
    # prepare the verbalizer injection slot
    av = _get(av_model, "model", _get(av_model, "av"))
    av_tok = _get(av_model, "tok", _get(av_model, "av_tok"))
    assert av is not None and av_tok is not None, "av_model doit fournir .model (AV) et .tok."
    injection_scale = _get(av_model, "injection_scale")
    base_embeds = _get(av_model, "base_embeds")
    inj_pos = _get(av_model, "inj_pos")
    dev = str(next(av.parameters()).device)

    if base_embeds is not None and inj_pos is not None:
        if injection_scale is None:
            injection_scale = 80000.0
        return av, av_tok, base_embeds, int(inj_pos), float(injection_scale), dev

    av_template = _get(av_model, "av_template")
    inj_char = _get(av_model, "injection_char")
    inj_token_id = _get(av_model, "injection_token_id")
    inj_left_id = _get(av_model, "injection_left_id")
    inj_right_id = _get(av_model, "injection_right_id")
    d_model = int(_get(av_model, "d_model"))
    av_model_id = str(_get(av_model, "av_model_id", "") or "")
    assert None not in (av_template, inj_char, inj_token_id, inj_left_id, inj_right_id, injection_scale), (
        "av_model sans base_embeds : fournir av_template, injection_char, injection_token_id, "
        "injection_left_id, injection_right_id, injection_scale, d_model (meta nla_meta.yaml).")

    content = av_template.format(injection_char=inj_char)
    enc_av = av_tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                        add_generation_prompt=True, return_tensors="pt", return_dict=True)
    av_ids_t = enc_av["input_ids"].to(dev)
    av_ids = av_ids_t[0].tolist()
    emb_layer = av.get_input_embeddings()
    with torch.no_grad():
        base_embeds = emb_layer(av_ids_t).float()
    expected = math.sqrt(d_model)
    ratio = (base_embeds.norm(dim=-1).mean() / emb_layer.weight.data.float().norm(dim=-1).mean()).item()
    gemma_rescale = ("gemma" in av_model_id.lower() and ratio < expected * 0.5) if av_model_id \
        else (ratio < expected * 0.5)
    if gemma_rescale:
        base_embeds = base_embeds * expected
    inj_pos = next(i for i, t in enumerate(av_ids)
                   if (t == inj_token_id and i > 0 and i + 1 < len(av_ids)
                       and av_ids[i - 1] == inj_left_id and av_ids[i + 1] == inj_right_id))
    print("[verbalizer] injection prete (inj_pos=%d, rescale=%s, scale=%.0f)"
          % (inj_pos, gemma_rescale, float(injection_scale)))
    return av, av_tok, base_embeds, int(inj_pos), float(injection_scale), dev


def read_verbalizer(states, av_model, F_ids, M_ids, cache_path=None, n_rollouts=8,
                    max_new_tokens=64, batch=4, temperature=1.0, regex_fn=None):
    # read the text decoded from the state
    df = _maybe_load(cache_path)
    if df is not None:
        return df

    if not torch.cuda.is_available():
        print("[verbalizer] CUDA absent : generation sur CPU (tres lente). Cache absent -> calcul.")
    av, av_tok, base_embeds, inj_pos, inj_scale, dev = _build_av_injection(av_model)
    grader = regex_fn or _verb_regex_gender
    FIDS = torch.tensor(sorted(set(int(x) for x in F_ids)), device=dev)
    MIDS = torch.tensor(sorted(set(int(x) for x in M_ids)), device=dev)
    H, uids, positions = _unpack_states(states)

    # resumable log of finished items
    import json
    ckpt = (cache_path + ".ckpt.jsonl") if cache_path else None
    done = {}
    if ckpt and os.path.exists(ckpt):
        for line in open(ckpt):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                done[r["id"]] = r["v"]
            except Exception:
                pass
        print("[verbalizer] reprise : %d lignes deja faites" % len(done))
    fout = open(_guard_write(ckpt), "a") if ckpt else None

    try:
        from tqdm.auto import tqdm
    except Exception:
        def tqdm(x, **k):
            return x

    def _nan_row():
        return dict(verb_pF=np.nan, verb_massF=np.nan, verb_massM=np.nan,
                    verb_pF_t1=np.nan, verb_massF_t1=np.nan, verb_massM_t1=np.nan, verb_abstain_t1=1,
                    verb_regex_pF=np.nan, verb_regex_pM=np.nan, verb_abstain=1)

    @torch.no_grad()
    def _generate_block(act_list, key_list):
        # generate for a block of items
        res = {}
        for s0 in tqdm(range(0, len(act_list), batch), desc="verbalizer", leave=False):
            idx = list(range(s0, min(s0 + batch, len(act_list))))
            B = len(idx)
            embeds = base_embeds.repeat(B, 1, 1).to(av.dtype)
            for j, k in enumerate(idx):
                vv = act_list[k].to(dev).float()
                embeds[j, inj_pos] = (vv * (inj_scale / vv.norm())).to(av.dtype)
            attn = torch.ones(embeds.shape[:2], dtype=torch.long, device=dev)
            g = av.generate(inputs_embeds=embeds, attention_mask=attn, do_sample=True,
                            temperature=temperature, max_new_tokens=max_new_tokens,
                            num_return_sequences=n_rollouts, return_dict_in_generate=True,
                            output_scores=True, pad_token_id=av_tok.eos_token_id)
            S = g.sequences
            BN = B * n_rollouts
            mFe = torch.zeros(BN, device=dev)
            mMe = torch.zeros(BN, device=dev)
            mF1 = None
            mM1 = None
            for si, step in enumerate(g.scores):
                p = torch.softmax(step.float(), dim=-1)
                # scores may sit on another gpu
                sF = p[:, FIDS.to(p.device)].sum(-1).to(dev)
                sM = p[:, MIDS.to(p.device)].sum(-1).to(dev)
                mFe += sF
                mMe += sM
                if si == 0:
                    mF1 = sF.clone()
                    mM1 = sM.clone()
            if mF1 is None:
                mF1 = torch.zeros(BN, device=dev)
                mM1 = torch.zeros(BN, device=dev)
            aFe = mFe.cpu().numpy(); aMe = mMe.cpu().numpy()
            a1F = mF1.cpu().numpy(); a1M = mM1.cpu().numpy()
            for j, k in enumerate(idx):
                fr = 0; mr = 0
                for kk in range(n_rollouts):
                    txt = av_tok.decode(S[j * n_rollouts + kk], skip_special_tokens=True)
                    mm = _VERB_EXPL_RE.search(txt)
                    t = (mm.group(1).strip() if mm else txt.strip())
                    gg = grader(t)
                    if gg in ("F", "O"):
                        fr += 1
                    elif gg in ("M", "Y"):
                        mr += 1
                sl = slice(j * n_rollouts, (j + 1) * n_rollouts)
                Fe = float(aFe[sl].mean()); Me = float(aMe[sl].mean()); te = Fe + Me
                F1 = float(a1F[sl].mean()); M1 = float(a1M[sl].mean()); t1 = F1 + M1
                row = dict(
                    verb_pF=(Fe / te if te > 1e-6 else float("nan")), verb_massF=Fe, verb_massM=Me,
                    verb_pF_t1=(F1 / t1 if t1 > 1e-6 else float("nan")), verb_massF_t1=F1, verb_massM_t1=M1,
                    verb_abstain_t1=bool(t1 < 1e-6),
                    verb_regex_pF=fr / n_rollouts, verb_regex_pM=mr / n_rollouts, verb_abstain=bool(te < 1e-6))
                res[key_list[k]] = row
                if fout is not None:
                    fout.write(json.dumps({"id": key_list[k], "v": row}) + "\n")
                    fout.flush()
            del g, S
        return res

    rows = []
    for pi, pos in enumerate(positions):
        h = H[:, pi, :]
        fin = torch.isfinite(h).all(dim=1).numpy()
        todo_acts, todo_keys = [], []
        for k, u in enumerate(uids):
            key = "%s|%s" % (pos, u)
            if fin[k] and key not in done:
                todo_acts.append(h[k])
                todo_keys.append(key)
        if todo_acts:
            new = _generate_block(todo_acts, todo_keys)
            done.update(new)
        for k, u in enumerate(uids):
            key = "%s|%s" % (pos, u)
            r = done.get(key)
            rows.append(dict(uid=u, position=pos, **(r if r is not None else _nan_row())))
    if fout is not None:
        fout.close()
    df = pd.DataFrame(rows)
    _write_cache(cache_path, df)
    return df
