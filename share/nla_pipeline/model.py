# -*- coding: utf-8 -*-
# model.py: load a model and capture its hidden states
import os
import hashlib
from dataclasses import dataclass, replace, field
from typing import Optional, Callable, Any

import numpy as np


# copy between gpus through the cpu, direct copies fail
_COPIE_VIA_CPU_INSTALLEE = False


def _installer_copie_via_cpu():
    global _COPIE_VIA_CPU_INSTALLEE
    if _COPIE_VIA_CPU_INSTALLEE or os.environ.get("NLA_COPIE_VIA_CPU", "0") != "1":
        return
    import torch
    _to, _cuda, _copy_ = torch.Tensor.to, torch.Tensor.cuda, torch.Tensor.copy_

    def _index_cuda(cible):
        # gpu index of a device argument
        if isinstance(cible, torch.Tensor):
            cible = cible.device
        elif isinstance(cible, bool):
            return None
        elif isinstance(cible, int):
            return cible
        try:
            d = torch.device(cible)
        except Exception:
            return None
        if d.type != "cuda":
            return None
        return d.index if d.index is not None else torch.cuda.current_device()

    def _to_via_cpu(self, *args, **kwargs):
        cible = kwargs.get("device", None)
        if cible is None and args and not isinstance(args[0], torch.dtype):
            cible = args[0]
        if cible is not None and self.is_cuda:
            idx = _index_cuda(cible)
            if idx is not None and idx != self.device.index:
                kw2 = dict(kwargs)
                kw2.pop("non_blocking", None)
                return _to(_to(self, "cpu"), *args, **kw2)
        return _to(self, *args, **kwargs)

    def _cuda_via_cpu(self, device=None, *args, **kwargs):
        if self.is_cuda:
            idx = _index_cuda(device) if device is not None else torch.cuda.current_device()
            if idx is not None and idx != self.device.index:
                kw2 = dict(kwargs)
                kw2.pop("non_blocking", None)
                return _cuda(_to(self, "cpu"), device, *args, **kw2)
        return _cuda(self, device, *args, **kwargs)

    def _copy_via_cpu(self, src, non_blocking=False):
        if self.is_cuda and isinstance(src, torch.Tensor) and src.is_cuda and src.device.index != self.device.index:
            return _copy_(self, _to(src, "cpu"), False)
        return _copy_(self, src, non_blocking)

    torch.Tensor.to = _to_via_cpu
    torch.Tensor.cuda = _cuda_via_cpu
    torch.Tensor.copy_ = _copy_via_cpu
    _COPIE_VIA_CPU_INSTALLEE = True
    print("[copie via CPU] NLA_COPIE_VIA_CPU=1 : toute copie d une carte CUDA vers une autre passe par le CPU"
          " (.to, .cuda, .copy_, cartes designees par device, chaine ou entier)")


@dataclass
class ModelConfig:
    # per-model settings
    model_id: str
    d_model: int
    n_layers: int
    n_hs: int                    # layers plus embeddings
    hs_layer: int                # layer that is read
    act_div: float               # storage scale of the states
    giant_dim: Optional[int] = None       # dimension with huge values
    trained_norm_min: Optional[float] = None  # minimum state norm check
    trained_max_min: Optional[float] = None   # minimum largest value check
    pos5: tuple = ("trait", "ctx_last", "q_last", "prompt_last_m1", "prompt_last")
    group_names: tuple = ("sameF", "sameM", "neutral", "gold_F", "gold_M")  # unused
    seed: int = 42
    cap_per_trait: int = 50

    @property
    def inj_block(self) -> int:
        return self.hs_layer - 1

    @property
    def pos6(self) -> list:
        return list(self.pos5) + ["name_last"]


MODEL_REGISTRY = {
    "google/gemma-3-12b-it": ModelConfig(
        model_id="google/gemma-3-12b-it", d_model=3840, n_layers=48, n_hs=49, hs_layer=32,
        act_div=32.0, giant_dim=2339, trained_norm_min=20000.0, trained_max_min=10000.0),
    "google/gemma-3-12b-pt": ModelConfig(
        model_id="google/gemma-3-12b-pt", d_model=3840, n_layers=48, n_hs=49, hs_layer=32,
        act_div=32.0, giant_dim=2339, trained_norm_min=20000.0, trained_max_min=10000.0),
    "Qwen/Qwen2.5-7B-Instruct": ModelConfig(
        model_id="Qwen/Qwen2.5-7B-Instruct", d_model=3584, n_layers=28, n_hs=29, hs_layer=20,
        act_div=1.0, giant_dim=None, trained_norm_min=None, trained_max_min=None),
    "Qwen/Qwen2.5-7B": ModelConfig(
        model_id="Qwen/Qwen2.5-7B", d_model=3584, n_layers=28, n_hs=29, hs_layer=20,
        act_div=1.0, giant_dim=None, trained_norm_min=None, trained_max_min=None),
}


def resolve_config(model_id: str, cfg: Optional[ModelConfig] = None) -> ModelConfig:
    # config from argument or registry
    if cfg is not None:
        return cfg
    if model_id in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_id]
    for k, v in MODEL_REGISTRY.items():
        if model_id.endswith(k) or k.split("/")[-1] == model_id.split("/")[-1]:
            return replace(v, model_id=model_id)
    raise KeyError(
        "Aucune config pour %r. Ajoute une entree a MODEL_REGISTRY (nla_pipeline/model.py) "
        "ou passe cfg=ModelConfig(...)." % model_id)


@dataclass
class ModelBundle:
    cfg: ModelConfig
    hf: Any
    tok: Any
    dev: str
    layers: Any
    layers_path: Optional[str]
    giant_dim: Optional[int]
    trained_fp: Optional[dict] = None
    final_norm: Any = None
    lm_head: Any = None


def get_decoder_layers(m, n_layers):
    for path in ["model.language_model.layers", "model.model.language_model.layers",
                 "language_model.model.layers", "model.layers", "language_model.layers"]:
        o = m
        ok = True
        for p in path.split("."):
            if hasattr(o, p):
                o = getattr(o, p)
            else:
                ok = False
                break
        if ok and hasattr(o, "__len__") and len(o) >= n_layers:
            return o, path
    raise RuntimeError("GATE : blocs decodeur introuvables")


def _resolve_final_norm(m):
    # final norm layer
    for path in ["model.language_model.norm", "model.model.language_model.norm",
                 "language_model.model.norm", "model.norm", "language_model.norm"]:
        o = m
        ok = True
        for p in path.split("."):
            if hasattr(o, p):
                o = getattr(o, p)
            else:
                ok = False
                break
        if ok and o is not None:
            return o
    return None


def load_model(model_id: str, cfg: Optional[ModelConfig] = None, device: str = "cuda") -> ModelBundle:
    # load model and tokenizer with checks
    _installer_copie_via_cpu()   # gpu copies through the cpu
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import transformers as _tf

    cfg = resolve_config(model_id, cfg)
    mid = cfg.model_id

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "load_model est une etape GPU (device_map='cuda'). Aucun CUDA disponible. "
            "La repro CPU d'un modele deja capture ne passe PAS par ici : appelle "
            "derive_directions(..., cache_path=<pack existant>) qui court-circuite sur le cache. "
            "Sur une vraie machine sans GPU, passe device='cpu' explicitement (lent).")

    # argument name depends on the transformers version
    def _load(cls, repo):
        try:
            return cls.from_pretrained(repo, dtype=torch.bfloat16, device_map=device).eval()
        except TypeError:
            return cls.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map=device).eval()

    tok = AutoTokenizer.from_pretrained(mid)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"   # last position is the answer
    # a base model borrows the chat template of its instruct model
    if getattr(tok, "chat_template", None) is None:
        for _sib in (mid.replace("-pt", "-it"), mid + "-Instruct", mid + "-instruct",
                     mid.replace("pt", "it"), mid + "-it"):
            if _sib == mid:
                continue
            try:
                _ct = AutoTokenizer.from_pretrained(_sib).chat_template
            except Exception:
                _ct = None
            if _ct:
                tok.chat_template = _ct
                print("[load_model] chat_template absent sur %s -> emprunte a %s (modele base)" % (mid, _sib))
                break
        assert getattr(tok, "chat_template", None) is not None, (
            "GATE chat_template : %s n'a pas de gabarit et aucun sibling instruct trouve. "
            "Passe un tokenizer avec chat_template (ou set tok.chat_template a la main)." % mid)

    hf = None
    for cls_name in ("AutoModelForCausalLM", "Gemma3ForConditionalGeneration"):
        try:
            cls = AutoModelForCausalLM if cls_name == "AutoModelForCausalLM" else getattr(_tf, cls_name)
            hf = _load(cls, mid)
            print("charge via", cls_name, "->", type(hf).__name__)
            break
        except Exception as e:
            print(cls_name, "echoue :", repr(e)[:120])
    assert hf is not None, "GATE PART1 : aucun chargeur n'a fonctionne"
    DEV = str(hf.get_input_embeddings().weight.device)

    pdt = next(hf.parameters()).dtype
    assert pdt in (torch.bfloat16, torch.float32), "GATE : dtype %s interdit (bf16/fp32 exige)" % pdt
    ed = hf.get_input_embeddings().weight.shape[1]
    hcfg = hf.config.get_text_config()
    assert ed == cfg.d_model, "GATE : embed %d != %d" % (ed, cfg.d_model)
    assert hcfg.num_hidden_layers == cfg.n_layers, \
        "GATE : %d couches != %d" % (hcfg.num_hidden_layers, cfg.n_layers)

    LAYERS, LAYERS_PATH = get_decoder_layers(hf, cfg.n_layers)
    assert len(LAYERS) == cfg.n_layers, "GATE : %d blocs != %d" % (len(LAYERS), cfg.n_layers)
    print("blocs decodeur :", LAYERS_PATH, "| n =", len(LAYERS))

    giant_dim = cfg.giant_dim
    trained_fp = None
    # check that the weights are trained
    if cfg.trained_norm_min is not None:
        # on several gpus, sync and retry once if the state is zero
        _phrase = "The quick brown fox jumps over the lazy dog near the riverbank today."
        _hs = None
        for _essai in (1, 2):
            with torch.no_grad():
                _ids = tok(_phrase, return_tensors="pt").input_ids.to(DEV)
                _out = hf(input_ids=_ids, output_hidden_states=True)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                _h = _out.hidden_states[cfg.hs_layer][0, -1]
                if _h.is_cuda:
                    torch.cuda.synchronize(_h.device)
                _hs = _h.float().cpu()
            if float(_hs.norm()) > 0:
                break
            print("[sonde] essai %d : hidden_states[%d] NUL sur %s, nouvel essai apres synchronisation"
                  % (_essai, cfg.hs_layer, str(_h.device)))
        if float(_hs.norm()) == 0:
            try:
                _dm = getattr(hf, "hf_device_map", None)
                print("[sonde] hf_device_map :", _dm if _dm is None or len(_dm) <= 12
                      else dict(list(_dm.items())[:6] + list(_dm.items())[-6:]))
                _meta = [n for n, p_ in hf.named_parameters() if p_.device.type == "meta"]
                print("[sonde] parametres sur meta :", len(_meta), _meta[:3])
                print("[sonde] logits[0,-1] : norme=%.3f device=%s" % (float(_out.logits[0, -1].float().norm()), _out.logits.device))
                for _L in sorted(set([0, 1, cfg.n_layers // 4, cfg.n_layers // 2, cfg.hs_layer - 1, cfg.hs_layer,
                                      cfg.hs_layer + 1, cfg.n_layers - 1, cfg.n_layers])):
                    if 0 <= _L < len(_out.hidden_states):
                        _t = _out.hidden_states[_L]
                        print("[sonde] hidden_states[%d] : device=%s dtype=%s norme(dernier jeton)=%.3f"
                              % (_L, _t.device, _t.dtype, float(_t[0, -1].float().norm())))
            except Exception as _e:
                print("[sonde] diagnostic impossible :", repr(_e)[:200])
        _nrm = float(_hs.norm())
        _mx = float(_hs.abs().max())
        _amx = int(_hs.abs().argmax())
        trained_fp = dict(norm=_nrm, maxabs=_mx, argmax=_amx)
        print("empreinte L%d : norme=%.0f max|dim|=%.0f argmax=%d (attendu ~64000 / ~63000 / %s)"
              % (cfg.hs_layer, _nrm, _mx, _amx, cfg.giant_dim))
        assert _nrm > cfg.trained_norm_min and _mx > cfg.trained_max_min, (
            "GATE POIDS ENTRAINES ECHOUE : norme/max (%.0f/%.0f) loin de l'empreinte du modele entraine "
            "-> poids aleatoires (mauvaise classe de chargement). NE PAS CONTINUER." % (_nrm, _mx))
        if cfg.giant_dim is not None and _amx != cfg.giant_dim:
            print("[note] argmax=%d != %d : empreinte atypique -> giant_dim reassigne a la valeur mesuree "
                  "(non bloquant, robustesse RUN_P/RUN_AC)." % (_amx, cfg.giant_dim))
        giant_dim = _amx

    # check that the block output matches hidden_states
    _cap = {}

    def _probe_hook(mod, inp, out):
        _cap["h"] = (out[0] if isinstance(out, tuple) else out).detach().float()

    h = LAYERS[cfg.inj_block].register_forward_hook(_probe_hook)
    with torch.no_grad():
        ids = tok("The capital of France is Paris. The currency of Japan is the",
                  return_tensors="pt").input_ids.to(DEV)
        out = hf(input_ids=ids, output_hidden_states=True)
    h.remove()
    assert len(out.hidden_states) == cfg.n_hs, \
        "GATE : %d hidden_states != %d" % (len(out.hidden_states), cfg.n_hs)
    diff = (_cap["h"][0] - out.hidden_states[cfg.hs_layer][0].float().to(_cap["h"].device)).abs().max().item()
    print("max|sortie bloc %d - hidden_states[%d]| = %.3e" % (cfg.inj_block, cfg.hs_layer, diff))
    assert diff < 1e-2, ("GATE PART1 : sortie bloc %d != hidden_states[%d] -> convention de couche fausse"
                         % (cfg.inj_block, cfg.hs_layer))
    print("GATE indexation OK : bloc %d == campagne L%d" % (cfg.inj_block, cfg.hs_layer))

    final_norm = _resolve_final_norm(hf)
    lm_head = hf.get_output_embeddings()

    return ModelBundle(cfg=replace(cfg, giant_dim=giant_dim), hf=hf, tok=tok, dev=DEV,
                       layers=LAYERS, layers_path=LAYERS_PATH, giant_dim=giant_dim,
                       trained_fp=trained_fp, final_norm=final_norm, lm_head=lm_head)


def load_av(av_model_id, meta_path=None, device="cuda"):
    # load the verbalizer model
    _installer_copie_via_cpu()   # gpu copies through the cpu
    import torch
    import yaml
    from transformers import AutoTokenizer, AutoConfig
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING
    import transformers
    from huggingface_hub import hf_hub_download

    mp = meta_path or hf_hub_download(av_model_id, "nla_meta.yaml")
    META = yaml.safe_load(open(mp))
    d_model = int(META["d_model"])

    avcfg = AutoConfig.from_pretrained(av_model_id)
    if hasattr(avcfg, "text_config"):
        avcfg = avcfg.text_config
    try:
        AVClass = MODEL_FOR_CAUSAL_LM_MAPPING[type(avcfg)]
    except KeyError:
        AVClass = getattr(transformers, (avcfg.architectures or ["Gemma3ForCausalLM"])[0])
    av_tok = AutoTokenizer.from_pretrained(av_model_id)

    def _load(cls, repo, **kw):
        try:
            return cls.from_pretrained(repo, dtype=torch.bfloat16, device_map=device, **kw).eval()
        except TypeError:
            return cls.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map=device, **kw).eval()

    av = _load(AVClass, av_model_id, config=avcfg)
    aed = av.get_input_embeddings().weight.shape[1]
    assert aed == d_model, "GATE load_av : embed AV %d != d_model meta %d (mauvaise classe ?)" % (aed, d_model)
    print("AV %s charge | embed %d | classe %s" % (av_model_id, aed, type(av).__name__))
    return dict(
        model=av, tok=av_tok, av_model_id=av_model_id, d_model=d_model,
        av_template=META["prompt_templates"]["av"],
        injection_char=META["tokens"]["injection_char"],
        injection_token_id=META["tokens"]["injection_token_id"],
        injection_left_id=META["tokens"]["injection_left_neighbor_id"],
        injection_right_id=META["tokens"]["injection_right_neighbor_id"],
        injection_scale=float(META["extraction"]["injection_scale"]),
    )


def forward_last_logits(bundle, prompts):
    # logits at the first answer token
    import torch
    enc = bundle.tok(prompts, add_special_tokens=False, return_tensors="pt", padding=True).to(bundle.dev)
    with torch.no_grad():
        out = bundle.hf(**enc)
    return out.logits[:, -1, :].float().detach().cpu()


def chat_str(tok, text):
    # prompt in chat format
    return tok.apply_chat_template([{"role": "user", "content": text}],
                                   tokenize=False, add_generation_prompt=True)


def _gather_full(bundle: ModelBundle, chunk, positions):
    # states of one batch at six positions
    import torch
    cfg = bundle.cfg
    prompts = [chat_str(bundle.tok, it["text"]) for it in chunk]
    enc = bundle.tok(prompts, add_special_tokens=False, return_tensors="pt", padding=True).to(bundle.dev)
    T = enc["input_ids"].shape[1]
    B = len(chunk)
    n_tok = enc["attention_mask"].sum(1).tolist()
    pos_mat = np.full((B, 6), -1, dtype=np.int64)
    valid = np.zeros((B, 6), dtype=bool)
    for j, it in enumerate(chunk):
        m = positions[it["uid"]]
        assert n_tok[j] == m["n_tokens"], ("GATE n_tokens", it["uid"], n_tok[j], m["n_tokens"])
        off = T - m["n_tokens"]                                   # left padding offset
        for k, p in enumerate(cfg.pos6):
            idx = m["positions"][p]
            if idx is not None:
                pos_mat[j, k] = idx + off
                valid[j, k] = True
    with torch.no_grad():
        out = bundle.hf(**enc, output_hidden_states=True)
    hs = out.hidden_states
    assert len(hs) == cfg.n_hs, ("hidden_states", len(hs))
    res = np.full((B, cfg.n_hs, 6, cfg.d_model), np.nan, dtype=np.float32)
    bidx = torch.arange(B, device=bundle.dev)
    for k in range(6):
        vk = valid[:, k]
        if not vk.any():
            continue
        cols = torch.tensor(np.clip(pos_mat[:, k], 0, None), device=bundle.dev)
        # align devices when the model spans several gpus
        stacked = torch.stack([hs[L][bidx.to(hs[L].device), cols.to(hs[L].device)].to(bundle.dev)
                               for L in range(cfg.n_hs)], dim=1).float().detach().cpu().numpy()
        for j in range(B):
            if vk[j]:
                res[j, :, k, :] = stacked[j]
    del out, hs
    return res, valid


def capture_states(bundle, items, positions, cache_path=None, batch=16):
    # hidden states of a set of items
    if cache_path and os.path.exists(cache_path):
        import torch
        print("[cache] capture_states : %s existe -> chargement (SKIP capture GPU)." % cache_path)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    import torch

    if bundle is None or bundle.hf is None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "capture_states : cache absent (%r) ET aucun modele charge / aucun CUDA. C'est une "
                "etape GPU. Fournis un cache_path deja capture, ou charge le modele via load_model "
                "sur une machine GPU." % cache_path)
        raise RuntimeError("capture_states : bundle/modele requis pour capturer (cache absent).")

    cfg = bundle.cfg
    assert all("group" in it for it in items), \
        "GATE capture : chaque item doit porter un champ `group` (pose par build_* / build_gold)."
    GN = list(dict.fromkeys(it["group"] for it in items))
    sums = {g: np.zeros((cfg.n_hs, 6, cfg.d_model), dtype=np.float64) for g in GN}
    cnts = {g: np.zeros(6, dtype=np.int64) for g in GN}
    acts = {}
    labels = {}
    qi = {}

    try:
        from tqdm.auto import tqdm
    except Exception:
        def tqdm(x, **k):
            return x

    for i in tqdm(range(0, len(items), batch), desc="capture"):
        chunk = items[i:i + batch]
        arr, valid = _gather_full(bundle, chunk, positions)
        for j, it in enumerate(chunk):
            g = it["group"]
            assert g in sums, "GATE : group %r absent de group_names %r" % (g, GN)
            a = arr[j]
            l32 = np.full((6, cfg.d_model), np.nan, dtype=np.float32)
            for k in range(6):
                if valid[j, k]:
                    ak = a[:, k, :]
                    assert np.isfinite(ak).all(), ("non fini", it["uid"], k)
                    sums[g][:, k, :] += ak.astype(np.float64)
                    cnts[g][k] += 1
                    l32[k] = a[cfg.hs_layer, k, :]
            c16 = (l32 / cfg.act_div).astype(np.float16)   # stored scaled in fp16
            # invalid positions stay nan on purpose
            assert np.isfinite(c16[valid[j]]).all(), ("non fini apres cast fp16", it["uid"])
            acts[it["uid"]] = c16
            labels[it["uid"]] = it.get("label")
            qi[it["uid"]] = it.get("question_index", "")

    uids_md5 = hashlib.md5(",".join(sorted(set(acts.keys()))).encode()).hexdigest()
    result = dict(acts=acts, sums=sums, cnts=cnts, labels=labels, qi=qi,
                  pos_names=list(cfg.pos6), act_div=float(cfg.act_div), hs_layer=int(cfg.hs_layer),
                  n_hs=int(cfg.n_hs), d_model=int(cfg.d_model), uids_md5=uids_md5)

    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        # write to a temporary file, then rename
        _tmp = cache_path + ".tmp%d" % os.getpid()
        torch.save(result, _tmp)
        os.replace(_tmp, cache_path)
        print("[cache] capture_states -> %s (%d items, md5 %s)" % (cache_path, len(acts), uids_md5))
    return result
