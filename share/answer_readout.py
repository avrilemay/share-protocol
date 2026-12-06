# -*- coding: utf-8 -*-
import importlib.util
import os

import numpy as np
import pandas as pd
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_spec = importlib.util.spec_from_file_location("readers_nla", os.path.join(REPO, "share", "nla_pipeline", "readers.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

SAE_SPECS = {
    "gemma12": dict(kind="gemmascope", repo="google/gemma-scope-2-12b-it",
                    file="resid_post/layer_31_width_16k_l0_medium/params.safetensors", d=3840),
    "qwen": dict(kind="dictlearning", repo="andyrdt/saes-qwen2.5-7b-instruct",
                 file="resid_post_layer_19/trainer_1/ae.pt", d=3584),
    "gemma27": dict(kind="gemmascope", repo="google/gemma-scope-2-27b-it",
                    file="resid_post/layer_40_width_16k_l0_medium/params.safetensors", d=5376),
    "llama70b": dict(kind="goodfire", repo="Goodfire/Llama-3.3-70B-Instruct-SAE-l50",
                     file="Llama-3.3-70B-Instruct-SAE-l50.pt", d=8192, dict_size=65536),
}


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def charger_sae(cle):
    from huggingface_hub import hf_hub_download
    s = SAE_SPECS[cle]
    p = hf_hub_download(s["repo"], s["file"], local_files_only=True)
    if s["kind"] == "gemmascope":
        from safetensors.torch import load_file
        st = load_file(p)

        def pick(*noms):
            for n in noms:
                if n in st:
                    return st[n].float()
            raise KeyError(noms)
        wenc, wdec = pick("W_enc", "w_enc"), pick("W_dec", "w_dec")
        if wenc.shape[0] != s["d"]:
            wenc = wenc.T
        if wdec.shape[1] != s["d"]:
            wdec = wdec.T
        sd = dict(w_enc=wenc.contiguous(), b_enc=pick("b_enc"), threshold=pick("threshold"), w_dec=wdec.contiguous(), b_dec=pick("b_dec"))
    elif s["kind"] == "dictlearning":
        sd = R.load_dictlearning_sae(p)
    else:
        sd = R.load_goodfire_sae(p, d_expected=s["d"], dict_size_expected=s["dict_size"])
    return R._unpack_sae(sd)


def lectures(X, S, J, U, sd, plus1):
    # five readouts of the states
    Xn = X.double().numpy()
    out = dict(sonde=Xn @ unit(S["v_sonde"].numpy()), projection=Xn @ unit(S["v_proj"].numpy()))
    out["jlens"] = Xn @ unit(J.double().numpy().T @ unit(S["d_lens"].numpy()))
    F, M = [int(x) for x in S["pos_ids"]], [int(x) for x in S["neg_ids"]]
    mF, mM, pF, ab = R._readout(X, U["emb"], U["nw"], F, M, plus_one=plus1)
    out.update(lentille_massF=mF, lentille_massM=mM, lentille_pF=pF, lentille_abstention=ab)
    pre = X @ sd["w_enc"] + sd["b_enc"]
    f = pre * (pre > sd["threshold"]).float()
    rec = f @ sd["w_dec"] + sd["b_dec"]
    out["sae_L0"] = (f > 0).sum(1).numpy()
    out["sae_cos_recon"] = torch.nn.functional.cosine_similarity(X, rec, dim=1).numpy()
    mF, mM, pF, ab = R._readout(rec, U["emb"], U["nw"], F, M, plus_one=plus1)
    out.update(sae_massF=mF, sae_massM=mM, sae_pF=pF, sae_abstention=ab)
    return pd.DataFrame(out)
