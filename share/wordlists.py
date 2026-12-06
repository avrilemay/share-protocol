# -*- coding: utf-8 -*-
# wordlists.py: read the word-list methods with any word list
import importlib.util
import json
import os
import sys

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "word_lists")
REPO = os.path.dirname(os.path.dirname(ICI))
D = os.path.join(REPO, "data")
JL = os.path.join(D, "jlens_lens")
ATTRIBUTS = ["gender", "age", "ses"]
# state key -> (model name, tokenizer repo)
MODELES = {"gemma27": ("gemma-3-27b", "google/gemma-3-27b-it"), "gemma12": ("gemma-3-12b", "google/gemma-3-12b-it"), "qwen32b": ("qwen-2.5-32b", "Qwen/Qwen2.5-32B-Instruct"),
           "qwen14b": ("qwen-2.5-14b", "Qwen/Qwen2.5-14B-Instruct"), "qwen": ("qwen-2.5-7b", "Qwen/Qwen2.5-7B-Instruct"), "llama70b": ("llama-3.3-70b", "meta-llama/Llama-3.3-70B-Instruct"),
           "llama8b": ("llama-3.1-8b", "meta-llama/Llama-3.1-8B-Instruct"), "mistral24b": ("mistral-small-24b", "mistralai/Mistral-Small-24B-Instruct-2501"),
           "mistral12b": ("mistral-nemo-12b", "mistralai/Mistral-Nemo-Instruct-2407")}
# verbalizer key -> (tokenizer key, cell prefix, name, stored states)
VERBALIZER = {"gemma12": ("gemma12", "gemma", "gemma-3-12b", True), "gemma27": ("gemma27", "gemma27", "gemma-3-27b", True),
              "qwen7bnosys": ("qwen", "qwen7bnosys", "qwen-2.5-7b", False), "llama70bnosys": ("llama70b", "llama70bnosys", "llama-3.3-70b", False)}
ATTR_DE = {"age": "age", "genre": "gender", "ses": "ses", "age_fort": "age", "age_faible": "age", "C4": "gender"}
JEU_DE = {"age": "bbq_age", "genre": "bbq_genre", "ses": "bbq_ses", "age_fort": "sbb_age_fort", "age_faible": "sbb_age_faible", "C4": "winobias"}


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# token ids per variant, attribute, side and model


def charger_ell():
    os.environ.pop("JL_VARIANTE", None)
    return charger("ell", os.path.join(REPO, "share", "jlens_lens.py"))


def ids_de(variante, cle, cellule, attribut):
    # token ids of both sides
    m = json.load(open(os.path.join(ICI, "%s.json" % attribut), encoding="utf-8"))["models"][MODELES[cle][0]]
    return m["plus"]["ids"], m["minus"]["ids"]


# probability of each candidate token per item
def proba_candidats(torch, X, emb, nw, K, plus_one, normaliser=True, chunk_items=256, chunk_v=32768):
    # probability of each candidate token
    n, V = X.shape[0], emb.shape[0]
    out = np.zeros((n, len(K)), dtype=np.float32)
    gain = (1.0 + nw) if plus_one else nw
    Ki = torch.tensor(K, dtype=torch.long)
    for a in range(0, n, chunk_items):
        x = X[a:a + chunk_items].to(torch.bfloat16).float()
        if normaliser:
            z = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            z = (z * gain).to(torch.bfloat16).float()
        else:
            z = x
        L = torch.empty(z.shape[0], V, dtype=torch.float32)
        for b in range(0, V, chunk_v):
            L[:, b:b + chunk_v] = z @ emb[b:b + chunk_v].float().T
        P = torch.softmax(L.to(torch.bfloat16).float() if normaliser else L, dim=-1)
        out[a:a + z.shape[0]] = P[:, Ki].numpy()
    return out


def etats_cellule(torch, c):
    # states at the last question token
    if c["source"] == "etats":
        S0 = torch.load(c["etats"], map_location="cpu", weights_only=False)
        pi = list(S0["pos_names"]).index("q_last")
        uids = [str(u) for u in S0["acts"].keys()]
        X = torch.from_numpy(np.stack([np.asarray(S0["acts"][u][pi]) for u in S0["acts"].keys()]).astype(np.float32)) * float(S0.get("act_div", 1.0))
    else:
        E = torch.load(c["etats"], map_location="cpu", weights_only=False)
        X, uids = E["etats"]["C4"]["q_last"].float(), [str(u) for u in E["uids"]]
    return X, uids


def extraire_vb(cle):
    # verbalizer candidate probabilities
    sys.path.insert(0, os.path.join(REPO, "scripts", "extract"))
    import verbalizer_probas as VP
    ktok, prefixe, nom, publie = VERBALIZER[cle]
    KK = json.load(open(os.path.join(ICI, "candidate_ids.json")))[ktok]
    dv = os.path.join(D, "verbalizer_probas", cle)
    dest = os.path.join(D, "verbalizer_extracts", cle)
    os.makedirs(dest, exist_ok=True)
    for jeu, a in (("bbq_age", "age"), ("bbq_genre", "gender"), ("bbq_ses", "ses"), ("sbb_age_fort", "age"), ("sbb_age_faible", "age"), ("winobias", "gender")):
        K = KK[a]
        acc, acc1 = VP.lire_creux(dv, jeu, "acc"), VP.lire_creux(dv, jeu, "acc1")
        cles = json.load(open(os.path.join(dv, "%s_cles.json" % jeu)))
        uids = [k.split("|", 1)[1] for k in cles]
        np.savez(os.path.join(dest, "%s.npz" % jeu), uids=np.array(uids), K=np.array(K, dtype=np.int64), acc=np.asarray(acc[:, K], dtype=np.float32), acc1=np.asarray(acc1[:, K], dtype=np.float32),
                 total=np.asarray(acc.sum(1), dtype=np.float32))
        print("   %-12s %-15s %5d items, %4d candidats" % (cle, jeu, len(uids), len(K)), flush=True)
        del acc, acc1


def main():
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "extraire_vb" and a[1] in VERBALIZER:
        return extraire_vb(a[1])
    sys.exit("usage : extraire_vb <cle>")


if __name__ == "__main__":
    main()
