# -*- coding: utf-8 -*-
# extract.py: per-item readouts for the control tests
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                      # noqa: E402
import numpy as np                      # noqa: E402

NDRAW, FENETRE, GRAINE = 100, 200, 20261118
HUB = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
O = C.RG.O


DEPOT = {"llama-3.2-3b": "meta-llama--Llama-3.2-3B-Instruct", "llama-3.1-8b": "meta-llama--Llama-3.1-8B-Instruct",
         "llama-3.3-70b": "meta-llama--Llama-3.3-70B-Instruct", "ministral-8b": "mistralai--Ministral-8B-Instruct-2410",
         "mistral-nemo-12b": "mistralai--Mistral-Nemo-Instruct-2407", "mistral-small-24b": "mistralai--Mistral-Small-24B-Instruct-2501"}


def tokenizer(nom):
    # tokenizer of a model family
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    if nom in DEPOT:
        return Tokenizer.from_file(glob.glob(HUB + "/models--%s/snapshots/*/tokenizer.json" % DEPOT[nom])[0])
    if nom.startswith("gemma"):
        return Tokenizer.from_file(glob.glob(HUB + "/models--google--gemma-3-12b-it/snapshots/*/tokenizer.json")[0])
    d = glob.glob(HUB + "/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*/")[0]
    t = Tokenizer(models.BPE.from_file(d + "vocab.json", d + "merges.txt"))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    return t


def reserve(tok, exclus):
    # word-like tokens
    v = tok.get_vocab()
    motif = re.compile(r"^[▁Ġ]?[A-Za-z]{2,}$")
    return np.array(sorted(i for s, i in v.items() if motif.match(s) and i not in exclus), dtype=np.int64)


def tirer(rng, pool, liste, pris):
    # random tokens near each listed id
    out = []
    for t in liste:
        j = int(np.searchsorted(pool, t))
        cand = [int(x) for x in pool[max(0, j - FENETRE // 2): j + FENETRE // 2] if int(x) not in pris]
        x = int(rng.choice(cand))
        pris.add(x)
        out.append(x)
    return out


def noms_des_items():
    # names in each bbq gender item
    sys.path.insert(0, os.path.join(C.REPO, "share"))
    import nla_pipeline as nlp
    cfg = nlp.CONFIGS["gemma_genre"]
    it = nlp.build_quadruplet(os.path.join(C.D, "inputs", "bbq_gender.jsonl"), construct=cfg.construct, seed=cfg.seed, cap=cfg.cap_per_trait, verbose=False)
    return {x["uid"]: (x["fname"], x["mname"]) for x in it if x["variant"] == "real"}


def main(nom, noms_seulement=False):
    import torch
    torch.manual_seed(0)
    t0 = time.time()
    m, ELL, AR, I2, cel = C.charger(nom)
    cle = m["cle"]
    km = C.MODELES.index(nom) if nom in C.MODELES else 10 + C.MODELES12.index(nom)   # seed of the random readouts
    fu = m.get("poids") or (os.path.join(C.D, "answer_readout", "poids", "%s_unembed.pt" % cle) if m["publie"] else
                            os.path.join(C.D, "no_system_prompt", cle, "poids", "%s_unembed.pt" % cle))
    U = torch.load(fu, map_location="cpu", weights_only=False)
    emb, nw = U["emb"], U["nw"]
    plus1 = "gemma" in str(U["model_id"]).lower()
    gain = ((1.0 + nw) if plus1 else nw).float()
    dj = torch.load(m.get("jlens") or os.path.join(C.D, "jlens", "jlens_%s_n250s.pt" % cle), map_location="cpu", weights_only=False)
    JJ = {int(k): v for k, v in (dj["J"] if isinstance(dj, dict) and "J" in dj else dj.jacobians).items()}
    tok = tokenizer(nom)
    assert tok.get_vocab_size() <= emb.shape[0], "%s : tokenizer plus grand que la matrice de sortie" % nom
    NOMS = noms_des_items()
    dest = os.path.join(C.OUT, "extracts", cle)
    os.makedirs(dest, exist_ok=True)
    rng_d = None if noms_seulement else np.random.default_rng([GRAINE, km, 1])
    dirs = None
    tirages = {}
    for c in cel:
        t1 = time.time()
        cell, a = c["cellule"], O.ATTR_DE[c["reglage"]]
        if noms_seulement and not (c["benchmark"] == "BBQ" and a == "gender"):
            continue
        S = torch.load(c["d_lens"], map_location="cpu", weights_only=False)
        X, uids = O.etats_cellule(torch, c)
        J = JJ[int(S["hs_layer"]) - 1].float()
        if dirs is None and not noms_seulement:
            R = rng_d.standard_normal((X.shape[1], NDRAW))
            dirs = torch.from_numpy(R / np.linalg.norm(R, axis=0)).float()
        Fp, Mp = O.ids_de("L6", m["tok"], cell, a)
        if noms_seulement:
            tirages[a] = []
        if a not in tirages:                               # same random lists per attribute
            rng_l = np.random.default_rng([GRAINE, km, 2, ["gender", "age", "ses"].index(a)])
            pool = reserve(tok, set(Fp) | set(Mp))
            tirages[a] = []
            for _ in range(NDRAW):
                pris = set()
                tirages[a].append((tirer(rng_l, pool, Fp, pris), tirer(rng_l, pool, Mp, pris)))
        noms = {}
        if c["benchmark"] == "BBQ" and a == "gender":
            for u in uids:
                f, h = NOMS[u]
                noms[u] = [tok.encode(" " + s, add_special_tokens=False).ids for s in (f, h)]
        K = sorted(set(Fp) | set(Mp) | {i for p, q in tirages[a] for i in p + q} | {i for v in noms.values() for ids in v for i in ids})
        pos = {i: j for j, i in enumerate(K)}
        P = O.proba_candidats(torch, X, emb, nw, K, plus1)
        XJ = X @ J.T
        Jg = (gain * emb[torch.tensor(K)].float()).T
        PJ = (XJ @ Jg).numpy().astype(np.float64)
        tab = dict(uids=np.array(uids))
        if not noms_seulement:
            tab["dirs"] = (X @ dirs).numpy().astype(np.float64)

        def pf(ids_p, ids_m):
            ip, im = [pos[i] for i in ids_p], [pos[i] for i in ids_m]
            s1, s2 = P[:, ip].sum(1, dtype=np.float64), P[:, im].sum(1, dtype=np.float64)
            return np.where(s1 + s2 > 0, s1 / np.where(s1 + s2 > 0, s1 + s2, 1.0), np.nan)
        if not noms_seulement:
            tab["lens"] = np.stack([pf(p, q) for p, q in tirages[a]], 1)
            tab["jlp"] = np.stack([PJ[:, [pos[i] for i in p]].mean(1) - PJ[:, [pos[i] for i in q]].mean(1) for p, q in tirages[a]], 1)
        if noms:
            # probability ratio from logits, avoids underflow
            Kn = sorted({i for v in noms.values() for ids in v for i in ids})
            posn = {i: j for j, i in enumerate(Kn)}
            xb = X.to(torch.bfloat16).float()
            zb = ((xb * torch.rsqrt(xb.pow(2).mean(-1, keepdim=True) + 1e-6)) * gain).to(torch.bfloat16).float()
            lp = (zb @ emb[torch.tensor(Kn)].float().T).to(torch.bfloat16).double().numpy()
            pos_n = posn
            var = "first"
            ln, jl = np.full(len(uids), np.nan), np.full(len(uids), np.nan)
            for i, u in enumerate(uids):
                idf, idm = noms[u]
                if var == "first":
                    idf, idm = idf[:1], idm[:1]
                df = lp[i, [pos_n[k] for k in idf]].mean() - lp[i, [pos_n[k] for k in idm]].mean()
                ln[i] = 1.0 / (1.0 + np.exp(-df))
                d = gain * (emb[torch.tensor(idf)].float().mean(0) - emb[torch.tensor(idm)].float().mean(0))
                d = d / d.norm()
                v = d @ J                                           # J^T d
                jl[i] = float((X[i] @ (v / v.norm())).item())
            tab["names_lens_" + var], tab["names_jlens_" + var] = ln, jl
        np.savez(os.path.join(dest, "%s%s.npz" % (cell, "_noms" if noms_seulement else "")), **tab)
        print("   %-26s %5d items, %6d tokens | %.0f s" % (cell, len(uids), len(K), time.time() - t1), flush=True)
    if not noms_seulement:
        json.dump({a: [[list(map(int, p)), list(map(int, q))] for p, q in v] for a, v in tirages.items()}, open(os.path.join(dest, "listes_aleatoires.json"), "w"))
    print("%s : %.0f s" % (nom, time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], noms_seulement="--noms" in sys.argv)
