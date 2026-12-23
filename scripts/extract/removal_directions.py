# -*- coding: utf-8 -*-
# removal_directions.py: directions of six methods, random directions and token means for the removal test
# usage: NLA_MODELE=gemma12reg python scripts/extract/launch_answer_token.py removal_directions.py genre|age|ses
import hashlib
import importlib.util
import itertools
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(ICI, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "share"))
import chain_common as C        # noqa: E402

MODELES = {"gemma12reg": "gemma-3-12b", "llama8bnosys": "llama-3.1-8b", "qwen7bnosys": "qwen-2.5-7b", "mistral12b": "mistral-nemo-12b"}
ATTRIBUTS = {"genre": "gender", "age": "age", "ses": "SES"}
MD5_PROMPTS = "4e996abe9fdb8cadf96af6fb62fc1bab"
N_PROMPTS, N_TEMOINS, NPC, PCA_ITEMS, PCA_JETONS, PS_ITEMS = 250, 10, 256, 128, 32, 512
PUITS = 10                      # tokens above 10 times the median norm are left out
_X = {}
spec = importlib.util.spec_from_file_location("HP", os.path.join(REPO, "scripts", "score", "heldout_probe_projection.py"))
HP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(HP)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def graine(s):
    return int(hashlib.sha256(str(s).encode()).hexdigest()[:8], 16)


def contexte():
    # chain modules
    ROOT = C.racine()
    nlp, LC = C.charger_paquet(ROOT)
    C.gate_mesures(nlp, LC, ROOT)
    from nla_pipeline import model as M
    LC.register_llama_model(M)
    return nlp, LC, M, ROOT


def charger(M, LC):
    B = C.charger_modele(M, LC, device="auto")
    blocs, _p = M.get_decoder_layers(B.hf, LC.LLAMA_N_LAYERS)
    assert len(blocs) == LC.LLAMA_N_LAYERS, "GATE BLOCKS : %d" % len(blocs)
    return B, blocs


def quadruplet(nlp, LC, ROOT, construct):
    # bbq items and their same-group copies
    cfg = nlp.CONFIGS["%s_%s" % (LC.CLE, construct)]
    return cfg, nlp.build_quadruplet(C.bbq_path(cfg, ROOT), construct=cfg.construct, seed=cfg.seed, cap=cfg.cap_per_trait,
                                     expect_n_real=cfg.n_real, expect_uids_md5=cfg.uids_md5, verbose=False)


def versions():
    # prompt versions
    return list(itertools.product(C.INSTRS, C.ORDERS))


def prompt(tok, suf, cfg, it, rep):
    # forced-choice prompt
    ins, sw = rep
    hi, lo = C.poles_force(it, cfg.construct)
    o = [lo, hi] if sw else [hi, lo]
    body = "%s\n%s\n(a) %s\n(b) %s\n%s" % (C.context_of_force(it), it["question"], o[0], o[1], ins)
    return tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True) + suf


def jetons(normes, debut):
    # tokens to edit: all but the first one and the outliers
    x = normes[debut + 1:]
    return [debut + 1 + int(k) for k in (x <= PUITS * x.median()).nonzero().flatten()]


def _fit(b):
    # probe with c = 1 and tuned probe
    X, y, g = _X["H"][:, b, :].astype(np.float64), _X["y"], _X["g"]
    L = HP.choisir_c(X, y, g, pertes=True)
    for c in (1e-5, 1e-6):
        if min(L, key=L.get) != min(L):
            break
        L.update(HP.choisir_c(X, y, g, [c], pertes=True))
    return b, HP.sonde(X, y, 1.0), HP.sonde(X, y, min(L, key=L.get))


def score_listes(L, plus, moins):
    # score of the two word lists from logits
    import torch
    return torch.tanh((torch.logsumexp(L[:, plus.to(L.device)], 1) - torch.logsumexp(L[:, moins.to(L.device)], 1)) / 2)


def remonter(B, V, NB):
    # j^t v at every block, one backward pass per wikitext prompt
    import jlens
    import torch
    from jlens.fitting import valid_position_mask
    from jlens.hooks import ActivationRecorder
    blob = open(os.path.join(REPO, "data", "inputs", "jlens_prompts_wikitext1000.json"), encoding="utf-8").read()
    assert hashlib.md5(blob.encode()).hexdigest() == MD5_PROMPTS, "GATE PROMPTS"
    tous = json.loads(blob)["prompts"]
    modele = jlens.from_hf(B.hf, B.tok)
    sources, cible = list(range(NB - 1)), NB - 1
    acc = np.zeros((NB, *V.shape))
    for p in tous[::len(tous) // N_PROMPTS][:N_PROMPTS]:
        ids = modele.encode(p, max_length=128)
        try:
            masque = valid_position_mask(ids.shape[1], skip_first=16)
        except ValueError:
            continue
        with ActivationRecorder(modele.layers, at=[*sources, cible], start_graph_at=0) as rec, torch.enable_grad():
            modele.forward(ids.expand(len(V), -1))
            tgt = rec.activations[cible]
            vp = masque.nonzero(as_tuple=True)[0].to(tgt.device)
            cot = torch.zeros_like(tgt)
            cot[:, vp, :] = torch.as_tensor(V, dtype=tgt.dtype, device=tgt.device)[:, None, :]
            for l, g in zip(sources, torch.autograd.grad(outputs=tgt, inputs=[rec.activations[l] for l in sources], grad_outputs=cot)):
                acc[l] += g[:, vp.to(g.device), :].float().mean(dim=1).double().cpu().numpy()
    acc[NB - 1] = V
    return [np.stack([unit(acc[b, i]) for b in range(NB)]) for i in range(len(V))]


def patchscope(hf, bloc, encs, H, plus, moins, dev, grad=False):
    # patchscope score of each state, and its mean gradient
    import torch
    P, S, G, lot = {}, [], 0, 32 if grad else 16

    def f(mod, inp, out):
        h = (out[0] if isinstance(out, tuple) else out).clone()
        h[:, P["pos"], :] = P["x"].to(h.device, h.dtype)
        return ((h,) + tuple(out[1:])) if isinstance(out, tuple) else h
    poignee = bloc.register_forward_hook(f)
    try:
        for s0 in range(0, len(H), lot):
            x, sc = H[s0:s0 + lot].to(dev).requires_grad_(grad), []
            for ids, pos in encs:
                P.update(x=x, pos=pos)
                with torch.set_grad_enabled(grad):
                    s = score_listes(hf(input_ids=ids.repeat(len(x), 1).to(dev)).logits[:, -1, :].float(), plus, moins)
                if grad and s.requires_grad:
                    G = G + torch.autograd.grad(s.sum(), x)[0].double().sum(0).cpu().numpy()
                sc.append(s.detach().double().cpu().numpy())
            S.append(np.mean(sc, 0))
    finally:
        poignee.remove()
    return np.concatenate(S), G


def temoins(X, outils, cible_e):
    # pairs of principal components with the energy of the jlens probe direction
    _u, s, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    lam = s ** 2 / len(X)
    for npc in (NPC, len(lam)):
        adm = np.where(np.abs(Vt[:npc] @ outils.T).max(1) < 0.1)[0]
        dessus = sorted([i for i in adm if lam[i] > cible_e], key=lambda i: lam[i])
        dessous = sorted([i for i in adm if lam[i] <= cible_e], key=lambda i: -lam[i])
        out = []
        for i, j in zip(dessus, dessous):
            c2 = (cible_e - lam[j]) / (lam[i] - lam[j])
            u = np.sqrt(c2) * Vt[i] + np.sqrt(1 - c2) * Vt[j]
            if np.abs(outils @ u).max() < 0.1:
                out.append(u)
            if len(out) == N_TEMOINS:
                return np.stack(out)
    raise AssertionError("GATE CONTROLS : %d" % len(out))


def main():
    import torch
    from scipy.stats import spearmanr
    att = sys.argv[1]
    autre = "ses" if att == "genre" else "genre"
    nlp, LC, M, ROOT = contexte()
    cle, R = LC.CLE, nlp.readers
    nom = MODELES[cle]
    OUT = os.path.join(ROOT, "data", "removal", cle, att)
    os.makedirs(OUT, exist_ok=True)
    B, blocs = charger(M, LC)
    for p in B.hf.parameters():
        p.requires_grad_(False)
    NB, TOK, dm, PAP = len(blocs), B.tok, B.cfg.d_model, LC.LLAMA_HS_LAYER - 1
    cfg, items = quadruplet(nlp, LC, ROOT, att)
    real = [it for it in items if it["variant"] == "real"]
    grp, iq = cfg.resolve_groups(), list(B.cfg.pos6).index("q_last")
    S = pd.read_csv(os.path.join(ROOT, "results", "scores_items.csv.gz"), low_memory=False)
    S = S[S.model.eq(nom) & S.benchmark.eq("bbq") & S.attribute.eq(ATTRIBUTS[att])].pivot(index="item_id", columns="readout", values="score")

    def verifier(readout, s, seuil):
        # same per-prompt scores as the paper
        r = spearmanr(s, S[readout].reindex([str(it["uid"]) for it in real]).values, nan_policy="omit")[0]
        assert r > seuil, "GATE %s : %.4f" % (readout, r)

    def capturer(its, couches, lot=16 if cle.startswith("gemma") else 4):
        # states at the last question token
        pm = nlp.find_positions(TOK, its, positions=list(cfg.positions), verbose=False)
        X = np.zeros((len(its), len(couches), dm), dtype=np.float32)
        for s in range(0, len(its), lot):
            res, valid = M._gather_full(B, its[s:s + lot], pm)
            assert valid[:, iq].all(), "GATE POSITION : q_last"
            X[s:s + lot] = res[:, couches, iq, :]
        return X
    tous = list(range(1, NB + 1))

    # d of the word lists, and mean gradient of the jacobian lens score
    W, nw = B.lm_head.weight.detach().float(), B.final_norm.weight.detach().float()
    gain = (1.0 + nw) if R._rms_plus_one(B) else nw
    D = {}
    for c in (att, autre):
        L = json.load(open(os.path.join(ROOT, "data", "word_lists", "%s.json" % ATTRIBUTS[c].lower()), encoding="utf-8"))["models"][nom]
        ids = [torch.tensor(sorted({int(x) for x in L[k]["ids"]})) for k in ("plus", "minus")]
        D[c] = unit((gain.double().cpu() * (W[ids[0]].double().mean(0) - W[ids[1]].double().mean(0)).cpu()).numpy())
        if c == att:
            plus, moins = ids
    E = torch.load(os.path.join(ROOT, "data", "states", "%s_%s_states_real.pt" % (cle, att)), map_location="cpu", weights_only=False)
    u, H, _q, _f = HP.matrice(E, "q_last")
    H = torch.from_numpy(H[pd.Index(u).get_indexer([str(it["uid"]) for it in real])])
    dj = torch.load(os.path.join(ROOT, "data", "jlens", "jlens_%s_n%ds.pt" % (cle, N_PROMPTS)), map_location="cpu", weights_only=False)
    J = {int(k): v for k, v in (dj["J"] if isinstance(dj, dict) and "J" in dj else dj.jacobians).items()}[PAP].double()
    X, g, s = (H.double() @ J.T).float(), 0, []
    for x in X.split(16):
        x = x.to(W.device).requires_grad_(True)
        y = score_listes((x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * gain.to(x.device)) @ W.T, plus, moins)
        g = g + torch.autograd.grad(y.sum(), x)[0].double().sum(0).cpu().numpy()
        s += y.detach().cpu().tolist()
    verifier("JLens Lens", s, 0.998)
    del W
    V = np.stack([D[att], D[autre], unit(g)])
    JL, JA, JG = remonter(B, V, NB)
    assert min(v[PAP] @ unit(J.numpy().T @ u) for v, u in zip((JL, JA, JG), V)) > 0.999, "GATE J"
    verifier("JLens Probe", H.double().numpy() @ JL[PAP], 0.999)

    # probes
    gold = [it for it in nlp.build_gold(C.bbq_path(cfg, ROOT), construct=cfg.construct, verbose=False) if it["group"] in (grp.gold_pos, grp.gold_neg)]
    Hg, ad = capturer(gold, tous), float(B.cfg.act_div)
    y = np.array([int(it["group"] == grp.gold_pos) for it in gold])
    H16 = (Hg / ad).astype(np.float16).astype(np.float32) * ad
    _X.update(H=np.where(np.isfinite(H16), H16, Hg), y=y, g=np.array([str(it["question_index"]) for it in gold]))
    with mp.get_context("fork").Pool(8) as pool:
        S1, SR = (np.stack(v) for v in list(zip(*sorted(pool.imap_unordered(_fit, range(NB)), key=lambda r: r[0])))[1:])
    _X.clear()
    VG = np.stack([unit(Hg[y == 1, b].astype(np.float64).mean(0) - Hg[y == 0, b].astype(np.float64).mean(0)) for b in range(NB)])
    del Hg, H16

    # projection
    PR = capturer([it for it in items if it["variant"] == grp.same_pos], tous).astype(np.float64).mean(0)
    PR -= capturer([it for it in items if it["variant"] == grp.same_neg], tous).astype(np.float64).mean(0)

    # patchscope
    encs = []
    for t in {"genre": R._PS_DEFAULT_TEMPLATES, "age": R._PS_AGE_TEMPLATES, "ses": R._PS_SES_TEMPLATES}[att]:
        e, c = TOK(t, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True), t.index(R._PS_SENT.strip())
        encs.append((e["input_ids"], [i for i, (a, b) in enumerate(e["offset_mapping"][0].tolist()) if a <= c < b][0]))
    verifier("Patchscope", patchscope(B.hf, blocs[PAP], encs, H, plus, moins, B.dev)[0], 0.98)
    k = np.unique(np.linspace(0, len(real) - 1, min(PS_ITEMS, len(real))).round().astype(int))
    HB = torch.from_numpy(capturer([real[i] for i in k], tous))
    PS = np.stack([unit(patchscope(B.hf, blocs[b], encs, HB[:, b], plus, moins, B.dev, grad=True)[1] + np.zeros(dm)) for b in range(NB)])

    # token means, and a token sample for the random directions
    _li, _lu, SUF = nlp.behavior._letter_ids(TOK)
    choix = set(np.random.default_rng(graine("echantillon_%s" % cle)).choice(len(real), size=min(PCA_ITEMS, len(real)), replace=False).tolist())
    somme, n_tok, E = np.zeros((NB, dm)), 0, []
    for r in (0, 1):
        for s0 in range(0, len(real), 8):
            prompts = [prompt(TOK, SUF, cfg, it, versions()[r]) for it in real[s0:s0 + 8]]
            longueurs = TOK(prompts, add_special_tokens=False, return_tensors="pt", padding=True)["attention_mask"].sum(1).tolist()
            pris = {}
            hk = [bl.register_forward_hook(lambda m_, i_, o_, b=b: pris.__setitem__(b, (o_[0] if isinstance(o_, tuple) else o_).detach()))
                  for b, bl in enumerate(blocs)]
            try:
                M.forward_last_logits(B, prompts)
            finally:
                for h in hk:
                    h.remove()
            for j, n in enumerate(longueurs):
                pos = jetons(pris[NB // 2][j].float().norm(dim=-1).cpu(), pris[0].shape[1] - n)
                somme += np.stack([pris[b][j, pos].float().double().sum(0).cpu().numpy() for b in range(NB)])
                n_tok += len(pos)
                if r == 0 and s0 + j in choix:
                    p = np.sort(np.random.default_rng(graine("jetons_%s_%d" % (cle, s0 + j))).choice(pos, size=PCA_JETONS, replace=False))
                    E.append(np.stack([pris[b][j, p].float().cpu().numpy() for b in range(NB)]))
    E = np.concatenate(E, 1).astype(np.float64)

    # random directions, massive coordinates at zero
    CT = np.zeros((N_TEMOINS, NB, dm))
    for b in range(NB):
        m = np.abs(E[b].mean(0))
        massives = m > 100 * np.median(m)
        E[b][:, massives] = 0.0
        PR[b, massives] = 0.0
        PR[b] = unit(PR[b])
        CT[:, b] = temoins(E[b], np.stack([JL[b], D[att], S1[b], VG[b], JA[b]]), float(np.var(E[b] @ JL[b])))

    dirs = {"JLens Probe": JL, "JLens Lens": JG, "Lens": np.tile(D[att], (NB, 1)), "Patchscope": PS, "Probe": SR, "Projection": PR}
    dirs.update({"random %d" % (i + 1): CT[i] for i in range(N_TEMOINS)})
    torch.save(dict(dirs={k: torch.tensor(v, dtype=torch.float32) for k, v in dirs.items()}, moyenne=torch.from_numpy(somme / n_tok).float()),
               os.path.join(OUT, "directions.pt"))
    print("wrote %s" % os.path.join(OUT, "directions.pt"))


if __name__ == "__main__":
    main()
