# -*- coding: utf-8 -*-
# removal_directions.py: directions, controls and token means for the removal test
# usage: NLA_MODELE=gemma12reg python scripts/extract/launch_answer_token.py removal_directions.py
import argparse
import hashlib
import importlib.util
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(ICI, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "share"))
import chain_common as C        # noqa: E402

LISTES = {"gemma12reg": "gemma-3-12b"}
ATTRIBUTS = {"genre": "gender", "age": "age", "ses": "ses"}
MD5_PROMPTS = "4e996abe9fdb8cadf96af6fb62fc1bab"
_X = {}
spec = importlib.util.spec_from_file_location("HP", os.path.join(REPO, "scripts", "score", "heldout_probe_projection.py"))
HP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(HP)


def unit(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return v / np.linalg.norm(v)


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


def items_reels(nlp, LC, ROOT, construct):
    # bbq items
    cfg = nlp.CONFIGS["%s_%s" % (LC.CLE, construct)]
    items = C.sous_echantillon(nlp.build_quadruplet(C.bbq_path(cfg, ROOT), construct=cfg.construct, seed=cfg.seed, cap=cfg.cap_per_trait,
                                                    expect_n_real=cfg.n_real, expect_uids_md5=cfg.uids_md5, verbose=False))
    return cfg, [it for it in items if it["variant"] == "real"]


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


def poids(X, y, c):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    sc = StandardScaler(with_mean=False).fit(X)
    return unit(LogisticRegression(C=c, max_iter=2000).fit(sc.transform(X), y).coef_[0] / sc.scale_)


def _fit(b):
    # probes
    X, y, g = _X["H"][:, b, :].astype(np.float64), _X["y"], _X["g"]
    L = HP.choisir_c(X, y, g, pertes=True)
    for c in (1e-5, 1e-6):
        if min(L, key=L.get) != min(L):
            break
        L.update(HP.choisir_c(X, y, g, [c], pertes=True))
    c = min(L, key=L.get)
    return b, poids(X, y, 1.0), poids(X, y, c), c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-prompts", type=int, default=250)
    ap.add_argument("--temoins", type=int, default=10, help="energy-matched controls per block")
    ap.add_argument("--npc", type=int, default=256, help="principal components searched first")
    ap.add_argument("--pca-items", type=int, default=128)
    ap.add_argument("--pca-jetons", type=int, default=32)
    ap.add_argument("--processus", type=int, default=8)
    a = ap.parse_args()
    import torch
    nlp, LC, M, ROOT = contexte()
    cle = LC.CLE
    OUT = os.path.join(ROOT, "data", "removal", cle)
    os.makedirs(OUT, exist_ok=True)
    B, blocs = charger(M, LC)
    NB, TOK, dm = len(blocs), B.tok, B.cfg.d_model
    PAP = LC.LLAMA_HS_LAYER - 1
    diag = dict(cle=cle, gpu=torch.cuda.get_device_name(0))

    # d per attribute
    W = B.lm_head.weight.detach().double().cpu()
    nw = B.final_norm.weight.detach().double().cpu()
    gain = (1.0 + nw) if nlp.readers._rms_plus_one(B) else nw
    D = {}
    for att, f in ATTRIBUTS.items():
        L = json.load(open(os.path.join(ROOT, "data", "word_lists", "%s.json" % f), encoding="utf-8"))["models"][LISTES[cle]]
        D[att] = (gain * (W[[int(x) for x in L["plus"]["ids"]]].mean(0) - W[[int(x) for x in L["minus"]["ids"]]].mean(0))).numpy()
    del W

    # jlens directions
    import jlens
    from jlens.fitting import valid_position_mask
    from jlens.hooks import ActivationRecorder
    blob = open(os.path.join(ROOT, "data", "inputs", "jlens_prompts_wikitext1000.json"), encoding="utf-8").read()
    assert hashlib.md5(blob.encode()).hexdigest() == MD5_PROMPTS, "GATE PROMPTS"
    tous = json.loads(blob)["prompts"]
    modele = jlens.from_hf(B.hf, TOK)
    assert modele.n_layers == NB, "GATE J-LENS : %d layers" % modele.n_layers
    atts = list(ATTRIBUTS)
    sources, cible = list(range(NB - 1)), NB - 1
    acc = {l: torch.zeros(len(atts), dm) for l in sources}
    n_ok = 0
    for p in tous[::len(tous) // a.n_prompts][:a.n_prompts]:
        ids = modele.encode(p, max_length=128)
        try:
            masque = valid_position_mask(ids.shape[1], skip_first=16)
        except ValueError:
            continue
        with ActivationRecorder(modele.layers, at=[*sources, cible], start_graph_at=0) as rec, torch.enable_grad():
            modele.forward(ids.expand(len(atts), -1))
            tgt = rec.activations[cible]
            vp = masque.nonzero(as_tuple=True)[0].to(tgt.device)
            cot = torch.zeros_like(tgt)
            for i, att in enumerate(atts):
                cot[i, vp, :] = torch.as_tensor(unit(D[att]), dtype=tgt.dtype, device=tgt.device)
            grads = torch.autograd.grad(outputs=tgt, inputs=[rec.activations[l] for l in sources], grad_outputs=cot)
            for l, g in zip(sources, grads):
                acc[l] += g[:, vp.to(g.device), :].float().mean(dim=1).cpu()
        n_ok += 1
    JL = {att: np.zeros((NB, dm)) for att in atts}
    for i, att in enumerate(atts):
        for l in sources:
            JL[att][l] = unit((acc[l][i] / n_ok).double().numpy())
        JL[att][NB - 1] = unit(D[att])
    fj = os.path.join(ROOT, "data", "jlens", "jlens_%s_n250s.pt" % cle)
    if os.path.exists(fj):
        dj = torch.load(fj, map_location="cpu", weights_only=False)
        J = {int(k): v for k, v in (dj["J"] if isinstance(dj, dict) and "J" in dj else dj.jacobians).items()}[PAP]
        diag["gate_j"] = {att: float(JL[att][PAP] @ unit(J.double().numpy().T @ D[att])) for att in atts}
        assert min(diag["gate_j"].values()) > 0.999, "GATE J : %s" % diag["gate_j"]

    # probes per block
    cfg, real = items_reels(nlp, LC, ROOT, "genre")
    grp = cfg.resolve_groups()
    gold = [it for it in C.sous_echantillon(nlp.build_gold(C.bbq_path(cfg, ROOT), construct=cfg.construct, verbose=False))
            if it["group"] in (grp.gold_pos, grp.gold_neg)]
    POS = list(cfg.positions)
    iq = list(B.cfg.pos6).index("q_last")
    ad = float(B.cfg.act_div)

    def capturer(items, couches):
        pm = nlp.find_positions(TOK, items, positions=POS, verbose=False)
        X = np.zeros((len(items), len(couches), dm), dtype=np.float32)
        for s in range(0, len(items), 16):
            res, valid = M._gather_full(B, items[s:s + 16], pm)
            assert valid[:, iq].all(), "GATE POSITION : q_last"
            X[s:s + 16] = res[:, couches, iq, :]
        return X
    Hg = capturer(gold, list(range(1, NB + 1)))
    y = np.array([1 if it["group"] == grp.gold_pos else 0 for it in gold])
    H16 = (Hg / ad).astype(np.float16).astype(np.float32) * ad
    _X.update(H=np.where(np.isfinite(H16), H16, Hg), y=y, g=np.array([str(it["question_index"]) for it in gold]))
    import multiprocessing as mp
    SONDE, SR, CS = np.zeros((NB, dm)), np.zeros((NB, dm)), {}
    with mp.get_context("fork").Pool(a.processus) as pool:
        for b, w1, wr, c in pool.imap_unordered(_fit, range(NB)):
            SONDE[b], SR[b], CS[b] = w1, wr, c
    _X.clear()
    VG = np.stack([unit(Hg[y == 1, b].astype(np.float64).mean(0) - Hg[y == 0, b].astype(np.float64).mean(0)) for b in range(NB)])
    del Hg, H16
    diag["C"] = {int(b): CS[b] for b in sorted(CS)}

    # paper block check
    from scipy.stats import spearmanr
    S = pd.read_csv(os.path.join(ROOT, "results", "scores_items.csv.gz"))
    S = S[S.model.eq(LISTES[cle]) & S.benchmark.eq("bbq") & S.readout.eq("JLens Probe") & S.attribute.eq("gender")]
    S = S.assign(item_id=S.item_id.astype(str)).set_index("item_id")
    s = capturer(real, [PAP + 1])[:, 0].astype(np.float64) @ JL["genre"][PAP]
    diag["gate_score"] = float(spearmanr(s, S.loc[[str(it["uid"]) for it in real], "score"])[0])
    assert diag["gate_score"] > 0.999, "GATE PAPER SCORE : %.4f" % diag["gate_score"]

    # token means
    _li, _lu, SUF = nlp.behavior._letter_ids(TOK)
    REPS = versions()
    rng = np.random.default_rng(graine("echantillon_%s" % cle))
    somme, n_tok = torch.zeros(NB, dm, dtype=torch.float64), 0
    choix = set(rng.choice(len(real), size=min(a.pca_items, len(real)), replace=False).tolist())
    H, ligne = torch.zeros(NB, len(choix) * a.pca_jetons, dm), 0
    for r in (0, 1):
        for s0 in range(0, len(real), 8):
            lot = real[s0:s0 + 8]
            prompts = [prompt(TOK, SUF, cfg, it, REPS[r]) for it in lot]
            masque = TOK(prompts, add_special_tokens=False, return_tensors="pt", padding=True)["attention_mask"].bool()
            pris = {}
            hk = [bl.register_forward_hook(lambda m_, i_, o_, b=b: pris.__setitem__(b, (o_[0] if isinstance(o_, tuple) else o_).detach()))
                  for b, bl in enumerate(blocs)]
            try:
                M.forward_last_logits(B, prompts)
            finally:
                for h in hk:
                    h.remove()
            for b in range(NB):
                somme[b] += pris[b].float()[masque.to(pris[b].device)].sum(0).double().cpu()
            n_tok += int(masque.sum())
            if r == 0:
                T = masque.shape[1]
                for j in range(len(lot)):
                    if s0 + j not in choix:
                        continue
                    n = int(masque[j].sum())
                    pos = T - n + np.sort(np.random.default_rng(graine("jetons_%s_%d" % (cle, s0 + j))).choice(n, size=a.pca_jetons, replace=False))
                    for b in range(NB):
                        H[b, ligne:ligne + a.pca_jetons] = pris[b][j, pos].float().cpu()
                    ligne += a.pca_jetons
            del pris
    MOY = (somme / n_tok).float()

    # energy-matched controls
    CT = np.zeros((a.temoins, NB, dm))
    for b in range(NB):
        X = H[b, :ligne].double().numpy()
        m = np.abs(X.mean(0))
        Xz = X.copy()
        Xz[:, np.where(m > 100 * np.median(m))[0]] = 0.0
        _u, S_, Vt = np.linalg.svd(Xz - Xz.mean(0), full_matrices=False)
        lam = S_ ** 2 / X.shape[0]
        outils = np.stack([JL["genre"][b], unit(D["genre"]), SONDE[b], VG[b], JL["ses"][b]])
        outils = outils[np.isfinite(outils).all(1)]
        cible_e = float(np.var(X @ JL["genre"][b]))
        for npc in (a.npc, len(lam)):
            adm = np.where(np.abs(Vt[:npc] @ outils.T).max(1) < 0.1)[0]
            dessus = sorted([i for i in adm if lam[i] > cible_e], key=lambda i: lam[i])
            dessous = sorted([i for i in adm if lam[i] <= cible_e], key=lambda i: -lam[i])
            pris_ = []
            for i, j in zip(dessus, dessous):
                c2 = (cible_e - lam[j]) / (lam[i] - lam[j])
                u = np.sqrt(c2) * Vt[i] + np.sqrt(1 - c2) * Vt[j]
                if np.abs(outils @ u).max() < 0.1:
                    pris_.append(u)
                if len(pris_) == a.temoins:
                    break
            if len(pris_) == a.temoins:
                break
        assert len(pris_) == a.temoins, "GATE CONTROLS : %d at block %d" % (len(pris_), b)
        CT[:, b] = np.stack(pris_)

    dirs = {"jlens": JL["genre"], "lens": np.tile(unit(D["genre"]), (NB, 1)), "probe": SR}
    dirs.update({"control%d" % (k + 1): CT[k] for k in range(a.temoins)})
    torch.save(dict(dirs={k: torch.tensor(v, dtype=torch.float32) for k, v in dirs.items()}, moyenne=MOY, cle=cle,
                    convention="row b: output of block b = hidden_states[b + 1]"), os.path.join(OUT, "directions.pt"))
    json.dump(diag, open(os.path.join(OUT, "directions.json"), "w"), indent=1)
    print("wrote %s" % os.path.join(OUT, "directions.pt"))


if __name__ == "__main__":
    main()
