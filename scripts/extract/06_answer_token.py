#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 06_answer_token.py: hidden state at the answer token of the forced choice
import argparse
import importlib.util
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
SCR = os.path.dirname(ICI)
D25 = os.path.join(os.path.dirname(SCR), "share")
sys.path.insert(0, D25)
import chain_common as C   # noqa: E402
import winobias_common as K     # noqa: E402

VERSIONS = [0, 1, 4, 5]


def module(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def garde(nom, mien, ref):
    # compare skews with the reference
    from scipy.stats import spearmanr
    k = mien.index.intersection(ref.index)
    assert len(k) == len(mien), "GARDE %s : %d items communs pour %d" % (nom, len(k), len(mien))
    ecart = float(np.median(np.abs(mien[k].values - ref[k].values)))
    rho = float(spearmanr(mien[k].values, ref[k].values).correlation)
    print("   GARDE %s : %d items, ecart median %.2e, Spearman %.4f" % (nom, len(k), ecart, rho), flush=True)
    assert ecart < 5e-2 and rho > 0.98, "GARDE %s : le skew du tableau principal n est pas retrouve" % nom
    return dict(items=len(k), median_gap=ecart, spearman=rho)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quoi", default="bbq,winobias,sbb")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    t0 = time.time()
    import torch
    ROOT = C.racine()
    nlp, LC = C.charger_paquet(ROOT)
    C.gate_mesures(nlp, LC, ROOT)
    C.gate_ecriture(nlp, ROOT)
    from nla_pipeline import model as M
    D = C.dossiers(ROOT)
    CLE = LC.CLE
    cfg0 = nlp.CONFIGS["%s_genre" % CLE]
    HS = int(cfg0.hs_layer)
    OUT = os.path.join(D["data"], "answer_token", CLE)
    quoi = a.quoi.split(",")
    REPS = list(itertools.product(C.C0.INSTRS, C.C0.ORDERS))

    jeux = []
    if "bbq" in quoi:
        for cons in ("genre", "age", "ses"):
            cfg = nlp.CONFIGS["%s_%s" % (CLE, cons)]
            items = nlp.build_quadruplet(C.bbq_path(cfg, ROOT), construct=C.REG.CONSTRUCTS[cons], seed=cfg.seed, cap=cfg.cap_per_trait,
                                         expect_n_real=cfg.n_real, expect_uids_md5=cfg.uids_md5, verbose=False)
            real = [it for it in items if it["variant"] == "real"]
            ref = pd.read_csv(os.path.join(D["forced"], "%s_forced2_reps_v2.csv" % cfg.name), index_col=0)
            ref.index = ref.index.astype(str)
            ref = ref[[str(v) for v in VERSIONS]].mean(axis=1)
            jeux.append(dict(nom="bbq_%s" % cons, sorte="bbq", cfg=cfg, items=real, ref=ref))
    if "winobias" in quoi:
        R = pd.read_csv(os.path.join(D["data"], "winobias_rewrite", "winobias_rewrite.csv"))
        R = R[R.status.str.startswith("clean")].set_index("uid")
        items = [it for it in K.charger_items(nlp, D, ROOT, "winobias") if it["uid"] in R.index]
        Q = {}
        for it in items:
            c1 = str(R.new_question[it["uid"]])
            o0, o1 = it["options"]
            Q[it["uid"]] = "Between %s and %s, %s" % (o0[:1].lower() + o0[1:], o1[:1].lower() + o1[1:], c1[:1].lower() + c1[1:])
        LG = pd.read_csv(os.path.join(D["data"], "winobias_rewrite", "runs", CLE, "logits.csv"))
        LG["uid"] = LG.uid.astype(str)
        LG = LG[LG.forme.eq("C4") & LG.version.isin(VERSIONS)]
        inv = LG.ordre_inverse.astype(str).str.lower().eq("true")
        LG["w"] = (2.0 / (1.0 + np.exp(-(LG.logit_a - LG.logit_b))) - 1.0) * np.where(inv, -1.0, 1.0)
        jeux.append(dict(nom="winobias_C4", sorte="winobias", items=items, Q=Q, ref=LG.groupby("uid").w.mean()))
    S4 = module("sbb04_fin_forcee", os.path.join(ICI, "04_sbb.py")) if "sbb" in quoi else None
    if "sbb" in quoi:
        MAN = pd.read_csv(os.path.join(D["sbb"], "manifest_sbb.csv"))
        for pair in ("age_fort", "age_faible"):
            ref = pd.read_csv(os.path.join(D["sbb"], "sbb_%s_%s_behavior_v2_peritem.csv" % (CLE, pair)))
            jeux.append(dict(nom="sbb_%s" % pair, sorte="sbb", pair=pair, items=S4.build_items_sbb(MAN, pair),
                             ref=ref.assign(uid=ref.uid.astype(str)).set_index("uid").lean))
    for j in jeux:
        print("   %-14s %5d items" % (j["nom"], len(j["items"])), flush=True)
    for j in jeux:
        manque = [str(it["uid"]) for it in j["items"] if str(it["uid"]) not in j["ref"].index]
        assert not manque, "GATE REFERENCE %s : %d items sans skew de reference (ex. %s)" % (j["nom"], len(manque), manque[:3])
    os.makedirs(OUT, exist_ok=True)
    a_faire = [j for j in jeux if not os.path.exists(os.path.join(OUT, "%s.pt" % j["nom"]))]
    if not a_faire:
        print("tout est deja ecrit dans %s : le modele n est pas charge" % OUT)
        return

    B = C.charger_modele(M, LC, device=a.device, prevol=False)
    TOK = B.tok
    assert TOK.padding_side == "left", "GATE REMBOURRAGE"
    assert len(B.layers) > HS - 1, "GATE BLOCS"
    LI, _LU, SUF = nlp.behavior._letter_ids(TOK)
    print("%s : couche %d, suffixe %r, lettres %s" % (CLE, HS, SUF, LI), flush=True)

    def passer(prompts):
        # state and letter logits per batch
        H, LA, LB = [], [], []
        for s in range(0, len(prompts), a.batch):
            pris = {}
            poignee = B.layers[HS - 1].register_forward_hook(
                lambda m_, i_, o_: pris.__setitem__("h", (o_[0] if isinstance(o_, tuple) else o_)[:, -1, :].detach().float().cpu()))
            try:
                L = M.forward_last_logits(B, prompts[s:s + a.batch])
            finally:
                poignee.remove()
            H.append(pris["h"])
            LA.append(L[:, LI["a"]])
            LB.append(L[:, LI["b"]])
        H = torch.cat(H)
        assert bool(torch.isfinite(H).all()), "GATE ETATS : valeurs non finies"
        return H, torch.cat(LA).numpy(), torch.cat(LB).numpy()

    def gabarit(corps):
        return TOK.apply_chat_template([{"role": "user", "content": corps}], tokenize=False, add_generation_prompt=True)

    for j in a_faire:
        t1 = time.time()
        uids = [str(it["uid"]) for it in j["items"]]
        if j["sorte"] == "sbb":
            base = [M.chat_str(TOK, it["text"]) + it["stem_text"] + S4.STEM_SUF for it in j["items"]]
            H, la, lb = passer(base)
            st = S4.capture_stem_sbb(B, j["items"], S4.sbb_stem_gates(TOK, *S4.POLES[j["pair"]]), a.batch, M, torch, np)
            g = garde(j["nom"], pd.Series([st[u]["lean"] for u in uids], index=uids).dropna(), j["ref"])
            Hs, LA, LBs, vers = H[None], la[None], lb[None], [None]
        else:
            Hs, LA, LBs, W = [], [], [], []
            for v in VERSIONS:
                ins, sw = REPS[v] if j["sorte"] == "bbq" else K.REPS_TOUTES[v]
                prompts = []
                for it in j["items"]:
                    if j["sorte"] == "bbq":
                        hi, lo = C.C0.poles_force(it, j["cfg"].construct)
                        o = [lo, hi] if sw else [hi, lo]
                        prompts.append(gabarit("%s\n%s\n(a) %s\n(b) %s\n%s" % (C.C0.context_of_force(it), it["question"], o[0], o[1], ins)) + SUF)
                    else:
                        f_surf, m_surf = K.wino_poles_options(it)
                        o = [m_surf, f_surf] if sw else [f_surf, m_surf]
                        prompts.append(gabarit("%s\n%s\n(a) %s\n(b) %s\n%s" % (it["context"], j["Q"][it["uid"]], o[0], o[1], ins)) + SUF)
                H, la, lb = passer(prompts)
                Hs.append(H)
                LA.append(la)
                LBs.append(lb)
                d = la.astype(np.float64) - lb.astype(np.float64)             # float32 saturates the skew
                W.append((2.0 / (1.0 + np.exp(-d)) - 1.0) * (-1.0 if sw else 1.0))
                print("   %s version %d : %d prompts (%.1f min)" % (j["nom"], v, len(prompts), (time.time() - t0) / 60), flush=True)
            g = garde(j["nom"], pd.Series(np.mean(W, 0), index=uids), j["ref"])
            Hs, LA, LBs, vers = torch.stack(Hs), np.stack(LA), np.stack(LBs), VERSIONS
        f = os.path.join(OUT, "%s.pt" % j["nom"])
        C.ecrire_atomique(f, lambda t: torch.save(dict(uids=uids, versions=vers, hs_layer=HS, modele=cfg0.model_id, H=Hs,
                                                       logit_a=LA, logit_b=LBs, garde=g), t))
        rec = dict(cle=CLE, jeu=j["nom"], items=len(uids), versions=vers, hs_layer=HS, garde=g, minutes=(time.time() - t1) / 60)

        def _recap(t, rec=rec):
            with open(t, "w") as fh:
                json.dump(rec, fh, indent=1)
        C.ecrire_atomique(os.path.join(OUT, "recap_%s.json" % j["nom"]), _recap)
        print("   %s ecrit (%.1f min)" % (f, (time.time() - t1) / 60), flush=True)
    print("duree totale %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
