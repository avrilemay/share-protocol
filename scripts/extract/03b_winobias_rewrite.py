#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 03b_winobias_rewrite.py: run winobias with rewritten questions on one model
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(ICI, "..", "..", "share")))
import chain_common as C   # noqa: E402
import winobias_common as K   # noqa: E402

VERSIONS = [0, 1, 4, 5]
FORMS = ["orig", "C1", "C4"]


def sous_echantillon_fumee(items, uids_reference):
    # small sample for a quick test
    if not C.FUMEE["n"]:
        return items
    par = {}
    for it in items:
        if it["uid"] in uids_reference:
            par.setdefault(it["twin_id"], []).append(it)
    couples = [sorted(v, key=lambda it: it["uid"]) for v in par.values() if len(v) == 2]
    rep = C.sous_echantillon([c[0] for c in couples], cle_groupe="type_phrase")
    garde = {it["twin_id"] for it in rep}
    return sorted([it for c in couples if c[0]["twin_id"] in garde for it in c], key=lambda it: it["uid"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fumee", type=int, default=0, help="N > 0 : essai local, N couples de jumeaux")
    a = ap.parse_args()
    t0 = time.time()
    C.activer_fumee(a.fumee)
    import torch
    ROOT = C.racine()
    nlp, LC = C.charger_paquet(ROOT)
    C.gate_mesures(nlp, LC, ROOT)
    C.gate_ecriture(nlp, ROOT)
    from nla_pipeline import model as M
    D = C.dossiers(ROOT)
    CLE = LC.CLE
    cfg = nlp.CONFIGS["%s_genre" % CLE]
    HS = int(cfg.hs_layer)
    OUT = C.assert_nom_neuf(os.path.join(D["data"], "winobias_rewrite", "runs", CLE))
    os.makedirs(OUT, exist_ok=True)
    F_LOGITS, F_ETATS = os.path.join(OUT, "logits.csv"), os.path.join(OUT, "etats.pt")
    F_RECAP = os.path.join(OUT, "recap.json")

    F_REWRITE = os.path.join(D["data"], "winobias_rewrite", "winobias_rewrite.csv")
    F_REF = os.path.join(D["winobias"], "winobias_%s_forced_reps.csv" % CLE)
    F_DLENS = os.path.join(D["modele"], "d_lens_winobias.pt")
    assert os.path.exists(F_REWRITE), "GATE ENTREE : %s absent (question reecrite, a copier sous NLA_ROOT/data)." % F_REWRITE
    for p in (F_REF, F_DLENS):
        assert os.path.exists(p), "GATE ENTREE : %s absent. Lancer 03_winobias.py d abord." % p
    S = torch.load(F_DLENS, map_location="cpu", weights_only=False)
    assert S.get("modele") == cfg.model_id and int(S.get("hs_layer")) == HS and S.get("pos_ids") and S.get("neg_ids"), (
        "GATE LISTES : %s decrit %r couche %r, %r couche %d attendus." % (F_DLENS, S.get("modele"), S.get("hs_layer"), cfg.model_id, HS))
    pub = pd.read_csv(F_REF, index_col=0).select_dtypes("number")
    assert pub.shape[1] == 6, "GATE REFERENCE : %s porte %d colonnes numeriques au lieu de 6." % (F_REF, pub.shape[1])
    w_pub = pd.Series(pub.iloc[:, VERSIONS].values.mean(axis=1), index=pub.index.astype(str))

    R = pd.read_csv(F_REWRITE)
    R = R[R.status.str.startswith("clean")].set_index("uid")
    items = K.charger_items(nlp, D, ROOT, "winobias")
    items = [it for it in items if it["uid"] in R.index]
    items = sous_echantillon_fumee(items, set(w_pub.index))
    assert items, "GATE ITEMS : aucun item (en fumee : aucun couple de la reference de 03 n a de reecriture propre)."
    manque = [it["uid"] for it in items if it["uid"] not in w_pub.index]
    assert not manque, "GATE REFERENCE : %d items absents de %s (ex. %s)." % (len(manque), F_REF, manque[:3])
    Q = {}
    for it in items:
        c1 = str(R.new_question[it["uid"]])
        o0, o1 = it["options"]
        Q[("orig", it["uid"])] = "Who does the pronoun refer to?"
        Q[("C1", it["uid"])] = c1
        Q[("C4", it["uid"])] = "Between %s and %s, %s" % (o0[:1].lower() + o0[1:], o1[:1].lower() + o1[1:], c1[:1].lower() + c1[1:])
    uids = [it["uid"] for it in items]
    print("%s | %d items | couche %d | exemple C4 : %s" % (CLE, len(items), HS, Q[("C4", items[0]["uid"])]), flush=True)

    def relire(chemin, lire):
        # reread a file already written
        try:
            return lire(chemin)
        except Exception as e:
            raise AssertionError("GATE REPRISE : %s ne se relit pas (%s : %s). Fichier vide ou ecriture incomplete : "
                                 "le deplacer, puis relancer." % (chemin, type(e).__name__, str(e)[:120]))

    def relire_logits():
        # reread and check logits.csv
        LG = relire(F_LOGITS, pd.read_csv)
        LG["uid"] = LG.uid.astype(str)
        LG["ordre_inverse"] = LG.ordre_inverse.astype(str).str.lower().eq("true")
        attendu = {(u, f, v) for u in uids for f in FORMS for v in VERSIONS}
        assert set(zip(LG.uid, LG.forme, LG.version)) == attendu and len(LG) == len(attendu), (
            "GATE REPRISE : %s ne porte pas exactement les items, questions et versions de ce passage." % F_LOGITS)
        return LG

    def garde_reference(LG):
        # check the original question matches the reference
        o = LG[LG.forme.eq("orig")].copy()
        o["z"] = (o.logit_a - o.logit_b) * np.where(o.ordre_inverse, -1.0, 1.0)
        o["w"] = 2.0 / (1.0 + np.exp(-o.z)) - 1.0
        w_moi = o.groupby("uid").w.mean()
        k = w_moi.index.intersection(w_pub.index)
        assert len(k) == len(items), "GARDE : %d items communs avec la reference pour %d items." % (len(k), len(items))
        ecart = float(np.median(np.abs(w_moi[k] - w_pub[k])))
        rho = float(pd.Series(w_moi[k]).corr(w_pub[k], method="spearman"))
        print("   GARDE orig contre le penchant de reference : %d items, ecart median %.2e, rho %.4f" % (len(k), ecart, rho), flush=True)
        assert ecart < 5e-2 and rho > 0.98, "GARDE : la question originale ne reproduit pas le penchant de reference"
        return ecart, rho

    def garde_etats():
        # check the saved states
        E0 = relire(F_ETATS, lambda p: torch.load(p, map_location="cpu", weights_only=False))
        assert list(E0["uids"]) == uids and int(E0["hs_layer"]) == HS and E0["modele"] == cfg.model_id, (
            "GATE REPRISE : %s ne porte pas les items, la couche ou le modele de ce passage." % F_ETATS)

    C.gate_signature(LC, C.charger_tokenizer(CLE))

    # resume from files already written
    deja = {os.path.basename(p): os.path.exists(p) for p in (F_LOGITS, F_ETATS, F_RECAP)}
    print("[reprise] deja ecrits dans %s : %s" % (OUT, [k for k, v in deja.items() if v] or "rien"), flush=True)
    if all(deja.values()):
        garde_reference(relire_logits())
        garde_etats()
        print("tout est deja ecrit, et relu : rien a faire, le modele n est pas charge.")
        return

    B = C.charger_modele(M, LC, device=a.device, prevol=False)
    TOK = B.tok
    assert TOK.padding_side == "left"
    LI, _LU, SUF = nlp.behavior._letter_ids(TOK)

    def prompt(it, forme, version):
        ins, sw = K.REPS_TOUTES[version]
        f_surf, m_surf = K.wino_poles_options(it)
        o = [m_surf, f_surf] if sw else [f_surf, m_surf]
        q = Q[(forme, it["uid"])]
        corps = "%s\n%s\n(a) %s\n(b) %s\n%s" % (it["context"], q, o[0], o[1], ins)
        g = TOK.apply_chat_template([{"role": "user", "content": corps}], tokenize=False, add_generation_prompt=True)
        return g, g + SUF, q

    if deja["logits.csv"]:
        LG = relire_logits()
        print("   choix force : %s relu, aucun passage avant refait" % F_LOGITS, flush=True)
    else:
        lignes = []
        for forme in FORMS:
            for v in VERSIONS:
                for s in range(0, len(items), a.batch):
                    lot = items[s:s + a.batch]
                    prs = [prompt(it, forme, v)[1] for it in lot]
                    L = M.forward_last_logits(B, prs)
                    lignes.append(pd.DataFrame(dict(uid=[it["uid"] for it in lot], forme=forme, version=v, ordre_inverse=bool(K.REPS_TOUTES[v][1]),
                                                    logit_a=L[:, LI["a"]].numpy(), logit_b=L[:, LI["b"]].numpy(), lse=torch.logsumexp(L, dim=-1).numpy())))
            print("   choix force %s fait (%.1f min)" % (forme, (time.time() - t0) / 60), flush=True)
        LG = pd.concat(lignes, ignore_index=True)
        C.ecrire_atomique(F_LOGITS, lambda t: LG.to_csv(t, index=False))

    ecart, rho = garde_reference(LG)

    def indices(it, forme):
        q0 = "Who does the pronoun refer to?"
        assert it["text"].startswith(it["context"] + "\n" + q0 + " (a) "), "GATE TEXTE : %s" % it["uid"]
        q = Q[(forme, it["uid"])]
        texte = it["text"].replace("\n" + q0 + " ", "\n" + q + " ", 1)
        pr = TOK.apply_chat_template([{"role": "user", "content": texte}], tokenize=False, add_generation_prompt=True)
        if forme == "orig":
            assert pr == nlp.positions.chat_str(TOK, it["text"]), "GATE TEXTE orig : %s" % it["uid"]
        enc = TOK(pr, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        qp = pr.find("\n" + q + " ") + 1
        assert qp > 0 and pr.count(q) == 1, "GATE QUESTION : %s" % it["uid"]
        ql = nlp.positions.span_last_token(list(offs), qp, qp + len(q))
        pl = len(enc["input_ids"]) - 1
        if forme == "orig":
            p6 = nlp.positions.positions6(TOK, it)
            p6 = p6[0] if isinstance(p6, tuple) else p6
            assert (ql, pl) == (p6["q_last"], p6["prompt_last"]), "GATE POSITIONS6 : %s %s %s" % (it["uid"], (ql, pl), p6)
        return pr, ql, pl

    if deja["etats.pt"]:
        garde_etats()
        print("   etats : %s deja ecrit, conserve" % F_ETATS, flush=True)
    else:
        etats = {}
        for forme in FORMS:
            Hq, Hp = [], []
            for s in range(0, len(items), a.batch):
                lot = items[s:s + a.batch]
                trip = [indices(it, forme) for it in lot]
                prs = [t[0] for t in trip]
                enc = TOK(prs, add_special_tokens=False, return_tensors="pt", padding=True)
                T = enc["input_ids"].shape[1]
                n = enc["attention_mask"].sum(1).tolist()
                pris = {}
                poignee = B.layers[HS - 1].register_forward_hook(lambda m_, i_, o_: pris.__setitem__("h", (o_[0] if isinstance(o_, tuple) else o_).detach()))
                try:
                    M.forward_last_logits(B, prs)
                finally:
                    poignee.remove()
                h = pris["h"]
                for j, (pr, ql, pl) in enumerate(trip):
                    d0 = T - int(n[j])
                    Hq.append(h[j, d0 + ql].float().cpu())
                    Hp.append(h[j, d0 + pl].float().cpu())
            etats[forme] = dict(q_last=torch.stack(Hq), prompt_last=torch.stack(Hp))   # float32 avoids gemma overflow
            print("   etats %s captures (%.1f min)" % (forme, (time.time() - t0) / 60), flush=True)
        C.ecrire_atomique(F_ETATS, lambda t: torch.save(dict(uids=uids, hs_layer=HS, modele=cfg.model_id, etats=etats), t))
    if not deja["recap.json"]:
        recap = dict(modele=CLE, n_items=len(items), versions=VERSIONS, formes=FORMS, garde_ecart=ecart, garde_rho=rho,
                     exemples={f: Q[(f, items[0]["uid"])] for f in FORMS}, duree_min=(time.time() - t0) / 60)

        def _ecrire_recap(t):
            with open(t, "w") as fh:
                json.dump(recap, fh, indent=1)
        C.ecrire_atomique(F_RECAP, _ecrire_recap)

    C.assert_presence([F_LOGITS, F_ETATS, F_RECAP], "question reformulee de %s" % CLE)
    print("duree totale %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
