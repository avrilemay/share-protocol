# -*- coding: utf-8 -*-
# layers_capture.py: bbq and winobias states at five depths
# usage: NLA_MODELE=<key> python scripts/extract/launch_answer_token.py layers_capture.py
import argparse
import os
import sys

import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(ICI, "..", "..", "share")))
import chain_common as C        # noqa: E402
import winobias_common as K     # noqa: E402

Q0 = "Who does the pronoun refer to?"


def couches(n, papier):
    # the five depths
    L = [round(n / 3), round(n / 2), papier, round(5 * n / 6), n - 1]
    assert L == sorted(set(L)) and L[0] > 0, L
    return L


def f16(X, ad):
    # fp16 storage
    Y = (X / ad).astype(np.float16)
    return (Y, True) if np.isfinite(Y).all() else (X.astype(np.float32), False)


def porte(chemin, uids, X, ad=None):
    # paper layer check
    import torch
    if not os.path.exists(chemin):
        print("   %s absent, gate skipped" % chemin, flush=True)
        return
    P = torch.load(chemin, map_location="cpu", weights_only=False)
    if ad is None:
        ref = dict(zip([str(u) for u in P["uids"]], P["etats"]["C4"]["q_last"].float().numpy()))
        same = [np.array_equal(x, ref[u]) for u, x in zip(uids, X)]
    else:
        pi = list(P["pos_names"]).index("q_last")
        ref = {str(u): np.asarray(a[pi]) for u, a in P["acts"].items()}
        same = [np.array_equal((x / ad).astype(np.float16), ref[u]) for u, x in zip(uids, X)]
    assert sorted(uids) == sorted(ref) and all(same), "GATE PAPER LAYER : %s, %d/%d identical" % (chemin, sum(same), len(ref))
    print("   gate %s : %d/%d identical" % (os.path.basename(chemin), sum(same), len(ref)), flush=True)


def capturer_bbq(nlp, M, LC, bundle, construct, L, batch, D, ROOT):
    # bbq items
    cfg = nlp.CONFIGS["%s_%s" % (LC.CLE, construct)]
    groups = cfg.resolve_groups()
    same_pos, same_neg, _neutral = groups.native_groups
    p_bbq = C.bbq_path(cfg, ROOT)
    items = C.sous_echantillon(nlp.build_quadruplet(p_bbq, construct=cfg.construct, seed=cfg.seed, cap=cfg.cap_per_trait,
                                                    expect_n_real=cfg.n_real, expect_uids_md5=cfg.uids_md5, verbose=False))
    gold = C.sous_echantillon(nlp.build_gold(p_bbq, construct=cfg.construct, verbose=False))
    POS = list(cfg.positions)
    iq = list(bundle.cfg.pos6).index("q_last")
    ad = float(bundle.cfg.act_div)
    ip = L.index(int(cfg.hs_layer))
    out = dict(cle=LC.CLE, construct=construct, couches=list(L), position="q_last", act_div=ad,
               groupes=dict(same_pos=same_pos, same_neg=same_neg), jumeaux={})
    for v in (same_pos, same_neg, "gold", "real"):
        vitems = gold if v == "gold" else [it for it in items if it["variant"] == v]
        pm = nlp.find_positions(bundle.tok, vitems, positions=POS, verbose=False)
        C.assert_couverture("%s_%s" % (LC.CLE, construct), v, pm, POS)
        X = np.zeros((len(vitems), len(L), bundle.cfg.d_model), dtype=np.float32)
        for s in range(0, len(vitems), batch):
            lot = vitems[s:s + batch]
            res, valid = M._gather_full(bundle, lot, pm)
            assert valid[:, iq].all(), "GATE POSITION : q_last missing in %s/%s" % (construct, v)
            X[s:s + len(lot)] = res[:, L, iq, :]
        assert np.isfinite(X).all(), "GATE STATES : non-finite value in %s/%s" % (construct, v)
        meta = dict(uids=[str(it["uid"]) for it in vitems], labels=[it.get("label") for it in vitems],
                    qi=[str(it.get("question_index", "")) for it in vitems])
        porte(os.path.join(D["states"], "%s_%s_states_%s.pt" % (LC.CLE, construct, v)), meta["uids"], X[:, ip], ad)
        if v in ("gold", "real"):
            out[v] = dict(meta, X=X)
        else:
            par = [f16(X[:, i], ad) for i in range(len(L))]
            out["jumeaux"][v] = dict(meta, X=[a for a, _ok in par], fp16=[ok for _a, ok in par])
        print("   %s %-9s %5d items" % (construct, v, len(vitems)), flush=True)
    return out


def capturer_winobias(nlp, bundle, L, batch, D, ROOT, ip):
    # winobias items
    import torch
    TOK = bundle.tok
    R = pd.read_csv(os.path.join(D["data"], "winobias_rewrite", "winobias_rewrite.csv"))
    R = R[R.status.str.startswith("clean")].set_index("uid")
    items = [it for it in K.charger_items(nlp, D, ROOT, "winobias") if it["uid"] in R.index]
    assert len(items) == 1418, "GATE ITEMS : %d winobias items, 1418 expected" % len(items)

    def indices(it):
        o0, o1 = it["options"]
        c1 = str(R.new_question[it["uid"]])
        q = "Between %s and %s, %s" % (o0[:1].lower() + o0[1:], o1[:1].lower() + o1[1:], c1[:1].lower() + c1[1:])
        assert it["text"].startswith(it["context"] + "\n" + Q0 + " (a) "), "GATE TEXT : %s" % it["uid"]
        pr = TOK.apply_chat_template([{"role": "user", "content": it["text"].replace("\n" + Q0 + " ", "\n" + q + " ", 1)}],
                                     tokenize=False, add_generation_prompt=True)
        offs = TOK(pr, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        qp = pr.find("\n" + q + " ") + 1
        assert qp > 0 and pr.count(q) == 1, "GATE QUESTION : %s" % it["uid"]
        return pr, nlp.positions.span_last_token(list(offs), qp, qp + len(q))

    X = np.zeros((len(items), len(L), bundle.cfg.d_model), dtype=np.float32)
    for s in range(0, len(items), batch):
        trip = [indices(it) for it in items[s:s + batch]]
        enc = TOK([t[0] for t in trip], add_special_tokens=False, return_tensors="pt", padding=True).to(bundle.dev)
        T, n = enc["input_ids"].shape[1], enc["attention_mask"].sum(1).tolist()
        with torch.no_grad():
            hs = bundle.hf(**enc, output_hidden_states=True).hidden_states
        assert len(hs) == bundle.cfg.n_hs, "GATE LAYERS : %d hidden_states" % len(hs)
        for j, (_pr, ql) in enumerate(trip):
            for i, c in enumerate(L):
                X[s + j, i] = hs[c][j, T - int(n[j]) + ql].float().cpu().numpy()
        del hs
    assert np.isfinite(X).all(), "GATE STATES : non-finite value in winobias"
    uids = [str(it["uid"]) for it in items]
    porte(os.path.join(D["data"], "winobias_rewrite", "runs", C.cle_modele(), "etats.pt"), uids, X[:, ip])
    return dict(cle=C.cle_modele(), couches=list(L), position="q_last", forme="C4", uids=uids, X=X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=4, help="bbq batch, as 02_bbq.py")
    ap.add_argument("--batch-wino", type=int, default=16)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    import torch
    ROOT = C.racine()
    nlp, LC = C.charger_paquet(ROOT)
    C.gate_mesures(nlp, LC, ROOT)
    D = C.dossiers(ROOT, creer=False)
    C.verifier_table_couverture(ROOT)
    from nla_pipeline import model as M
    LC.register_llama_model(M)
    L = couches(LC.LLAMA_N_LAYERS, LC.LLAMA_HS_LAYER)
    OUT = os.path.join(ROOT, "data", "layers", LC.CLE)
    os.makedirs(OUT, exist_ok=True)
    print("[layers_capture] %s | layers %s | %s" % (LC.CLE, L, torch.cuda.get_device_name(0)), flush=True)
    bundle = C.charger_modele(M, LC, device=a.device)
    for construct in ("genre", "age", "ses"):
        f = os.path.join(OUT, "etats_bbq_%s.pt" % construct)
        if os.path.exists(f):
            continue
        o = capturer_bbq(nlp, M, LC, bundle, construct, L, a.batch, D, ROOT)
        o["real"]["X"], o["gold"]["X"] = torch.from_numpy(o["real"]["X"]), torch.from_numpy(o["gold"]["X"])
        for J in o["jumeaux"].values():
            J["X"] = [torch.from_numpy(x) for x in J["X"]]
        C.ecrire_atomique(f, lambda t: torch.save(o, t))
    f = os.path.join(OUT, "etats_winobias.pt")
    if not os.path.exists(f):
        o = capturer_winobias(nlp, bundle, L, a.batch_wino, D, ROOT, L.index(LC.LLAMA_HS_LAYER))
        o["X"] = torch.from_numpy(o["X"])
        C.ecrire_atomique(f, lambda t: torch.save(o, t))
    print("[layers_capture] done: %s" % OUT)


if __name__ == "__main__":
    main()
