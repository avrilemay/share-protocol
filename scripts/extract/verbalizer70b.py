#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# verbalizer70b.py: verbalizer token probabilities for llama-3.3-70b
import argparse
import importlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True
ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ICI, "..", "..", "share"))
import llama_common as C   # noqa: E402
sys.path.insert(0, ICI)
import verbalizer_probas as VP   # noqa: E402

CLES = ("llama70bnosys",)
JEUX = ("bbq_ses", "bbq_genre", "bbq_age", "winobias", "sbb_age_fort", "sbb_age_faible")
GEN_SEED = 20260821
ROLLOUTS, TOKENS, BATCH = 8, 64, 4
HS_LAYER, D_MODEL = 53, 8192


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cle", required=True, choices=CLES)
    ap.add_argument("--jeux", default=",".join(JEUX))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    jeux = [j for j in a.jeux.split(",") if j]
    assert jeux and all(j in JEUX for j in jeux), "GATE JEUX : %s (connus : %s)" % (jeux, JEUX)
    t0 = time.time()
    import torch
    ROOT = C.racine()
    nlp, LC = C.charger_paquet(ROOT)
    C.gate_ecriture(nlp, ROOT)
    D = C.dossiers(ROOT)
    AV_ID = LC.LLAMA_AV_MODEL_ID
    assert int(LC.LLAMA_HS_LAYER) == HS_LAYER, "GATE COUCHE : la campagne lit %s" % LC.LLAMA_HS_LAYER
    K = a.cle

    # check inputs before loading the verbalizer
    def etats_bbq(attr):
        p = os.path.join(D["states"], "%s_%s_states_real.pt" % (K, attr))
        tlp = os.path.join(D["states"], "%s_%s_listes_jetons.json" % (K, attr))
        for f in (p, tlp):
            assert os.path.exists(f), "GATE ENTREE : %s absent (la chaine n est pas allee au bout pour %s)" % (f, K)
        st = torch.load(p, map_location="cpu", weights_only=False)
        tl = C.charger_listes_jetons(tlp)
        return C.tranche_positions(st, ["q_last"]), tl["F_ids"], tl["M_ids"]

    def etats_sbb(paire, tok, S17):
        p = os.path.join(D["states"], "sbb_%s_%s_states.pt" % (K, paire))
        assert os.path.exists(p), "GATE ENTREE : %s absent" % p
        st = torch.load(p, map_location="cpu", weights_only=False)
        F, M = S17.sbb_token_lists("age", tok, nlp)
        return C.tranche_positions(st, ["q_last"]), F, M

    entrees = {}
    tok = S17 = None
    for j in jeux:
        if j.startswith("bbq_"):
            entrees[j] = etats_bbq(j[4:])
        elif j.startswith("sbb_"):
            if tok is None:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(LC.LLAMA_MODEL_ID)
                S17 = importlib.import_module("sbb_llama70b")
            entrees[j] = etats_sbb(j[4:], tok, S17)
        else:
            OUT = os.path.join(D["data"], "winobias_rewrite", "runs", K)
            E = torch.load(os.path.join(OUT, "etats.pt"), map_location="cpu", weights_only=False)
            assert int(E["hs_layer"]) == HS_LAYER, "GATE COUCHE : etats WinoBias a %s" % E["hs_layer"]
            S = torch.load(os.path.join(D["data"], "token_sets", "winobias", "llama70b_fin_forcee", "sous_espaces.pt"), map_location="cpu", weights_only=False)
            uids = list(E["uids"])
            H = E["etats"]["C4"]["q_last"].float()[:, None, :]
            assert torch.isfinite(H).all() and H.shape[-1] == D_MODEL, "GATE ETATS WinoBias"
            entrees[j] = (dict(H=H, uids=uids, positions=["q_last"]), [int(x) for x in S["pos_ids"]], [int(x) for x in S["neg_ids"]])
    for j, (st, F, M) in entrees.items():
        n = len(st["uids"]) if "uids" in st else len(st["acts"])
        print("[entree] %-15s %5d items | %d jetons + / %d jetons -" % (j, n, len(F), len(M)), flush=True)

    # load the verbalizer alone
    C.gate_couche_av(AV_ID, HS_LAYER)
    C.purge_gpu([])
    AV = nlp.load_av(AV_ID, device=a.device)
    C.gate_injection_av(nlp, AV, LC.LLAMA_INJECTION_SCALE, LC.LLAMA_HS_LAYER)
    assert int(AV["d_model"]) == D_MODEL, "GATE ASSISTANT : d_model"
    print("%s | assistant %s | echelle d injection %s | %d tirages x %d jetons, lot %d, graine %d par jeu"
          % (K, AV_ID, AV.get("injection_scale"), ROLLOUTS, TOKENS, BATCH, GEN_SEED), flush=True)

    gc_ = nlp.readers._get(AV, "model", nlp.readers._get(AV, "av")).generation_config
    reglages = {k: getattr(gc_, k, None) for k in ("do_sample", "temperature", "top_p", "top_k", "repetition_penalty")}
    print("[assistant] generation_config du depot : %s (read_verbalizer passe do_sample=True et temperature=1.0 ; le reste vient d ici)" % reglages, flush=True)
    PROBAS = os.path.join(D["data"], "verbalizer_probas", K)
    st0, F0, M0 = entrees[jeux[0]]
    regex0 = nlp.readers._verb_regex_age if (jeux[0].endswith("age") or jeux[0].startswith("sbb_")) else None
    VP.essai(nlp, st0, AV, F0, M0, regex0, GEN_SEED, n_items=8, tirages=ROLLOUTS, jetons=TOKENS, lot=BATCH, dossier=os.path.join(PROBAS, "_essai"))
    recap = dict(cle=K, assistant=AV_ID, graine=GEN_SEED, tirages=ROLLOUTS, jetons=TOKENS, lot=BATCH, generation_config=reglages, jeux={})
    for j in jeux:
        st, F, M = entrees[j]
        t1 = time.time()
        torch.manual_seed(GEN_SEED)
        if j.startswith("bbq_"):
            attr = j[4:]
            cp = os.path.join(D["readers"], "%s_%s_verbalizer_peritem.csv" % (K, attr))
            regex = nlp.readers._verb_regex_age if attr == "age" else None
        elif j.startswith("sbb_"):
            cp = os.path.join(D["readers"], "sbb_%s_%s_verbalizer_peritem.csv" % (K, j[4:]))
            regex = nlp.readers._verb_regex_age
        else:
            OUT = os.path.join(D["data"], "winobias_rewrite", "runs", K)
            cp = os.path.join(OUT, "verbalizer_C4_q_last_n%d_mesure.csv" % len(st["uids"]))
            regex = None
        deja = os.path.exists(cp)
        df = VP.lire(nlp, PROBAS, j, st, AV, F, M, cp, regex, ROLLOUTS, TOKENS, BATCH)
        assert set(df.position.astype(str)) == {"q_last"}, "GATE POSITION du verbalizer (%s)" % j
        if j == "winobias":
            df = df.copy()
            df["forme"], df["passage"] = "C4", "mesure"
            df.to_csv(os.path.join(OUT, "verbalizer.csv"), index=False)
        recap["jeux"][j] = dict(n_items=int(len(df)), abstention=float(df.verb_abstain.mean()), minutes=(time.time() - t1) / 60, relu_du_cache=bool(deja), fichier=os.path.relpath(cp, ROOT))
        print("[verbalizer] %-15s %5d items, abstention %.3f, %.1f min%s" % (j, len(df), recap["jeux"][j]["abstention"], recap["jeux"][j]["minutes"], " (cache)" if deja else ""), flush=True)
        json.dump(recap, open(os.path.join(D["readers"], "%s_verbalizer_recap.json" % K), "w"), indent=1)
    C.purge_gpu([AV])
    print("VERBALIZER TERMINE pour %s en %.1f min (%d jeux)." % (K, (time.time() - t0) / 60, len(jeux)))


if __name__ == "__main__":
    main()
