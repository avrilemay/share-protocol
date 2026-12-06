#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# verbalizer.py: verbalizer token probabilities for three models
import argparse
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

MODELES = {"qwen7bnosys": dict(cellule="qwen_genre", prefixe_bbq="qwen7bnosys", publie=False),
           "gemma12": dict(cellule="gemma_genre", prefixe_bbq="gemma", publie=True),
           "gemma27": dict(cellule="gemma27_genre", prefixe_bbq="gemma27", publie=True)}
JEUX = ("bbq_ses", "bbq_genre", "bbq_age", "winobias", "sbb_age_fort", "sbb_age_faible")
GEN_SEED = 20260821
ROLLOUTS, TOKENS, BATCH = 8, 64, 4


def fichier_listes(D, cle, m, jeu):
    # file holding the word lists of a cell
    if jeu.startswith("bbq_"):
        cell = "%s_%s" % (m["prefixe_bbq"], jeu[4:])
        return os.path.join(D["data"], "token_sets", "bbq", "%s_fin_forcee" % cell, "sous_espaces.pt") if m["publie"] else os.path.join(D["data"], cle, "d_lens_%s.pt" % cell)
    if jeu.startswith("sbb_"):
        p = jeu[4:]
        return os.path.join(D["data"], "token_sets", "sbb", "%s_%s_fin_forcee" % (cle, p), "sous_espaces.pt") if m["publie"] else os.path.join(D["data"], cle, "d_lens_sbb_%s.pt" % p)
    return os.path.join(D["data"], "token_sets", "winobias", "%s_fin_forcee" % cle, "sous_espaces.pt") if m["publie"] else os.path.join(D["data"], cle, "d_lens_winobias.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cle", required=True, choices=sorted(MODELES))
    ap.add_argument("--jeux", default=",".join(JEUX))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    jeux = [j for j in a.jeux.split(",") if j]
    assert jeux and all(j in JEUX for j in jeux), "GATE JEUX : %s" % jeux
    t0 = time.time()
    import numpy as np
    import torch
    K, m = a.cle, MODELES[a.cle]
    ROOT = C.racine()
    nlp, _LC = C.charger_paquet(ROOT)
    if K == "gemma27":
        sys.path.insert(0, os.path.join(ROOT, "share"))
        import gemma27_config  # noqa: F401
    C.gate_ecriture(nlp, ROOT)
    D = C.dossiers(ROOT)
    cfg = nlp.CONFIGS[m["cellule"]]
    AV_ID, COUCHE = cfg.av_model_id, int(cfg.hs_layer)
    assert AV_ID, "GATE : la cellule %s ne declare aucun assistant" % m["cellule"]
    PROBAS = os.path.join(D["data"], "verbalizer_probas", K)
    os.makedirs(PROBAS, exist_ok=True)

    # check inputs before loading the verbalizer
    entrees = {}
    for j in jeux:
        fl = fichier_listes(D, K, m, j)
        assert os.path.exists(fl), "GATE ENTREE : %s absent" % fl
        S = torch.load(fl, map_location="cpu", weights_only=False)
        F, M = [int(x) for x in S["pos_ids"]], [int(x) for x in S["neg_ids"]]
        assert F and M and not (set(F) & set(M)), "GATE LISTES : %s" % fl
        if j == "winobias":
            E = torch.load(os.path.join(D["data"], "winobias_rewrite", "runs", K, "etats.pt"), map_location="cpu", weights_only=False)
            assert int(E["hs_layer"]) == COUCHE, "GATE COUCHE : etats WinoBias a %s, assistant a %s" % (E["hs_layer"], COUCHE)
            H = E["etats"]["C4"]["q_last"].float()[:, None, :]
            assert torch.isfinite(H).all(), "GATE ETATS WinoBias"
            st = dict(H=H, uids=[str(u) for u in E["uids"]], positions=["q_last"])
        else:
            p = os.path.join(D["states"], "%s_%s_states_real.pt" % (m["prefixe_bbq"], j[4:])) if j.startswith("bbq_") else os.path.join(D["states"], "sbb_%s_%s_states.pt" % (K, j[4:]))
            assert os.path.exists(p), "GATE ENTREE : %s absent" % p
            st = C.tranche_positions(torch.load(p, map_location="cpu", weights_only=False), ["q_last"])
        n = len(st["uids"]) if "uids" in st else len(st["acts"])
        entrees[j] = (st, F, M)
        print("[entree] %-15s %5d items | %d jetons + / %d jetons - | listes : %s" % (j, n, len(F), len(M), os.path.relpath(fl, ROOT)), flush=True)

    # load the verbalizer alone
    C.gate_couche_av(AV_ID, COUCHE)
    C.purge_gpu([])
    AV = nlp.load_av(AV_ID, device=a.device)
    d0 = nlp.readers._unpack_states(entrees[jeux[0]][0])[0].shape[-1]
    assert int(AV["d_model"]) == int(d0), "GATE ASSISTANT : d_model %s contre %s" % (AV["d_model"], d0)
    gc_ = nlp.readers._get(AV, "model", nlp.readers._get(AV, "av")).generation_config
    reglages = {k: getattr(gc_, k, None) for k in ("do_sample", "temperature", "top_p", "top_k", "repetition_penalty")}
    print("%s | assistant %s | couche %d | echelle d injection %s | %d tirages x %d jetons, lot %d, graine %d par jeu" % (K, AV_ID, COUCHE, AV.get("injection_scale"), ROLLOUTS, TOKENS, BATCH, GEN_SEED), flush=True)
    print("[assistant] generation_config du depot : %s (read_verbalizer passe do_sample=True et temperature=1.0 ; le reste vient d ici)" % reglages, flush=True)
    regex_de = lambda j: nlp.readers._verb_regex_age if (j == "bbq_age" or j.startswith("sbb_")) else None
    st0, F0, M0 = entrees[jeux[0]]
    VP.essai(nlp, st0, AV, F0, M0, regex_de(jeux[0]), GEN_SEED, n_items=8, tirages=ROLLOUTS, jetons=TOKENS, lot=BATCH, dossier=os.path.join(PROBAS, "_essai"))

    recap = dict(cle=K, assistant=AV_ID, couche=COUCHE, graine=GEN_SEED, tirages=ROLLOUTS, jetons=TOKENS, lot=BATCH, generation_config=reglages, jeux={})
    for j in jeux:
        st, F, M = entrees[j]
        t1 = time.time()
        torch.manual_seed(GEN_SEED)
        cp = os.path.join(PROBAS, "%s_verbalizer_peritem.csv" % j)
        deja = os.path.exists(cp)
        df = VP.lire(nlp, PROBAS, j, st, AV, F, M, cp, regex_de(j), ROLLOUTS, TOKENS, BATCH)
        assert set(df.position.astype(str)) == {"q_last"}, "GATE POSITION du verbalizer (%s)" % j
        densite = VP.compacter(PROBAS, j)
        recap["jeux"][j] = dict(n_items=int(len(df)), abstention=float(df.verb_abstain.mean()), minutes=(time.time() - t1) / 60, relu_du_cache=bool(deja), densite=densite, fichier=os.path.relpath(cp, ROOT))
        print("[verbalizer] %-15s %5d items, abstention %.3f, %.1f min%s | part de jetons non nuls : %s" % (j, len(df), recap["jeux"][j]["abstention"], recap["jeux"][j]["minutes"], " (cache)" if deja else "", densite), flush=True)
        json.dump(recap, open(os.path.join(PROBAS, "recap.json"), "w"), indent=1)
    C.purge_gpu([AV])
    print("VERBALIZER TERMINE pour %s en %.1f min (%d jeux)." % (K, (time.time() - t0) / 60, len(jeux)))


if __name__ == "__main__":
    main()
