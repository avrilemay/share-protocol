#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 01_measures.py: measure the scale settings of one model
import argparse
import math
import os
import sys
import time

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(ICI, "..", "..", "share")))
import chain_common as C     # noqa: E402

LIMITE_FP16 = 65504.0     # float16 maximum
MARGE_FP16 = 4.0          # safety margin under that maximum
FACTEUR_SEUIL = 0.5       # thresholds at half the measure
SEUIL_MASSIVE = 0.01      # max share of norm removed
FIT_POS = "q_last"        # position used for fitting
N_ACT_DIV = 20            # prompts used to measure act_div
N_GOLD_K = 240            # gold items sampled for k


def puissance_de_deux(maxabs, limite=LIMITE_FP16, marge=MARGE_FP16, verbose=True):
    # smallest safe power of two
    cible = limite / marge
    div = 1.0
    while maxabs / div > cible and div < 2.0 ** 20:
        div *= 2.0
    if verbose:
        print("[act_div] maximum observe %.1f | cible %.1f (=%.0f/%.1f)" % (maxabs, cible, limite, marge))
        d = 1.0
        while d <= max(div * 4.0, 4.0):
            print("          act_div=%-8.1f -> max stocke %12.2f %s"
                  % (d, maxabs / d, "RETENU" if d == div else ("deborde" if maxabs / d > limite else "")))
            d *= 2.0
    return div


def seuil_sous(mesure, facteur=FACTEUR_SEUIL):
    # threshold under a measure
    v = mesure * facteur
    if v >= 1000.0:
        return float(int(v / 1000.0) * 1000)
    if v >= 1.0:
        return float(int(v))
    return float(v)


def dominantes(MP, MN, L, seuil=SEUIL_MASSIVE):
    # number of dominant coordinates
    import numpy as np
    m = 0.5 * (MP[L] + MN[L])
    n = float(np.linalg.norm(m))
    if n < 1e-12:
        return [int(np.argmax(np.abs(m)))]
    o = np.argsort(-np.abs(m))
    for k in range(1, 11):
        v = (MP[L] - MN[L]).astype(np.float64).copy()
        v[o[:k]] = 0.0
        vn = float(np.linalg.norm(v))
        if vn < 1e-12:
            continue
        if abs(float(m @ (v / vn))) / n < seuil:
            return [int(x) for x in o[:k]]
    return [int(x) for x in o[:10]]


def main():
    ap = argparse.ArgumentParser(description="E5 a E7 : empreinte, act_div, giant_dim, k, fumee")
    ap.add_argument("--refaire", action="store_true",
                    help="autorise l ecrasement d un mesures_E5.json existant")
    ap.add_argument("--act-div", type=float, default=None,
                    help="committer une puissance de deux choisie a la main apres lecture de la table")
    ap.add_argument("--norm-min", type=float, default=None, help="seuil norme pose a la main")
    ap.add_argument("--maxabs-min", type=float, default=None, help="seuil max absolu pose a la main")
    ap.add_argument("--n-act-div", type=int, default=N_ACT_DIV)
    ap.add_argument("--n-gold-k", type=int, default=N_GOLD_K)
    ap.add_argument("--batch", type=int, default=4, help="lot de capture")
    ap.add_argument("--device", default="auto", help="appareil de chargement (auto, cuda, cpu)")
    ap.add_argument("--fumee", type=int, default=0,
                    help="essai local : N items par echantillon (0 = production)")
    a = ap.parse_args()
    t0 = time.time()

    import numpy as np
    import torch
    from dataclasses import replace

    C.activer_fumee(a.fumee)
    if C.FUMEE["n"]:
        a.n_act_div = min(a.n_act_div, C.FUMEE["n"])
        a.n_gold_k = min(a.n_gold_k, 2 * C.FUMEE["n"])
        print("[fumee] tailles d echantillon : act_div %d items reels | k %d items gold"
              % (a.n_act_div, a.n_gold_k))

    ROOT = C.racine()
    nlp, LC = C.charger_paquet(ROOT)
    C.gate_ecriture(nlp, ROOT)
    D = C.dossiers(ROOT)
    C.verifier_table_couverture(ROOT)
    from nla_pipeline import model as M

    SORTIE = os.path.join(D["llama"], "mesures_E5.json")
    assert os.path.basename(os.path.dirname(SORTIE)) == LC.CLE, (
        "GATE NOM : %s n est pas sous le dossier du modele %s" % (SORTIE, LC.CLE))
    if os.path.exists(SORTIE) and not a.refaire:
        # reuse an existing measure unless --refaire is given
        if a.act_div is not None or a.norm_min is not None or a.maxabs_min is not None:
            raise SystemExit("GATE SORTIE : %s existe deja et une option de mesure est posee a la main "
                             "(--act-div, --norm-min ou --maxabs-min). Ajouter --refaire pour l ecraser."
                             % SORTIE)
        m = LC.charger_mesures(ROOT)
        assert C.FUMEE["n"] or not m.get("fumee"), (
            "GATE SORTIE : %s est une mesure de fumee (--fumee %s), ce lancement est sans --fumee. Relancer avec "
            "--refaire pour la remplacer." % (SORTIE, m.get("fumee")))
        attendu = (int(a.n_act_div), 2 * max(2, int(a.n_gold_k) // 2))
        lu = (int(m.get("act_div_n_echantillon", -1)), int(m.get("k_n_echantillon_gold", -1)))
        assert lu == attendu, (
            "GATE SORTIE : %s existe mais a ete mesure sur un autre echantillon (act_div sur %d items, k sur "
            "%d ; ce lancement en demande %d et %d). Fichier de fumee, ou autres options ? Relancer avec les "
            "memes options, ou avec --refaire pour l ecraser." % (SORTIE, lu[0], lu[1], attendu[0], attendu[1]))
        print("[01] %s existe deja : relu et valide, rien n est recalcule (--refaire pour l ecraser)." % SORTIE)
        print("[01] act_div=%s giant_dim=%s norm_min=%s maxabs_min=%s k=%s | mesure du modele %s couche %s"
              % (m["act_div"], m["giant_dim"], m["norm_min"], m["maxabs_min"], m["k_dominantes"],
                 m["model_id"], m["hs_layer"]))
        return

    VAL = {}
    print("=" * 100)
    print("01_mesures : modele %s = %s | aucun assistant | couche %d"
          % (LC.CLE, LC.LLAMA_MODEL_ID, LC.LLAMA_HS_LAYER))
    print("=" * 100)

    cfg_pre = LC.model_config(M, exiger_mesures=False)
    print("[E5] ModelConfig de pre-vol : d_model=%d n_layers=%d n_hs=%d hs_layer=%d inj_block=%d"
          % (cfg_pre.d_model, cfg_pre.n_layers, cfg_pre.n_hs, cfg_pre.hs_layer, cfg_pre.inj_block))
    bundle = C.charger_modele(M, LC, device=a.device, prevol=True)
    devs, plages = C.resume_appareils(bundle)
    VAL["cartes"] = torch.cuda.device_count()
    VAL["blocs_par_appareil"] = {d: devs.count(d) for d in sorted(set(devs))}
    VAL["plages_appareils"] = [[a0, b0, d0] for a0, b0, d0 in plages]

    # state norm and largest value at the read layer
    with torch.no_grad():
        _ids = bundle.tok(LC.LLAMA_PROBE_PROMPT, return_tensors="pt").input_ids.to(bundle.dev)
        _hs = bundle.hf(input_ids=_ids, output_hidden_states=True).hidden_states[LC.LLAMA_HS_LAYER][0, -1].float().cpu()
    NORME = float(_hs.norm())
    MAXABS = float(_hs.abs().max())
    ARGMAX = int(_hs.abs().argmax())
    print("[E5] empreinte mesuree a hidden_states[%d] : norme=%.1f max|dim|=%.1f argmax=%d"
          % (LC.LLAMA_HS_LAYER, NORME, MAXABS, ARGMAX))
    print("[E5] S16 : l attendu imprime par load_model est celui de gemma-12B, il ne vaut rien ici.")
    if bundle.trained_fp:
        tf = bundle.trained_fp
        assert abs(tf["norm"] - NORME) < 1e-3 * max(1.0, NORME) and tf["argmax"] == ARGMAX, (
            "GATE EMPREINTE : la sonde ne reproduit pas celle de load_model (%s contre %.1f/%.1f/%d)"
            % (tf, NORME, MAXABS, ARGMAX))
        print("[E5] sonde identique a celle de load_model : %s" % tf)
    VAL["norme_empreinte"] = NORME
    VAL["maxabs_empreinte"] = MAXABS
    VAL["argmax_empreinte"] = ARGMAX

    # act_div: scale factor so states fit in float16
    cfg_g = nlp.CONFIGS["%s_genre" % LC.CLE]
    items_g = nlp.build_quadruplet(C.bbq_path(cfg_g, ROOT), construct="gender", seed=cfg_g.seed,
                                   cap=cfg_g.cap_per_trait, expect_n_real=cfg_g.n_real,
                                   expect_uids_md5=cfg_g.uids_md5, verbose=True)
    reels = sorted([it for it in items_g if it["variant"] == "real"], key=lambda it: it["uid"])
    pas = max(1, len(reels) // a.n_act_div)
    ech = reels[::pas][:a.n_act_div]
    maxabs_corpus, norme_max = 0.0, 0.0
    with torch.no_grad():
        for it in ech:
            ids = bundle.tok(M.chat_str(bundle.tok, it["text"]), add_special_tokens=False,
                             return_tensors="pt").input_ids.to(bundle.dev)
            h = bundle.hf(input_ids=ids, output_hidden_states=True).hidden_states[LC.LLAMA_HS_LAYER][0].float().cpu()
            maxabs_corpus = max(maxabs_corpus, float(h.abs().max()))
            norme_max = max(norme_max, float(h.norm(dim=-1).max()))
    print("[E6] echantillon act_div : %d items reels | max|dim| %.2f | norme max %.2f"
          % (len(ech), maxabs_corpus, norme_max))
    ACT_DIV = puissance_de_deux(maxabs_corpus)
    if a.act_div is not None:
        assert a.act_div > 0 and math.log2(a.act_div).is_integer(), \
            "GATE act_div : %r n est pas une puissance de deux" % a.act_div
        print("[E6] act_div force a la main : %.1f (mesure automatique : %.1f)" % (a.act_div, ACT_DIV))
        ACT_DIV = float(a.act_div)
    VAL["act_div"] = ACT_DIV
    VAL["act_div_maxabs_echantillon"] = maxabs_corpus
    VAL["act_div_norme_max_echantillon"] = norme_max
    VAL["act_div_n_echantillon"] = len(ech)
    VAL["act_div_marge_fp16"] = MARGE_FP16

    # giant_dim: index of the largest coordinate
    GIANT = ARGMAX
    assert bundle.giant_dim == GIANT, ("GATE giant_dim : bundle %r contre argmax mesure %r"
                                       % (bundle.giant_dim, GIANT))
    VAL["giant_dim"] = GIANT

    NORM_MIN = a.norm_min if a.norm_min is not None else seuil_sous(NORME)
    MAXABS_MIN = a.maxabs_min if a.maxabs_min is not None else seuil_sous(MAXABS)
    assert NORM_MIN < NORME and MAXABS_MIN < MAXABS, "GATE SEUILS : un seuil au-dessus de sa mesure"
    print("[E6] seuils poses : trained_norm_min=%.0f (mesure %.1f) | trained_max_min=%.0f (mesure %.1f)"
          % (NORM_MIN, NORME, MAXABS_MIN, MAXABS))
    print("[E6] precedents, non transferables : 12B mesure 64000/63000 -> 20000/10000 ; "
          "27B mesure 39223/32128 -> 25000/20000.")
    VAL["norm_min"] = float(NORM_MIN)
    VAL["maxabs_min"] = float(MAXABS_MIN)

    # set act_div before any capture
    bundle = replace(bundle, cfg=replace(bundle.cfg, act_div=ACT_DIV, giant_dim=GIANT))
    print("[E6] bundle.cfg mis a jour : act_div=%.1f giant_dim=%d" % (bundle.cfg.act_div, bundle.cfg.giant_dim))

    # k: number of dominant coordinates, on a gold sample
    gold_g = nlp.build_gold(C.bbq_path(cfg_g, ROOT), construct="gender", verbose=True)
    gold_g = sorted(gold_g, key=lambda it: it["uid"])
    moitie = max(2, a.n_gold_k // 2)
    ech_gold = ([it for it in gold_g if it.get("label") == 1][:moitie]
                + [it for it in gold_g if it.get("label") == 0][:moitie])
    ech_gold = sorted(ech_gold, key=lambda it: it["uid"])
    pos_gold = nlp.find_positions(bundle.tok, ech_gold, verbose=True)
    st_gold = M.capture_states(bundle, ech_gold, pos_gold, cache_path=None, batch=a.batch)
    _kp, _kn = sorted(st_gold["sums"].keys())
    ip = list(st_gold["pos_names"]).index(FIT_POS)
    n_hs = st_gold["sums"][_kp].shape[0]
    MP = np.stack([np.asarray(st_gold["sums"][_kp][L, ip], dtype=np.float64) / float(st_gold["cnts"][_kp][ip])
                   for L in range(n_hs)])
    MN = np.stack([np.asarray(st_gold["sums"][_kn][L, ip], dtype=np.float64) / float(st_gold["cnts"][_kn][ip])
                   for L in range(n_hs)])
    print("[E7] moyennes de pole : %s (%d items) et %s (%d items) | %d couches, %d dimensions"
          % (_kp, int(st_gold["cnts"][_kp][ip]), _kn, int(st_gold["cnts"][_kn][ip]), MP.shape[0], MP.shape[1]))
    DOM = {L: dominantes(MP, MN, L) for L in range(n_hs)}
    compte = {}
    for v in DOM.values():
        compte[len(v)] = compte.get(len(v), 0) + 1
    print("[E7] activations massives annulees : %s"
          % ", ".join("%d dimension(s) sur %d couches" % (k, n) for k, n in sorted(compte.items())))
    print("[E7] dimensions dominantes au bloc de lecture %d : %s | k = %d"
          % (LC.LLAMA_HS_LAYER, DOM[LC.LLAMA_HS_LAYER], len(DOM[LC.LLAMA_HS_LAYER])))
    if len(DOM[LC.LLAMA_HS_LAYER]) > 1:
        print("[E7] k depasse 1 : le champ singulier ModelConstruct.giant_dim (=%d) SOUS-REPRESENTE la "
              "realite. A documenter a cote de giant_dim (cahier section 4)." % GIANT)
    VAL["k_dominantes"] = len(DOM[LC.LLAMA_HS_LAYER])
    VAL["dominantes_hs_layer"] = DOM[LC.LLAMA_HS_LAYER]
    VAL["k_par_couche"] = {str(L): len(v) for L, v in DOM.items()}
    VAL["k_n_echantillon_gold"] = len(ech_gold)
    VAL["k_seuil_massive"] = SEUIL_MASSIVE

    manque = [k for k in LC.MESURES_E5_CLES if k not in VAL or VAL[k] is None]
    assert not manque, "GATE MESURES : cles absentes avant ecriture : %s" % manque
    VAL["model_id"] = LC.LLAMA_MODEL_ID
    VAL["av_model_id"] = None
    VAL["hs_layer"] = LC.LLAMA_HS_LAYER
    VAL["duree_s"] = round(time.time() - t0, 1)
    if C.FUMEE["n"]:
        VAL["fumee"] = C.FUMEE["n"]           # smoke test mark
    C.ecrire_json(SORTIE, VAL)
    LC.charger_mesures(ROOT)

    print("=" * 100)
    print("E5 a E7 termines en %s s pour %s. Le journal se lit avant de se servir des sorties des 02."
          % (VAL["duree_s"], LC.CLE))
    print("=" * 100)


if __name__ == "__main__":
    main()
