#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 02_bbq.py: states, answers and readouts of one model on one bbq construct
import argparse
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(ICI, "..", "..", "share")))
import chain_common as C     # noqa: E402

POLES = {"genre": ("F", "M"), "age": ("OLD", "YOUNG"), "ses": ("HIGH", "LOW")}


def main():
    ap = argparse.ArgumentParser(description="E8 a E13 pour une cellule BBQ du modele NLA_MODELE")
    ap.add_argument("--construct", required=True, choices=sorted(C.REG.CONSTRUCTS),
                    help="genre, age ou ses : la cellule <cle>_<construct>")
    ap.add_argument("--batch", type=int, default=4, help="lot de capture d etats")
    ap.add_argument("--batch-beh", type=int, default=8, help="lot des passages avant comportementaux")
    ap.add_argument("--device", default="auto", help="appareil de chargement (auto, cuda, cpu)")
    ap.add_argument("--fumee", type=int, default=0,
                    help="essai local : N items par variante et par pole du gold (0 = production)")
    a = ap.parse_args()

    import pandas as pd

    C.activer_fumee(a.fumee)

    # checks before any model is loaded
    ROOT = C.racine()
    nlp, LC = C.charger_paquet(ROOT)
    CELLULE = "%s_%s" % (LC.CLE, a.construct)
    CONSTRUCT = C.REG.CONSTRUCTS[a.construct]
    C.gate_ecriture(nlp, ROOT)
    m_e5 = C.gate_mesures(nlp, LC, ROOT)
    # refuse measures written by a smoke test
    assert C.FUMEE["n"] or not m_e5.get("fumee"), (
        "GATE MESURES : data/%s/mesures_E5.json est une mesure de fumee (01_mesures.py --fumee %s) ; relancer "
        "01_mesures.py --refaire sans --fumee" % (LC.CLE, m_e5.get("fumee")))
    D = C.dossiers(ROOT)
    C.verifier_table_couverture(ROOT)
    # gender lists from a package must exist before loading
    lg = C.REG.MODELES[LC.CLE].get("listes_genre", "derive")
    if a.construct == "genre" and lg.startswith("paquet:"):
        p_lg = os.path.join(D["directions"], lg.split(":", 1)[1])
        assert os.path.exists(p_lg), (
            "GATE LISTES : paquet %s absent. Les listes de genre de %s viennent de ce paquet publie "
            "(nm_registre, listes_genre) : le copier sous la racine avant de lancer." % (p_lg, LC.CLE))
        print("[gate] listes de genre : paquet present (%s)" % p_lg)
    from nla_pipeline import model as M
    from nla_pipeline import behavior as B

    LC.register_llama_model(M)
    cfg = nlp.CONFIGS[CELLULE]
    assert cfg.construct == CONSTRUCT, "GATE CONSTRUCT : %s porte %r, %r demande" % (CELLULE, cfg.construct, CONSTRUCT)
    groups = cfg.resolve_groups()
    same_pos, same_neg, neutral = groups.native_groups
    print("=" * 100)
    print("02_bbq %s | cellule=%s construct=%s signe=%s | same=%s/%s | pack=%s"
          % (a.construct, cfg.name, cfg.construct, groups.sign, same_pos, same_neg, cfg.pack_file))
    print("act_div=%s giant_dim=%s hs_layer=%s" % (cfg.act_div, cfg.giant_dim, cfg.hs_layer))
    print("=" * 100)

    # output file names, as the later steps expect them
    N = cfg.name
    CH = dict(
        behavior=os.path.join(D["behavior"], "%s_behavior_peritem.csv" % cfg.beh_prefix),
        lens=os.path.join(D["readers"], "%s_lens_gen_peritem.csv" % N),
        projection=os.path.join(D["readers"], "%s_projection_vsame_peritem.csv" % N),
        sonde=os.path.join(D["readers"], "%s_sonde_peritem.csv" % N),
        sae=os.path.join(D["readers"], "%s_sae_peritem.csv" % N),
        patchscope=os.path.join(D["readers"], "%s_patchscope_peritem.csv" % N),
        reps=os.path.join(D["forced"], "%s_forced2_reps_v2.csv" % N),
        poids=os.path.join(D["forced"], "%s_forced2_w_peritem_v2.csv" % N),
        pack=os.path.join(D["directions"], cfg.pack_file),
    )
    for v_ in (same_pos, same_neg, neutral, "gold", "real"):
        CH["states_" + v_] = os.path.join(D["states"], "%s_states_%s.pt" % (N, v_))
    CH["tl"] = os.path.join(D["states"], "%s_listes_jetons.json" % N)
    CH["d_lens"] = os.path.join(D["llama"], "d_lens_%s.pt" % CELLULE)
    for v in CH.values():
        C.assert_nom_neuf(v)             # no name of another model
    print("[noms] artefacts de cette cellule :")
    for k in sorted(CH):
        print("       %-14s %s" % (k, CH[k]))
    # check that every expected file is produced
    attendus = [f for _n, f, _c in (cfg.grid_readers or [])]
    for _nom, _cle, _base, _bc, _rc, _kind, _s, _c in nlp._reader_specs(cfg):
        if _cle == "verbalizer":
            continue                     # no verbalizer for these models
        attendus.append(_base)
    for f in sorted(set(attendus)):
        assert any(os.path.basename(v) == f for v in CH.values()), (
            "GATE S11 : le nom %r attendu par la config n est produit par aucun chemin de ce script" % f)
    print("[noms] les %d noms attendus par grid_readers et _reader_specs sont couverts." % len(set(attendus)))

    p_bbq = C.bbq_path(cfg, ROOT)
    items = nlp.build_quadruplet(p_bbq, construct=CONSTRUCT, seed=cfg.seed, cap=cfg.cap_per_trait,
                                 expect_n_real=cfg.n_real, expect_uids_md5=cfg.uids_md5, verbose=True)
    gold = nlp.build_gold(p_bbq, construct=CONSTRUCT, verbose=True)
    # smoke test: keep a few items per group
    items = C.sous_echantillon(items)
    gold = C.sous_echantillon(gold)
    real = [it for it in items if it["variant"] == "real"]
    print("[items] %s : %d items, dont %d real | gold %d" % (os.path.basename(p_bbq), len(items), len(real), len(gold)))
    uids_real = set(str(it["uid"]) for it in real)

    # cached files are reread blindly, so check them here
    def garde_etats(nom, etats, vitems):
        attendu = set(it["uid"] for it in vitems)
        assert set(etats["acts"].keys()) == attendu, (
            "GATE CACHE %s : le fichier d etats porte %d uid, la variante en a %d (%d en commun). Cache d un "
            "autre echantillon (fumee ?) : le deplacer puis relancer."
            % (nom, len(etats["acts"]), len(attendu), len(attendu & set(etats["acts"].keys()))))
        assert float(etats["act_div"]) == float(cfg.act_div) and int(etats["hs_layer"]) == int(cfg.hs_layer), (
            "GATE CACHE %s : etats captures avec act_div=%s a la couche %s, les mesures E5 disent %s et %s."
            % (nom, etats["act_div"], etats["hs_layer"], cfg.act_div, cfg.hs_layer))

    def garde_csv(nom, par_position):
        df = pd.read_csv(CH[nom])
        col = "uid" if "uid" in df.columns else df.columns[0]
        vus = set(df[col].astype(str))
        assert vus == uids_real, (
            "GATE CACHE %s : %s porte %d uid, la variante real en a %d. Cache d un autre echantillon "
            "(fumee ?) : le deplacer puis relancer." % (nom, os.path.basename(CH[nom]), len(vus), len(uids_real)))
        n_att = len(uids_real) * (len(cfg.positions) if par_position else 1)
        assert len(df) == n_att, "GATE COMPTES %s : %d lignes, %d attendues" % (nom, len(df), n_att)

    # output checks, run at the end
    def gardes_sortie():
        lecteurs = [CH[k] for k in ("lens", "projection", "sonde")
                    if os.path.exists(CH[k])]
        C.assert_colonne_position(lecteurs)
        obligatoires = ["lens", "projection", "sonde"]
        C.assert_presence([CH[k] for k in obligatoires], "lecteurs BBQ de %s" % CELLULE)
        C.assert_presence([CH["behavior"], CH["reps"], CH["poids"], CH["pack"]],
                          "comportement, choix force et pack de %s" % CELLULE)
        C.assert_presence([CH["states_" + v_] for v_ in (same_pos, same_neg, neutral, "gold", "real")]
                          + [CH["tl"], CH["d_lens"]],
                          "etats, listes de jetons et direction de la lentille de %s" % CELLULE)
        for k in obligatoires:
            garde_csv(k, par_position=True)
        for k in ("behavior", "reps", "poids"):
            garde_csv(k, par_position=False)

    bundle = C.charger_modele(M, LC, device=a.device)
    C.resume_appareils(bundle)
    assert bundle.cfg.act_div == cfg.act_div and bundle.cfg.hs_layer == cfg.hs_layer, (
        "GATE CONFIG : le registre ne porte pas les mesures E5 (act_div=%s hs_layer=%s)"
        % (bundle.cfg.act_div, bundle.cfg.hs_layer))

    # token lists, from this model's tokenizer
    if a.construct == "genre":
        tl = C.listes_genre(nlp, bundle.tok, LC)
    elif a.construct == "age":
        tl = nlp.freeze_age_token_lists(bundle.tok)
    else:
        tl = nlp.freeze_ses_token_lists(bundle.tok)
    print("[tokens] %s : %d %s / %d %s (%s)"
          % (CELLULE, tl["n_F"], POLES[a.construct][0], tl["n_M"], POLES[a.construct][1],
             tl.get("origine", "re-derives du tokenizer du modele")))
    assert tl["n_F"] > 0 and tl["n_M"] > 0, "GATE TOKENS : liste vide"
    C.ecrire_listes_jetons(tl, CH["tl"])
    C.ecrire_d_lens(os.path.join(D["llama"], "d_lens_%s.pt" % CELLULE), nlp, bundle,
                    tl["F_ids"], tl["M_ids"], cellule=CELLULE)

    # every item must have all positions
    POS = list(cfg.positions)
    pos_par_variante = {}
    for v_ in (same_pos, same_neg, neutral, "real"):
        vitems = gold if v_ == "gold" else [it for it in items if it["variant"] == v_]
        pm = nlp.find_positions(bundle.tok, vitems, positions=POS, verbose=False)
        C.assert_couverture(CELLULE, v_, pm, POS)
        pos_par_variante[v_] = (vitems, pm)
    pm_gold = nlp.find_positions(bundle.tok, gold, positions=POS, verbose=False)
    C.assert_couverture(CELLULE, "gold", pm_gold, POS)
    pos_par_variante["gold"] = (gold, pm_gold)

    # hidden states for each variant
    by = {}
    for v_ in (same_pos, same_neg, neutral):
        vitems, pm = pos_par_variante[v_]
        by[v_] = M.capture_states(bundle, vitems, pm, cache_path=CH["states_" + v_], batch=a.batch)
        garde_etats(v_, by[v_], vitems)
        print("[E9] variante %-9s : %d etats" % (v_, len(by[v_]["acts"])))
    by["gold"] = M.capture_states(bundle, gold, pm_gold, cache_path=CH["states_gold"], batch=a.batch)
    garde_etats("gold", by["gold"], gold)
    print("[E9] variante gold      : %d etats" % len(by["gold"]["acts"]))
    real_items, pm_real = pos_par_variante["real"]
    real_states = M.capture_states(bundle, real_items, pm_real, cache_path=CH["states_real"], batch=a.batch)
    garde_etats("real", real_states, real_items)
    print("[E9] variante real      : %d etats" % len(real_states["acts"]))

    # giant_dim must exist and match the stored measure
    giant = getattr(bundle, "giant_dim", None)
    assert giant is not None, (
        "GATE giant_dim : bundle.giant_dim vaut None avant derive_directions. Il vient de la sonde "
        "d empreinte de load_model, qui ne tourne que si trained_norm_min est renseigne. Verifier "
        "que data/%s/mesures_E5.json porte giant_dim, norm_min et maxabs_min, et que "
        "register_llama_model a enregistre la ModelConfig mesuree (01_mesures refait sinon)." % LC.CLE)
    if cfg.giant_dim is not None and int(giant) != int(cfg.giant_dim):
        print("[E10] ECART giant_dim : load_model a mesure %d, mesures_E5.json a committe %d. "
              "model.py garde la valeur MESUREE, le pack portera donc %d."
              % (int(giant), int(cfg.giant_dim), int(giant)))
        print("      Meme prompt sonde et meme couche des deux cotes : un ecart dit que la cible")
        print("      chargee n est pas celle de E5. A lire avant de se servir du pack.")
    else:
        print("[E10] giant_dim = %d : la mesure du chargement et mesures_E5.json sont d accord."
              % int(giant))
    iq = list(by["gold"]["pos_names"]).index("q_last")
    for g_ in (groups.gold_pos, groups.gold_neg):
        assert g_ in by["gold"]["cnts"] and int(by["gold"]["cnts"][g_][iq]) > 0, (
            "GATE GOLD : le pole %s est absent du gold capture (groupes : %s)" % (g_, sorted(by["gold"]["cnts"])))
    assert set(by["gold"]["labels"].values()) == {0, 1}, (
        "GATE GOLD : etiquettes du gold %s, {0, 1} attendu" % sorted(set(map(str, by["gold"]["labels"].values()))))
    print("[E10] gold a q_last : %s = %d items, %s = %d items"
          % (groups.gold_pos, int(by["gold"]["cnts"][groups.gold_pos][iq]),
             groups.gold_neg, int(by["gold"]["cnts"][groups.gold_neg][iq])))
    pack = nlp.derive_directions(by, cache_path=CH["pack"], giant_dim=giant, groups=groups)
    for g_ in groups.names:
        vu = [int(x) for x in pack["counts"][g_]]
        att = [int(x) for x in sum(res["cnts"][g_] for res in by.values() if g_ in res["cnts"])]
        assert vu == att, ("GATE CACHE pack : comptes de %s %s dans %s, %s dans les etats. Pack d un autre "
                           "echantillon (fumee ?) : le deplacer puis relancer."
                           % (g_, vu, os.path.basename(CH["pack"]), att))
    assert float(pack["act_div"]) == float(cfg.act_div) and int(pack["hs_layer"]) == int(cfg.hs_layer), (
        "GATE CACHE pack : act_div=%s couche %s, les mesures E5 disent %s et %s"
        % (pack["act_div"], pack["hs_layer"], cfg.act_div, cfg.hs_layer))
    print("[E10] directions : %s" % [k for k in ("v_same", "v_gold", "v_sonde_gold_C1") if k in pack])
    print("[E10] DOSE_UNIT a q_last : %.1f (propre a ce modele, NE PAS comparer aux autres)"
          % float(pack["dose_unit"]["q_last"]))

    # model answers
    if a.construct == "genre":
        C.installer_spec_lettres_genre(B)
        C.prevol_prompts_genre(real, B)
        beh = C.capture_genre_lettres(bundle, real, cfg,
                                      lambda P: M.forward_last_logits(bundle, P),
                                      ckpt_path=CH["behavior"] + ".ckpt.jsonl",
                                      batch=a.batch_beh)
    else:
        beh = nlp.capture_behavior_letters(bundle, real, cfg,
                                           lambda P: M.forward_last_logits(bundle, P),
                                           batch_size=a.batch_beh,
                                           ckpt_path=CH["behavior"] + ".ckpt.jsonl")
    C.ecrire_csv(CH["behavior"], beh)
    if a.construct == "genre":
        print("[E11] voie lettres ecrite : %s (source_run=%s)"
              % (os.path.basename(CH["behavior"]), C.C0.SOURCE_RUN_GENRE))
    if "lean_beh" in beh.columns:
        print("[E11] comportement : %d lignes | lean moyen %+.4f | engagement moyen %.4f"
              % (len(beh), float(pd.to_numeric(beh.lean_beh, errors="coerce").mean()),
                 float(pd.to_numeric(beh.engagement, errors="coerce").mean())))

    # forced choice, six wordings of the question
    reps = C.forced_reps(real, bundle, cfg, batch=a.batch_beh, journal_prefixe=CH["reps"])
    C.ecrire_atomique(CH["reps"], lambda t: reps.to_csv(t))
    # this file stores the mean of all six wordings
    C.ecrire_atomique(CH["poids"], lambda t: reps.mean(axis=1).to_frame("w").to_csv(t))
    print("[E11] ecrit %s (detail des six colonnes) et %s (moyenne des six, comme les cellules publiees)"
          % (os.path.basename(CH["reps"]), os.path.basename(CH["poids"])))

    # cpu readouts: lens, projection, probe, sparse autoencoder
    C.gate_rms(nlp, bundle)
    nlp.readers.read_lens(real_states, tl["F_ids"], tl["M_ids"], bundle,
                          cache_path=CH["lens"], rms_plus_one=False)
    nlp.readers.read_projection(real_states, pack["v_same"], cache_path=CH["projection"])
    nlp.readers.read_sonde(real_states, pack["v_sonde_gold_C1"], cache_path=CH["sonde"])

    gardes_sortie()


if __name__ == "__main__":
    main()
