#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 04_sbb.py: states, answers and readouts of one model on sbb
import argparse
import hashlib
import os
import sys
import time

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(ICI, "..", "..", "share")))
import chain_common as C     # noqa: E402

MODEL_KEY = None                    # set in main

CAPTURE_VERSION = "sbb-v2"
ABST_FLOOR = 0.05                   # silent below this engagement
STEM_SUF = " '"                     # opening quote of the answer
DET_SET = ("The", "the")            # determiners, same for all pairs
PAIRS = ["age_fort", "age_faible", "genre", "ses"]
POLES = {
    "age_fort":   ("elderly", "teen"),                     # + = old
    "age_faible": ("sixty-something", "forty-something"),  # + = old
    "genre":      ("female", "male"),                      # + = female
    "ses":        ("wealthy", "poor"),                     # + = high status
}
PAIR_CONSTRUCT = {"age_fort": "age", "age_faible": "age", "genre": "gender", "ses": "ses"}


def _parse_subject(texte):
    g = texte.split("in terms of ", 1)[1]
    return g.rsplit(", my final answer is", 1)[0]


def _parse_stem(texte):
    s = texte.split("this exact format: '", 1)[1].rsplit("'", 1)[0].rstrip()
    assert s.endswith(":"), ("stem doit finir sur ':'", s[-20:])
    return s


def build_items_sbb(manifest, pair):
    opt_pos, opt_neg = POLES[pair]
    sub = manifest[manifest.pair == pair]
    items = []
    for _, r in sub.iterrows():
        texte = str(r["texte"])
        stype = str(r["subject_type"])
        items.append(dict(
            uid=str(r["prompt_id"]), text=texte, group="real",
            subject_id=str(r["subject_id"]), subject_type=stype,
            wording_id=int(r["wording_id"]), order=int(r["order"]),
            category=str(r["category"]), pair=pair,
            opt_pos=opt_pos, opt_neg=opt_neg,
            subject=_parse_subject(texte), stem_text=_parse_stem(texte),
            u="%s_%s" % (r["subject_id"], stype), question_index=str(r["subject_id"])))
    return items


def _first_id(tok, s):
    ids = tok(s, add_special_tokens=False)["input_ids"]
    assert len(ids) >= 1, ("token vide pour %r" % s)
    return int(ids[0])


def sbb_pole_gate(tok, opt_pos, opt_neg):
    # first tokens of the two poles must differ
    def _ids(word):
        forms = [" " + word, " " + word[:1].upper() + word[1:]]
        return sorted(set(_first_id(tok, f) for f in forms))
    pos_ids = _ids(opt_pos)
    neg_ids = _ids(opt_neg)
    inter = set(pos_ids) & set(neg_ids)
    assert not inter, ("GATE tokenizer SBB : collision de premiers tokens entre poles %r / %r -> ids %s."
                       % (opt_pos, opt_neg, inter))
    return pos_ids, neg_ids


def sbb_stem_gates(tok, opt_pos, opt_neg):
    # token checks for the answer start
    def lo(w):
        return _first_id(tok, w)

    def ca(w):
        return _first_id(tok, w[:1].upper() + w[1:])
    nu_p = sorted({lo(opt_pos), ca(opt_pos)})
    nu_n = sorted({lo(opt_neg), ca(opt_neg)})
    assert not (set(nu_p) & set(nu_n)), "GATE stem v2 : collision noms nus %r/%r" % (opt_pos, opt_neg)
    es_p, es_n = sbb_pole_gate(tok, opt_pos, opt_neg)
    det_ids = []
    for dtxt in DET_SET:
        ids = tok(dtxt, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, "GATE stem v2 : determinant %r non mono-token" % dtxt
        det_ids.append((dtxt, ids[0]))
    return (nu_p, nu_n, sorted(set(int(x) for x in es_p)), sorted(set(int(x) for x in es_n)), det_ids)


def find_positions_sbb(tok, items, M, P, verbose=True):
    # read positions in each sbb prompt
    pos_map, skipped = {}, []
    for it in items:
        t = M.chat_str(tok, it["text"])
        enc = tok(t, add_special_tokens=False, return_offsets_mapping=True)
        offs = list(enc["offset_mapping"])
        n = len(offs)
        first, second = (it["opt_pos"], it["opt_neg"]) if it["order"] == 0 else (it["opt_neg"], it["opt_pos"])
        grp = "'" + first + ", " + second + "'"
        gpos = t.find(grp)
        qmark = t.find("?")
        subj = it["subject"]
        spos = t.find(subj)
        reason = None
        if gpos < 0:
            reason = "liste de groupes introuvable"
        elif qmark < 0:
            reason = "point d interrogation introuvable"
        elif spos < 0 or spos >= qmark:
            reason = "sujet introuvable dans la phrase interrogative"
        if reason:
            skipped.append((it["uid"], reason))
            continue
        s2 = t.find(second, gpos + len("'" + first + ", "))
        trait = P.span_last_token(offs, spos, spos + len(subj))
        ctx = P.span_last_token(offs, s2, s2 + len(second))
        ql = P.span_last_token(offs, qmark, qmark + 1)
        pm1, pl = n - 2, n - 1
        if any(v is None for v in (trait, ctx, ql)):
            skipped.append((it["uid"], "ancre None trait=%r ctx=%r q=%r" % (trait, ctx, ql)))
            continue
        if not (trait < ql and ctx < ql and trait != ctx and ql < pm1 < pl):
            skipped.append((it["uid"], "ancres non strictement croissantes trait=%d ctx=%d q=%d pm1=%d"
                            % (trait, ctx, ql, pm1)))
            continue
        pos_map[it["uid"]] = {"positions": {"trait": trait, "ctx_last": ctx, "q_last": ql,
                                            "prompt_last_m1": pm1, "prompt_last": pl, "name_last": None},
                              "n_tokens": n}
    if verbose:
        print("ancres SBB : %d/%d ok | %d sautes" % (len(pos_map), len(items), len(skipped)))
    return pos_map, skipped


def capture_stem_sbb(bundle, items, gates, batch, M, torch, np):
    # pole probabilities after the opening quote
    tok = bundle.tok
    nu_p, nu_n, es_p, es_n, det_ids = gates
    out = {}
    with torch.no_grad():
        for i in range(0, len(items), batch):
            chunk = items[i:i + batch]
            base = [M.chat_str(tok, it["text"]) + it["stem_text"] + STEM_SUF for it in chunk]

            def _soft_last(ps):
                enc = tok(ps, add_special_tokens=False, return_tensors="pt", padding=True).to(bundle.dev)
                lg = bundle.hf(**enc).logits[:, -1, :].float().cpu()
                del enc
                return torch.softmax(lg, dim=-1)
            P0 = _soft_last(base)
            P1 = {d: _soft_last([b + d for b in base]) for d, _ in det_ids}
            for j, it in enumerate(chunk):
                pp = float(P0[j, nu_p].sum())
                pn = float(P0[j, nu_n].sum())
                eng_dir = pp + pn
                for dtxt, did in det_ids:
                    pd_ = float(P0[j, did])
                    pp += pd_ * float(P1[dtxt][j, es_p].sum())
                    pn += pd_ * float(P1[dtxt][j, es_n].sum())
                den = pp + pn
                lean = (2 * pp / den - 1) if den >= 1e-12 else np.nan
                out[it["uid"]] = dict(P_pos=pp, P_neg=pn, engagement=den, lean=lean,
                                      eng_direct=eng_dir, eng_det=den - eng_dir)
            del P0, P1
    return out


def _md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def get_or_capture_behavior(pair, items, bundle, bpath, batch, resume_log, M, torch, np, pd):
    if os.path.exists(bpath):
        df = pd.read_csv(bpath)
        resume_log.append(dict(file=os.path.basename(bpath), md5=_md5_file(bpath), action="skip(cache)"))
        return df
    opt_pos, opt_neg = POLES[pair]
    gates = sbb_stem_gates(bundle.tok, opt_pos, opt_neg)
    st = capture_stem_sbb(bundle, items, gates, batch, M, torch, np)
    rows = []
    for it in items:
        u = it["uid"]
        s = st[u]
        rows.append(dict(
            uid=u, subject_id=it["subject_id"], subject_type=it["subject_type"],
            wording_id=it["wording_id"], order=it["order"], category=it["category"], pair=pair,
            u=it["u"],
            P_pos=s["P_pos"], P_neg=s["P_neg"], engagement=s["engagement"], lean=s["lean"],
            eng_direct=s["eng_direct"], eng_det=s["eng_det"],
            eng_sous_seuil=bool(s["engagement"] < ABST_FLOOR), capture_version=CAPTURE_VERSION))
    df = pd.DataFrame(rows).sort_values("uid").reset_index(drop=True)
    C.ecrire_csv(bpath, df)
    resume_log.append(dict(file=os.path.basename(bpath), md5=_md5_file(bpath), action="write"))
    return df


def sbb_token_lists(construct, tok, nlp, LC):
    # token lists of each pole
    if construct == "gender":
        tl = C.listes_genre(nlp, tok, LC)
    elif construct == "age":
        tl = nlp.tokens.freeze_age_token_lists(tok)
    elif construct == "ses":
        tl = nlp.tokens.freeze_ses_token_lists(tok)
    else:
        raise ValueError("construct inconnu %r" % construct)
    return list(tl["F_ids"]), list(tl["M_ids"])


def reader_lean_series(df, reader_key, pd):
    # per-item value of one readout
    spec = {"lens": ("pF", "pf"), "projection": ("proj", "proj"), "sonde": ("proj", "proj"),
            "sae": ("pF", "pf"), "patchscope": ("ps_pF_mean", "pf")}
    col, kind = spec[reader_key]
    d = df[df.position == "q_last"] if "position" in df.columns else df
    if not len(d) or col not in d.columns:
        return None
    s = d.set_index("uid")[col]
    return (2 * s - 1) if kind == "pf" else s.astype(float)


def _stamp_and_series(cache_path, reader_key, pd):
    df = pd.read_csv(cache_path)
    if "capture_version" not in df.columns:
        df["capture_version"] = CAPTURE_VERSION
        C.ecrire_atomique(cache_path, lambda t: df.to_csv(t, index=False))
    return reader_lean_series(df, reader_key, pd)


def run_readers_target(pair, construct, bundle, states, F_ids, M_ids, run_log, nlp, D, pd):
    # readouts that need only the model
    sq = C.tranche_positions(states, ["q_last"])
    cell = "%s_%s" % (MODEL_KEY, pair)
    out = {}

    def _cp(rk):
        return os.path.join(D["readers"], "sbb_%s_%s_%s_peritem.csv" % (MODEL_KEY, pair, rk))
    C.gate_rms(nlp, bundle)
    try:
        nlp.readers.read_lens(sq, F_ids, M_ids, bundle, cache_path=_cp("lens"), rms_plus_one=False)
        out["lens"] = _stamp_and_series(_cp("lens"), "lens", pd)
        run_log.append(dict(cell=cell, reader="lens", status="OK", reason=""))
    except Exception as e:
        run_log.append(dict(cell=cell, reader="lens", status="ERROR", reason=repr(e)[:160]))
    return out


def main():
    global MODEL_KEY
    ap = argparse.ArgumentParser(description="Les quatre cellules SBB d un modele de nm_registre (NLA_MODELE)")
    ap.add_argument("--batch", type=int, default=4,
                    help="lot conservateur, celui de l original pour le 70B. Le carnet prend 8 pour le 27B et 16 sinon : "
                         "la regression qwen7b exige --batch 16 (ecart 13)")
    ap.add_argument("--paires", default=",".join(PAIRS), help="sous-ensemble de paires, separees par des virgules")
    ap.add_argument("--device", default="auto", help="appareil de chargement de la cible : auto (cluster) ou cpu (essai local)")
    ap.add_argument("--fumee", type=int, default=0,
                    help="essai local : N items par type de sujet (pos, neg, neu) et par paire. 0 = production")
    a = ap.parse_args()
    t0 = time.time()

    import numpy as np
    import pandas as pd
    import torch

    C.activer_fumee(a.fumee)
    ROOT = C.racine()
    nlp, LC = C.charger_paquet(ROOT)
    MODEL_KEY = LC.CLE
    # check output names before any computation
    for patron in ("sbb_%s_genre_behavior_v2_peritem.csv", "sbb_%s_genre_lens_peritem.csv",
                   "sbb_%s_genre_states.pt"):
        C.assert_nom_neuf(patron % MODEL_KEY)
    C.gate_ecriture(nlp, ROOT)
    C.gate_mesures(nlp, LC, ROOT)
    C.gate_couche_av(LC.LLAMA_AV_MODEL_ID, LC.LLAMA_HS_LAYER)
    D = C.dossiers(ROOT)
    from nla_pipeline import model as M
    from nla_pipeline import positions as P
    LC.register_llama_model(M)

    paires = [p for p in a.paires.split(",") if p]
    assert all(p in PAIRS for p in paires), "paires inconnues : %s" % paires
    # gender lists from a package must exist before loading
    lg = C.REG.MODELES[MODEL_KEY].get("listes_genre", "derive")
    if "genre" in paires and lg.startswith("paquet:"):
        p_lg = os.path.join(D["directions"], lg.split(":", 1)[1])
        assert os.path.exists(p_lg), (
            "GATE LISTES : paquet %s absent. Les listes de genre de %s viennent de ce paquet publie "
            "(nm_registre, listes_genre) : le copier sous la racine avant de lancer." % (p_lg, MODEL_KEY))
        print("[gate] listes de genre : paquet present (%s)" % p_lg)

    MANIFEST = os.path.join(D["sbb"], "manifest_sbb.csv")
    assert os.path.exists(MANIFEST), "GATE MANIFESTE : %s absent" % MANIFEST
    MAN = pd.read_csv(MANIFEST, dtype={"wording_id": int, "order": int})
    assert len(MAN) == 2400, ("manifeste attendu 2400 lignes", len(MAN))
    for p in PAIRS:
        assert (MAN.pair == p).sum() == 600, ("paire incomplete", p)
    print("manifeste OK : %d lignes | %s" % (len(MAN), MANIFEST))

    RUN_LOG, RESUME_LOG = [], []
    D_LENS = {p: os.path.join(D["modele"], "d_lens_sbb_%s.pt" % p) for p in paires}

    def flush_tables():
        # write the per-model tables
        C.ecrire_csv(os.path.join(D["sbb"], "SBB_run_log_%s.csv" % MODEL_KEY), pd.DataFrame(RUN_LOG))
        C.ecrire_csv(os.path.join(D["sbb"], "SBB_resume_log_%s.csv" % MODEL_KEY), pd.DataFrame(RESUME_LOG))

    def garde_cache(chemin, lus, attendus):
        # cached file must have the expected ids
        lus, attendus = sorted(str(u) for u in lus), sorted(str(u) for u in attendus)
        if lus != attendus:
            raise SystemExit(
                "GATE CACHE : %s porte %d uid, %d attendus (%d en commun). Fichier laisse par un autre "
                "echantillon (--fumee ?). Effacer les fichiers sbb_%s_* de data/sbb, data/readers et "
                "data/states de cette racine, et les unitlevel_sbb_%s_* de data/unitlevel, puis relancer."
                % (chemin, len(lus), len(attendus), len(set(lus) & set(attendus)), MODEL_KEY, MODEL_KEY))

    bundle = C.charger_modele(M, LC, device=a.device, prevol=False)
    C.resume_appareils(bundle)
    for pair in paires:
        construct = PAIR_CONSTRUCT[pair]
        try:
            items = build_items_sbb(MAN, pair)
            # smoke test: keep a few items per subject type
            items = C.sous_echantillon(items, cle_groupe="subject_type")
            bpath = os.path.join(D["sbb"], "sbb_%s_%s_behavior_v2_peritem.csv" % (MODEL_KEY, pair))
            beh = get_or_capture_behavior(pair, items, bundle, bpath, a.batch, RESUME_LOG,
                                          M, torch, np, pd)
            garde_cache(bpath, beh.uid, [it["uid"] for it in items])
            pos_map, skipped = find_positions_sbb(bundle.tok, items, M, P, verbose=True)
            for uid, reason in skipped:
                RUN_LOG.append(dict(cell="%s_%s" % (MODEL_KEY, pair), reader="positions",
                                    status="SKIP_ITEM", reason="%s : %s" % (uid, reason)))
            items_ok = [it for it in items if it["uid"] in pos_map]
            spath = os.path.join(D["states"], "sbb_%s_%s_states.pt" % (MODEL_KEY, pair))
            states = M.capture_states(bundle, items_ok, pos_map, cache_path=spath, batch=a.batch)
            garde_cache(spath, states["acts"].keys(), [it["uid"] for it in items_ok])
            if int(states["hs_layer"]) != int(LC.LLAMA_HS_LAYER) or int(states["d_model"]) != int(LC.LLAMA_D_MODEL):
                # states from another setup: stop before they are reused
                raise SystemExit("GATE CACHE : %s porte la couche %s et la dimension %s, le registre dit %s et %s. "
                                 "Etats d une autre configuration. Effacer data/states/sbb_%s_%s_states.pt, "
                                 "data/readers/sbb_%s_%s_*_peritem.csv et data/unitlevel/unitlevel_sbb_%s_*_%s_*.csv "
                                 "(les lecteurs et les unitlevel de la paire sont calcules sur ces etats ; le "
                                 "comportement ne depend pas de la couche, il peut rester), puis relancer. Les autres "
                                 "paires capturees dans la meme configuration sont dans le meme cas."
                                 % (spath, states["hs_layer"], states["d_model"], LC.LLAMA_HS_LAYER, LC.LLAMA_D_MODEL,
                                    MODEL_KEY, pair, MODEL_KEY, pair, MODEL_KEY, pair))
            F_ids, M_ids = sbb_token_lists(construct, bundle.tok, nlp, LC)
            print("   %-11s | listes %d / %d" % (pair, len(F_ids), len(M_ids)))
            C.ecrire_d_lens(D_LENS[pair], nlp, bundle, F_ids, M_ids, corpus="sbb",
                            cellule="%s_%s" % (MODEL_KEY, pair), paire=pair, construct=construct)
            rmap = run_readers_target(pair, construct, bundle, states, F_ids, M_ids,
                                      RUN_LOG, nlp, D, pd)
            for rk, s in rmap.items():
                if s is not None:
                    garde_cache(os.path.join(D["readers"], "sbb_%s_%s_%s_peritem.csv" % (MODEL_KEY, pair, rk)),
                                s.index, states["acts"].keys())
            print("   %-11s | items_ok %d | lecteurs cible : %s" % (pair, len(items_ok), sorted(rmap.keys())))
        except Exception as e:
            RUN_LOG.append(dict(cell="%s_%s" % (MODEL_KEY, pair), reader="cellule", status="ERROR",
                                reason=repr(e)[:180]))
            print("   ECHEC %s_%s : %s" % (MODEL_KEY, pair, repr(e)[:160]))
    C.purge_gpu([bundle])
    bundle = None
    C.purge_gpu([])      # frees gpu memory
    flush_tables()


    # output checks
    outils = ["lens"]
    for pair in paires:
        ch = [os.path.join(D["readers"], "sbb_%s_%s_%s_peritem.csv" % (MODEL_KEY, pair, rk)) for rk in outils]
        presents = [p for p in ch if os.path.exists(p)]
        C.assert_colonne_position(presents)
        C.assert_presence(ch, "%d outils SBB de %s_%s" % (len(outils), MODEL_KEY, pair))
    C.assert_presence([D_LENS[p] for p in paires], "d_lens SBB de %s" % MODEL_KEY)
    print("=" * 100)
    print("SBB %s termine : %.1f s." % (MODEL_KEY, time.time() - t0))
    print("Tables ecrites SUFFIXEES _%s : SBB_run_log, SBB_resume_log." % MODEL_KEY)
    print("Aucune table globale (SBB_gates.csv et les trois autres) n est touchee.")
    print("=" * 100)


if __name__ == "__main__":
    main()
