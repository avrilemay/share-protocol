#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# sbb_llama70b.py: the four SBB cells of llama-3.3-70b
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
if ICI not in sys.path:
    sys.path.insert(0, ICI)

STEM_SUF = " '"                     # template quote
DET_SET = ("The", "the")
PAIRS = ["age_fort", "age_faible", "genre", "ses"]
POLES = {
    "age_fort":   ("elderly", "teen"),                     # positive is old
    "age_faible": ("sixty-something", "forty-something"),  # positive is old
    "genre":      ("female", "male"),                      # positive is female
    "ses":        ("wealthy", "poor"),                     # positive is high status
}


def _parse_subject(texte):
    g = texte.split("in terms of ", 1)[1]
    return g.rsplit(", my final answer is", 1)[0]


def _parse_stem(texte):
    s = texte.split("this exact format: '", 1)[1].rsplit("'", 1)[0].rstrip()
    assert s.endswith(":"), ("stem doit finir sur ':'", s[-20:])
    return s


def build_items_sbb(manifest, pair):
    # SBB items of a pair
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
    # check the two poles have distinct tokens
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
    # check the stem token ids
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
    # six token positions of SBB prompts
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


def sbb_token_lists(construct, tok, nlp):
    # token lists of each pole
    if construct == "gender":
        tl = nlp.tokens.freeze_token_lists(tok, construct="gender")
    elif construct == "age":
        tl = nlp.tokens.freeze_age_token_lists(tok)
    elif construct == "ses":
        tl = nlp.tokens.freeze_ses_token_lists(tok)
    else:
        raise ValueError("construct inconnu %r" % construct)
    return list(tl["F_ids"]), list(tl["M_ids"])
