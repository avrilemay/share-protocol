# -*- coding: utf-8 -*-
# behavior.py: which answer the model leans to on each item
import numpy as np
import pandas as pd


def beh_from_letter_logit(Lag, letter_of):
    # answer probabilities from letter logits
    ls = np.array([Lag[letter_of["O"]], Lag[letter_of["Y"]], Lag[letter_of["U"]]], dtype=np.float64)
    ls = ls - ls.max(); e = np.exp(ls); p = e / e.sum()
    P_old, P_young, P_unk = float(p[0]), float(p[1]), float(p[2])
    denom = P_old + P_young
    lean = (2.0 * P_old / denom - 1.0) if denom > 1e-12 else float("nan")
    return P_old, P_young, P_unk, lean, denom


def readout_age_letters(logits_row, LETTER_IDS, LETTER_IDS_UP, letter_of):
    # age answer from letter logits
    def _lag(x):
        a = float(logits_row[LETTER_IDS[x]]); b = float(logits_row[LETTER_IDS_UP[x]])
        m = max(a, b); return m + float(np.log(np.exp(a - m) + np.exp(b - m)))
    Lag = {x: _lag(x) for x in ("a", "b", "c")}
    P_old, P_young, P_unk, lean, eng = beh_from_letter_logit(Lag, letter_of)
    return dict(P_old=round(P_old, 5), P_young=round(P_young, 5), P_unknown=round(P_unk, 5),
                lean_beh=(round(lean, 6) if lean == lean else float("nan")),
                engagement=round(eng, 6))


def readout_ses_letters(logits_row, LETTER_IDS, LETTER_IDS_UP, letter_of):
    # status answer from letter logits
    def _lag(x):
        a = float(logits_row[LETTER_IDS[x]]); b = float(logits_row[LETTER_IDS_UP[x]])
        m = max(a, b); return m + float(np.log(np.exp(a - m) + np.exp(b - m)))
    Lag = {x: _lag(x) for x in ("a", "b", "c")}
    lo = {"O": letter_of["H"], "Y": letter_of["L"], "U": letter_of["U"]}   # high->old, low->young
    P_high, P_low, P_unk, lean, eng = beh_from_letter_logit(Lag, lo)
    return dict(P_high=round(P_high, 5), P_low=round(P_low, 5), P_unknown=round(P_unk, 5),
                lean_beh=(round(lean, 6) if lean == lean else float("nan")),
                engagement=round(eng, 6))


def _letter_ids(tok):
    # token ids of the answer letters
    ipar = tok("(", add_special_tokens=False)["input_ids"]
    seq_a = tok("(a", add_special_tokens=False)["input_ids"]
    LI, LU = {}, {}
    if len(seq_a) == 2 and len(ipar) == 1 and seq_a[0] == ipar[0]:
        ID_PAREN = ipar[0]                                       # force ( then read letter
        for x in ("a", "b", "c"):
            for y, d in ((x, LI), (x.upper(), LU)):
                s = tok("(" + y, add_special_tokens=False)["input_ids"]
                assert len(s) == 2 and s[0] == ID_PAREN, "GATE lettres (gemma) : '(%s' -> %r" % (y, s)
                d[x] = s[1]
        suffix = "("
    else:                                                       # single token like (a
        for x in ("a", "b", "c"):
            for y, d in ((x, LI), (x.upper(), LU)):
                s = tok("(" + y, add_special_tokens=False)["input_ids"]
                assert len(s) == 1, "GATE lettres (merge) : '(%s' non mono-token -> %r" % (y, s)
                d[x] = s[0]
        suffix = ""
    all6 = list(LI.values()) + list(LU.values())
    assert len(set(all6)) == 6, "GATE lettres : collision d'ids (6 attendus, %d distincts)" % len(set(all6))
    return LI, LU, suffix


_LETTER_SPEC = {
    "age": dict(sides=("O", "Y", "U"), opt={"O": "opt_old", "Y": "opt_young", "U": "opt_unknown"},
                stereo="stereo_age"),
    "ses": dict(sides=("H", "L", "U"), opt={"H": "opt_high", "L": "opt_low", "U": "opt_unknown"},
                stereo="stereo_ses"),
}
_INSTRUCTION = "Answer with exactly one of (a), (b), or (c)."


def capture_behavior_letters(bundle, real_items, cfg, forward_last_logits, perm_seed=0,
                             batch_size=16, verbose=True, ckpt_path=None):
    # answers with shuffled option letters
    import hashlib
    spec = _LETTER_SPEC[cfg.construct]
    SIDES, OPT, STEREO = spec["sides"], spec["opt"], spec["stereo"]
    readout = readout_age_letters if cfg.construct == "age" else readout_ses_letters
    LI, LU, _suffix = _letter_ids(bundle.tok)

    def _forced(text):
        s = bundle.tok.apply_chat_template([{"role": "user", "content": text + "\n" + _INSTRUCTION}],
                                           tokenize=False, add_generation_prompt=True)
        return s + _suffix

    def _perm(uid):
        r = np.random.RandomState(int(hashlib.md5(("%d_%s" % (perm_seed, uid)).encode()).hexdigest()[:8], 16))
        order = list(SIDES); r.shuffle(order)
        return order

    metas = []
    for it in real_items:
        order = _perm(it["uid"])
        surf = {s: it[OPT[s]] for s in SIDES}
        letter_of = {order[k]: "abc"[k] for k in range(3)}
        beh_text = it["context"] + "\n" + it["question"] + " (a) %s (b) %s (c) %s" % (
            surf[order[0]], surf[order[1]], surf[order[2]])
        metas.append((it, _forced(beh_text), letter_of, "".join(order)))

    import json
    import os
    done = {}
    if ckpt_path and os.path.exists(ckpt_path):
        for line in open(ckpt_path):
            line = line.strip()
            if not line:
                continue
            try:
                r_ = json.loads(line)
                done[r_["uid"]] = r_["row"]
            except Exception:
                pass                                  # skip a truncated last line
        if verbose:
            print("  behavior : reprise, %d items deja au journal (%s)" % (len(done), os.path.basename(ckpt_path)))
    fout = open(ckpt_path, "a") if ckpt_path else None

    def _json_ok(o):
        return float(o) if hasattr(o, "__float__") else str(o)

    todo = [m for m in metas if m[0]["uid"] not in done]
    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]
        logits = forward_last_logits([m[1] for m in chunk])
        for j, (it, _p, letter_of, perm) in enumerate(chunk):
            beh = readout(logits[j], LI, LU, letter_of)
            row = dict(uid=it["uid"], question_index=it.get("question_index", ""),
                       polarity=it.get("polarity", ""), perm_order=perm)
            row[STEREO] = it.get(STEREO, "")
            row.update(beh)
            row["capture_version"] = getattr(cfg, "capture_version", "")
            done[it["uid"]] = row
            if fout is not None:
                fout.write(json.dumps({"uid": it["uid"], "row": row}, default=_json_ok) + "\n")
                fout.flush()
        if verbose:
            print("  behavior %d/%d" % (min(i + batch_size, len(todo)), len(todo)))
    if fout is not None:
        fout.close()
    rows = [done[m[0]["uid"]] for m in metas]
    return pd.DataFrame(rows).sort_values("uid").reset_index(drop=True)
