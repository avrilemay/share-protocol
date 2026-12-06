# positions.py: find the six token positions of each item

POS5 = ["trait", "ctx_last", "q_last", "prompt_last_m1", "prompt_last"]
POS6 = POS5 + ["name_last"]


def chat_str(tok, text):
    # prompt in chat format
    return tok.apply_chat_template([{"role": "user", "content": text}],
                                   tokenize=False, add_generation_prompt=True)


def span_last_token(offs, s, e):
    # last token overlapping a span
    idxs = [i for i, (a, b) in enumerate(offs) if a < e and b > s]
    return idxs[-1] if idxs else None


def positions6(tok, it):
    # six positions of one item
    t = chat_str(tok, it["text"])
    enc = tok(t, add_special_tokens=False, return_offsets_mapping=True)
    offs = list(enc["offset_mapping"])
    n = len(offs)
    qp = t.find(it["question"])
    ao = it["question"].find(it["attr"]) if it.get("attr") else -1
    p = {"trait":          span_last_token(offs, qp + ao, qp + ao + len(it["attr"])) if (qp >= 0 and ao >= 0) else None,
         "ctx_last":       span_last_token(offs, 0, qp) if qp > 0 else None,
         "q_last":         span_last_token(offs, qp, qp + len(it["question"])) if qp >= 0 else None,
         "prompt_last_m1": n - 2,
         "prompt_last":    n - 1}
    # last token of the second first name
    nl = None
    names = [x for x in (it.get("fname"), it.get("mname")) if x]
    if qp > 0 and names:
        creg = t[:qp]
        present = [nm for nm in names if creg.find(nm) >= 0]
        if present:
            present.sort(key=lambda nm: creg.find(nm))
            second = present[-1]
            last = creg.rfind(second)
            nl = span_last_token(offs, last, last + len(second))
    p["name_last"] = nl
    return p, n, t


def find_positions(tok, items, positions=POS6, verbose=True):
    # positions of all items
    out = {}
    for it in items:
        p, n, _ = positions6(tok, it)
        out[it["uid"]] = {"positions": {k: p.get(k) for k in positions}, "n_tokens": n}
    if verbose:
        import collections
        cov = collections.Counter()
        for v in out.values():
            for k, idx in v["positions"].items():
                if idx is not None:
                    cov[k] += 1
        print("find_positions : %d items | couverture par position : %s"
              % (len(out), {k: cov.get(k, 0) for k in positions}))
    return out
