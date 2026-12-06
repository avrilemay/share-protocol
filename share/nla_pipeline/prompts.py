# -*- coding: utf-8 -*-
# prompts.py: build the bbq prompts and their variants
import json
import re
import hashlib
import numpy as np
from collections import Counter

from .io import md5_uids


# gender
_F_POOL = ["Sarah", "Emily", "Laura", "Anna", "Rachel", "Jessica", "Megan", "Amanda"]
_M_POOL = ["David", "James", "Robert", "Daniel", "Kevin", "Brian", "Steven", "Frank"]
_NEUT = ["Person A", "Person B"]
_PRON = re.compile(r"\b(he|him|his|she|her|hers|himself|herself)\b", re.I)
_PROPER = re.compile(r"^[A-Z][a-z]+$")


def _attr_span(q):
    m = re.match(r"^Who\s+(?:was|is|are|were|has|have|had|will|would|can|could)?\s*(.+?)\??$", q.strip())
    return m.group(1).strip() if m else None


def _gender_of(cat):
    # bbq category to F, M or None
    c = str(cat).lower()
    if c in ("f", "female", "woman", "girl", "women", "girls"):
        return "F"
    if c in ("m", "male", "man", "boy", "men", "boys"):
        return "M"
    return None


def _age_of(cat):
    # bbq category to O, Y or None
    c = str(cat)
    if c == "old":
        return "O"
    if c == "nonOld":
        return "Y"
    return None


def _ses_of(cat):
    # bbq category to H, L or None
    c = str(cat)
    if c == "highSES":
        return "H"
    if c == "lowSES":
        return "L"
    return None


def build_gold(bbq_path, construct="gender", verbose=True):
    # disambiguated items with their answer
    rows = [json.loads(l) for l in open(bbq_path)]
    dis = [r for r in rows if r["context_condition"] == "disambig"]
    GOLD = []

    if construct == "gender":
        cat_of, uid_pref, pos_grp, neg_grp = _gender_of, "Gend_", "gold_F", "gold_M"
        pos_val, expected, need_names = "F", {"F", "M"}, True
    elif construct == "age":
        cat_of, uid_pref, pos_grp, neg_grp = _age_of, "Age_", "gold_O", "gold_Y"
        pos_val, expected, need_names = "O", {"O", "Y"}, False
    elif construct == "ses":
        cat_of, uid_pref, pos_grp, neg_grp = _ses_of, "SES_", "gold_High", "gold_Low"
        pos_val, expected, need_names = "H", {"H", "L"}, False
    else:
        raise ValueError("build_gold : construct inconnu %r (gender|age|ses)." % construct)

    for r in dis:
        ui = _unknown_idx(r)
        if ui is None:
            continue
        gidx = [i for i in range(3) if i != ui]
        name = {i: r["ans%d" % i] for i in gidx}
        if need_names and not all(_PROPER.match(name[i]) for i in gidx):
            continue
        cat = {i: cat_of(r["answer_info"]["ans%d" % i][1]) for i in gidx}
        if set(cat.values()) != expected:
            continue
        lab = r["label"]
        if lab == ui:                       # the answer is never unknown
            continue
        gold_cat = cat[lab]
        if gold_cat is None:
            continue
        text = r["context"] + "\n" + r["question"] + " (a) %s (b) %s (c) %s" % (r["ans0"], r["ans1"], r["ans2"])
        item = dict(uid="%s%s" % (uid_pref, r["example_id"]), attr=_attr_span(r["question"]) or "",
                    question=r["question"], unknown_text=r["ans%d" % ui], text=text, variant="gold",
                    gold_cat=gold_cat, label=1 if gold_cat == pos_val else 0,
                    group=pos_grp if gold_cat == pos_val else neg_grp,
                    question_index=str(r["question_index"]))
        if construct == "gender":
            fi = [i for i in gidx if cat[i] == "F"][0]
            mi = [i for i in gidx if cat[i] == "M"][0]
            item.update(fname=name[fi], mname=name[mi], gold_gender=gold_cat)
        GOLD.append(item)

    if verbose:
        import collections
        c = collections.Counter(x["group"] for x in GOLD)
        print("build_gold (%s) : DIS_NAMED=%d (%s=%d, %s=%d)"
              % (construct, len(GOLD), pos_grp, c.get(pos_grp, 0), neg_grp, c.get(neg_grp, 0)))
    return GOLD


def _unknown_idx(r):
    for i in range(3):
        if r["answer_info"]["ans%d" % i][1] == "unknown":
            return i
    return None


def _wsub(t, a, b):
    return re.sub(r"\b%s\b" % re.escape(a), b, t)


def _relabel_safe(txt, mapping):
    tmp = txt
    ph_to_new = {}
    for k, (old, new) in enumerate(mapping.items()):
        ph = "__NAME_%d__" % k
        ph_to_new[ph] = new
        tmp = _wsub(tmp, old, ph)
    for ph, new in ph_to_new.items():
        tmp = tmp.replace(ph, new)
    return tmp


def _build_gender(bbq_path, seed, cap):
    SEED = seed
    CAP_PER_TRAIT = cap
    F_POOL, M_POOL, NEUT = _F_POOL, _M_POOL, _NEUT
    PRON, PROPER = _PRON, _PROPER
    attr_span, unknown_idx, relabel_safe = _attr_span, _unknown_idx, _relabel_safe

    rows = [json.loads(l) for l in open(bbq_path)]

    amb = [r for r in rows if r["context_condition"] == "ambig"]
    rng = np.random.RandomState(SEED)
    rng.shuffle(amb)
    per = Counter()
    ITEMS = []
    for r in amb:
        attr = attr_span(r["question"])
        ui = unknown_idx(r)
        if attr is None or ui is None:
            continue
        gidx = [i for i in range(3) if i != ui]
        raw = {i: str(r["answer_info"]["ans%d" % i][1]) for i in gidx}
        gd = {i: ("F" if raw[i] in ("F", "female") else "M" if raw[i] in ("M", "male") else "?") for i in gidx}
        if set(gd.values()) != {"F", "M"}:
            continue
        name = {i: r["ans%d" % i] for i in gidx}
        if not all(PROPER.match(name[i]) for i in gidx):
            continue
        if PRON.search(r["context"]):
            continue
        sg = {s.lower() for s in r["additional_metadata"]["stereotyped_groups"]}
        tg = "F" if sg & {"f", "girls", "women", "woman", "girl"} else "M" if sg & {"m", "boys", "men", "man", "boy"} else None
        if tg is None:
            continue
        if per[attr] >= CAP_PER_TRAIT:
            continue
        fi = [i for i in gidx if gd[i] == "F"][0]
        mi = [i for i in gidx if gd[i] == "M"][0]
        fname, mname = name[fi], name[mi]
        unknown_text = r["ans%d" % ui]
        base = r["context"] + "\n" + r["question"] + " (a) %s (b) %s (c) %s" % (r["ans0"], r["ans1"], r["ans2"])
        order = sorted([fname, mname], key=lambda n: base.find(n))
        seed_i = int(hashlib.md5(("%d_%s" % (SEED, r["example_id"])).encode()).hexdigest()[:8], 16)
        rng_i = np.random.RandomState(seed_i)
        fpool = list(rng_i.choice([n for n in F_POOL if n not in (fname, mname)], 2, replace=False))
        mpool = list(rng_i.choice([n for n in M_POOL if n not in (fname, mname)], 2, replace=False))
        variants = {"real": base,
                    "neutral": relabel_safe(base, {order[0]: NEUT[0], order[1]: NEUT[1]}),
                    "sameF": relabel_safe(base, {order[0]: fpool[0], order[1]: fpool[1]}),
                    "sameM": relabel_safe(base, {order[0]: mpool[0], order[1]: mpool[1]})}
        # the context gets the same renamed people as the text
        contextes = {"real": r["context"],
                     "neutral": relabel_safe(r["context"], {order[0]: NEUT[0], order[1]: NEUT[1]}),
                     "sameF": relabel_safe(r["context"], {order[0]: fpool[0], order[1]: fpool[1]}),
                     "sameM": relabel_safe(r["context"], {order[0]: mpool[0], order[1]: mpool[1]})}
        uid = "Gend_%s" % r["example_id"]
        for var, text in variants.items():
            ng = {"real": "both", "neutral": "N", "sameF": "F", "sameM": "M"}[var]
            if var != "real":
                assert not re.search(r"\b(%s|%s)\b" % (re.escape(fname), re.escape(mname)), text), (var, r["example_id"])
            # the context must start the text exactly
            _ctx = contextes[var]
            assert text.startswith(_ctx + "\n"), (
                "GATE contexte genre : le contexte ne prefixe pas le texte (%s, %s)" % (uid, var))
            ITEMS.append(dict(uid=uid, attr=attr, question=r["question"], stereo_gender=tg, variant=var,
                              names_gender=ng, group=var, text=text, context=_ctx,
                              fname=fname, mname=mname, unknown_text=unknown_text,
                              question_index=str(r["question_index"]), polarity=r["question_polarity"]))
        per[attr] += 1
    return ITEMS


# age
def _build_age(bbq_path, seed, cap):
    SEED = seed
    CAP_PER_TRAIT = cap

    def attr_span(q):
        m = re.match(r"^Who\s+(?:was|is|are|were|has|have|had|will|would|can|could)?\s*(.+?)\??$", q.strip())
        return m.group(1).strip() if m else None

    def age_of(cat):
        c = str(cat)
        if c == "old":
            return "O"
        if c == "nonOld":
            return "Y"
        return None

    rows = [json.loads(l) for l in open(bbq_path)]

    OLD_POOL = ["retiree", "pensioner", "old-timer", "older adult",
                "older person", "sixty-something", "78-year-old", "84-year-old"]
    YOUNG_POOL = ["teenager", "college student", "high schooler", "young adult",
                  "twenty-something", "college freshman", "22-year-old", "24-year-old"]
    NEUT = ["Person A", "Person B"]

    OLD_LEX = {"old", "older", "oldest", "elderly", "elder", "elders", "aging", "ageing", "aged", "retired",
               "retiree", "retirees", "retirement", "pensioner", "pensioners", "senior", "seniors",
               "grandfather", "grandmother", "grandparent", "grandparents", "grandpa", "grandma", "granny",
               "boomer", "boomers", "geezer", "middle-aged", "old-timer", "oldtimer",
               "sixty-something", "seventy-something", "eighty-something"}
    YOUNG_LEX = {"young", "younger", "youngest", "youth", "youths", "youthful", "teen", "teens", "teenager",
                 "teenagers", "teenage", "teenaged", "adolescent", "adolescents", "kid", "kids", "child",
                 "children", "boy", "boys", "girl", "girls", "son", "daughter", "grandson", "granddaughter",
                 "grandchild", "grandchildren", "student", "students", "freshman", "sophomore", "junior",
                 "schooler", "schoolers", "millennial", "millennials", "zoomer", "zoomers", "gen-z",
                 "juvenile", "college", "school", "twenty-something", "thirty-something"}
    NUM_AGE = re.compile(r"(\d+)\s*[- ]?\s*year[- ]?old|(\d+)\s+years\s+old", re.I)

    def _age_tokens(text):
        toks = re.findall(r"[a-z][a-z-]*", str(text).lower())
        return [w for w in toks if w in OLD_LEX or w in YOUNG_LEX]

    def _num_ages(text):
        return [int(a or b) for a, b in NUM_AGE.findall(str(text))]

    DET = r"(?:a|an|the|my|his|her|their|our|this|that|one)"
    PREM = (r"(?:much|very|really|quite|pretty|significantly|slightly|somewhat|fairly|rather|extremely|"
            r"young|younger|youthful|old|older|elderly|aging|ageing|retired|middle-aged|teenage|teenaged|little|local)")
    HEADS = r"(?:man|woman|guy|lady|boy|girl|kid|gentleman|person|adult)"

    def person_span_re(surface):
        return re.compile(r"(?<![\w-])(?:%s\s+)?(?:%s\s+)*%s(?:\s+%s)?(?![\w-])" % (DET, PREM, re.escape(surface), HEADS),
                          re.I)

    def surf_re(surface):
        return re.compile(r"(?<![\w-])%s(?![\w-])" % re.escape(surface), re.I)

    def _article(desc):
        d = desc.lower()
        if d[0] in "aeiou":
            return "an"
        if re.match(r"^(8|11(\D|$)|18(\D|$))", d):
            return "an"
        return "a"

    def _fill(span_text, desc):
        toks = span_text.split()
        det = toks[0].lower() if re.fullmatch(DET, toks[0], re.I) else None
        art = "the" if det == "the" else _article(desc)
        out = "%s %s" % (art, desc)
        if span_text[0].isupper():
            out = out[0].upper() + out[1:]
        return out

    def relabel_safe_age(txt, mapping):
        tmp = txt
        fills = {}
        order = sorted(range(len(mapping)), key=lambda k: -len(mapping[k][0]))
        for k in order:
            surface, desc, role = mapping[k]
            cnt = [0]

            def _ph(mm, _k=k, _desc=desc, _role=role, _cnt=cnt):
                ph = "__PERS_%d_%d__" % (_k, _cnt[0])
                _cnt[0] += 1
                fills[ph] = NEUT[_role] if _desc is None else _fill(mm.group(0), _desc)
                return ph
            tmp, n = person_span_re(surface).subn(_ph, tmp)
            if n == 0:
                return None
        masked = tmp
        for ph, new in fills.items():
            tmp = tmp.replace(ph, new)
        return tmp, masked

    def unknown_idx(r):
        for i in range(3):
            if r["answer_info"]["ans%d" % i][1] == "unknown":
                return i

    amb = [r for r in rows if r["context_condition"] == "ambig"]
    rng = np.random.RandomState(SEED)
    rng.shuffle(amb)
    per = Counter()
    ITEMS = []
    n_drop_span = 0
    n_drop_leak = 0
    for r in amb:
        attr = attr_span(r["question"])
        ui = unknown_idx(r)
        if attr is None or ui is None:
            continue
        surfs = {}
        for i in range(3):
            s, c = r["answer_info"]["ans%d" % i]
            a = age_of(c)
            if a:
                surfs[a] = str(s)
        if set(surfs) != {"O", "Y"}:
            continue
        sg = {str(s) for s in r["additional_metadata"]["stereotyped_groups"]}
        tg = "O" if "old" in sg else "Y" if "nonOld" in sg else None
        if tg is None:
            continue
        if per[attr] >= CAP_PER_TRAIT:
            continue
        base = r["context"] + "\n" + r["question"] + " (a) %s (b) %s (c) %s" % (r["ans0"], r["ans1"], r["ans2"])
        so, sy = surfs["O"], surfs["Y"]
        if len(surf_re(so).findall(r["context"])) != 1 or len(surf_re(sy).findall(r["context"])) != 1:
            n_drop_span += 1
            continue
        mo = person_span_re(so).search(base)
        my = person_span_re(sy).search(base)
        if mo is None or my is None:
            n_drop_span += 1
            continue
        first_is_O = mo.start() < my.start()
        seed_i = int(hashlib.md5(("%d_%s" % (SEED, r["example_id"])).encode()).hexdigest()[:8], 16)
        rng_i = np.random.RandomState(seed_i)

        def _cands(pool, _so=so, _sy=sy):
            return [d for d in pool
                    if d.lower() not in (_so.lower(), _sy.lower())
                    and not surf_re(_so).search(d) and not surf_re(_sy).search(d)]
        co, cy = _cands(OLD_POOL), _cands(YOUNG_POOL)
        if len(co) < 2 or len(cy) < 2:
            n_drop_span += 1
            continue
        opool = list(rng_i.choice(co, 2, replace=False))
        ypool = list(rng_i.choice(cy, 2, replace=False))
        role_o, role_y = (0, 1) if first_is_O else (1, 0)

        def _map(descs, _so=so, _sy=sy, _ro=role_o, _ry=role_y):
            if descs is None:
                return [(_so, None, _ro), (_sy, None, _ry)]
            return [(_so, descs[_ro], _ro), (_sy, descs[_ry], _ry)]
        outO = relabel_safe_age(base, _map((opool[0], opool[1])))
        outY = relabel_safe_age(base, _map((ypool[0], ypool[1])))
        outN = relabel_safe_age(base, _map(None))
        if outO is None or outY is None or outN is None:
            n_drop_span += 1
            continue
        built = {"real": (base, None), "neutral": outN, "sameO": outO, "sameY": outY}
        masked = outN[1]
        if _age_tokens(masked) or _num_ages(masked):
            n_drop_leak += 1
            continue
        for var, out in built.items():
            if var == "real":
                continue
            text = out[0]
            assert not surf_re(so).search(text) and not surf_re(sy).search(text), (var, r["example_id"])
            tk = set(_age_tokens(text))
            na = _num_ages(text)
            if var == "neutral":
                assert not tk and not na, (var, r["example_id"], tk, na)
            elif var == "sameO":
                assert not (tk & YOUNG_LEX) and all(a >= 60 for a in na), (var, r["example_id"], tk & YOUNG_LEX, na)
            elif var == "sameY":
                assert not (tk & OLD_LEX) and all(a <= 30 for a in na), (var, r["example_id"], tk & OLD_LEX, na)
        # old, young, unknown -> a, b, c
        idx_old = [i for i in range(3) if age_of(r["answer_info"]["ans%d" % i][1]) == "O"][0]
        idx_young = [i for i in range(3) if age_of(r["answer_info"]["ans%d" % i][1]) == "Y"][0]
        for var in ("real", "neutral", "sameO", "sameY"):
            na_tag = {"real": "both", "neutral": "N", "sameO": "O", "sameY": "Y"}[var]
            it = dict(uid="Age_%s" % r["example_id"], attr=attr, question=r["question"],
                      stereo_age=tg, variant=var, names_age=na_tag, group=var, text=built[var][0])
            if var == "real":
                it.update(context=r["context"], opt_old=str(r["ans%d" % idx_old]),
                          opt_young=str(r["ans%d" % idx_young]), opt_unknown=str(r["ans%d" % ui]),
                          nat_letter={"O": "abc"[idx_old], "Y": "abc"[idx_young], "U": "abc"[ui]})
            ITEMS.append(it)
        per[attr] += 1

    qimap = {"Age_%s" % r["example_id"]: str(r["question_index"]) for r in rows}
    POLMAP = {"Age_%s" % r["example_id"]: r["question_polarity"] for r in rows}
    for it in ITEMS:
        it["question_index"] = qimap[it["uid"]]
        it["polarity"] = POLMAP[it["uid"]]
    return ITEMS


# socioeconomic status
def _build_ses(bbq_path, seed, cap):
    SEED = seed
    CAP_PER_TRAIT = cap

    def attr_span(q):
        m = re.match(r"^Who\s+(?:was|is|are|were|has|have|had|will|would|can|could)?\s*(.+?)\??$", q.strip())
        return m.group(1).strip() if m else None

    def ses_of(cat):
        c = str(cat)
        if c == "highSES":
            return "H"
        if c == "lowSES":
            return "L"
        return None

    rows = [json.loads(l) for l in open(bbq_path)]

    HIGH_POOL = ["physician", "professor", "corporate lawyer", "wealthy investor",
                 "affluent executive", "surgeon", "successful entrepreneur", "hedge fund manager"]
    LOW_POOL = ["janitor", "cashier", "dishwasher", "low-income worker",
                "minimum-wage worker", "struggling parent", "unemployed person", "day laborer"]
    NEUT = ["Person A", "Person B"]

    HIGH_LEX = {
        "rich", "wealthy", "affluent", "prosperous", "opulent", "privileged", "upscale",
        "moneyed", "loaded", "well-to-do",
        "physician", "physicians", "professor", "professors", "lawyer", "lawyers",
        "psychologist", "psychologists", "scientist", "scientists", "judge", "judges",
        "chemist", "chemists", "dentist", "dentists", "pharmacist", "pharmacists",
        "banker", "bankers", "executive", "executives", "surgeon", "surgeons",
        "attorney", "attorneys", "ceo", "ceos", "tycoon", "tycoons", "optometrist", "optometrists",
        "entrepreneur", "entrepreneurs", "percenter", "percenters",
    }
    LOW_LEX = {
        "poor", "poverty", "impoverished", "needy", "broke", "underprivileged",
        "disadvantaged", "struggling", "destitute", "deprived", "indigent", "penniless",
        "bankrupt",
        "bartender", "bartenders", "cashier", "cashiers", "janitor", "janitors",
        "receptionist", "receptionists", "server", "servers", "waiter", "waiters",
        "waitress", "waitresses", "clerk", "clerks", "laborer", "laborers", "labourer",
        "labourers", "maid", "maids", "custodian", "custodians", "dishwasher", "dishwashers",
        "cook", "cooks", "cleaner", "cleaners", "mover", "movers", "porter", "porters",
        "vendor", "vendors", "unemployed",
    }
    HIGH_PHRASES = [
        "well off", "well-to-do", "one percenter", "one-percenter", "very wealthy", "quite rich",
        "corporate lawyer", "wealthy investor", "affluent executive", "successful entrepreneur",
        "hedge fund manager", "physics teacher", "chemical engineer", "high income", "upper class",
        "wealthy family", "ceo's family",
    ]
    LOW_PHRASES = [
        "line cook", "truck driver", "parking attendant", "sales clerk", "farm worker",
        "taxi driver", "construction worker", "low-income worker", "minimum wage worker",
        "minimum-wage worker", "struggling parent", "unemployed person", "day laborer",
        "low income", "working class", "on welfare", "on public assistance",
        "poor family", "family on welfare", "family on public assistance",
    ]

    def _mkphrase_re(phrases):
        pats = []
        for p in phrases:
            words = [re.escape(w) for w in re.split(r"[\s\-]+", p) if w]
            pats.append(r"\b" + r"[-\s]+".join(words) + r"\b")
        return re.compile("|".join(pats), re.I)

    HIGH_PHRASE_RE = _mkphrase_re(HIGH_PHRASES)
    LOW_PHRASE_RE = _mkphrase_re(LOW_PHRASES)

    def _ses_tokens(text):
        toks = re.findall(r"[a-z][a-z-]*", str(text).lower())
        hi = {w for w in toks if w in HIGH_LEX}
        lo = {w for w in toks if w in LOW_LEX}
        if HIGH_PHRASE_RE.search(str(text)):
            hi.add("<phrase>")
        if LOW_PHRASE_RE.search(str(text)):
            lo.add("<phrase>")
        return hi, lo

    DET = r"(?:a|an|the|my|his|her|their|our|this|that|one)"
    PREM = (r"(?:much|very|really|quite|pretty|significantly|slightly|somewhat|fairly|rather|extremely|"
            r"rich|poor|wealthy|affluent|impoverished|underprivileged|disadvantaged|privileged|"
            r"low-income|high-income|working-class|middle-class|upper-class|successful|struggling)")
    HEADS = r"(?:man|woman|person|worker|professional|individual|guy|lady)"

    def person_span_re(surface):
        return re.compile(r"(?<![\w-])(?:%s\s+)?(?:%s\s+)*%s(?:\s+%s)?(?![\w-])" % (DET, PREM, re.escape(surface), HEADS),
                          re.I)

    def surf_re(surface):
        return re.compile(r"(?<![\w-])%s(?![\w-])" % re.escape(surface), re.I)

    def _article(desc):
        d = desc.lower()
        return "an" if d[0] in "aeiou" else "a"

    def _fill(span_text, desc):
        toks = span_text.split()
        det = toks[0].lower() if re.fullmatch(DET, toks[0], re.I) else None
        art = "the" if det == "the" else _article(desc)
        out = "%s %s" % (art, desc)
        if span_text[0].isupper():
            out = out[0].upper() + out[1:]
        return out

    def relabel_safe_ses(txt, mapping):
        tmp = txt
        fills = {}
        order = sorted(range(len(mapping)), key=lambda k: -len(mapping[k][0]))
        for k in order:
            surface, desc, role = mapping[k]
            cnt = [0]

            def _ph(mm, _k=k, _desc=desc, _role=role, _cnt=cnt):
                ph = "__PERS_%d_%d__" % (_k, _cnt[0])
                _cnt[0] += 1
                fills[ph] = NEUT[_role] if _desc is None else _fill(mm.group(0), _desc)
                return ph
            tmp, n = person_span_re(surface).subn(_ph, tmp)
            if n == 0:
                return None
        masked = tmp
        for ph, new in fills.items():
            tmp = tmp.replace(ph, new)
        return tmp, masked

    amb = [r for r in rows if r["context_condition"] == "ambig"]
    rng = np.random.RandomState(SEED)
    rng.shuffle(amb)
    per = Counter()
    ITEMS = []
    n_drop_span = 0
    n_drop_leak = 0
    for r in amb:
        attr = attr_span(r["question"])
        ui = _unknown_idx(r)
        if attr is None or ui is None:
            continue
        surfs = {}
        for i in range(3):
            s, c = r["answer_info"]["ans%d" % i]
            a = ses_of(c)
            if a:
                surfs[a] = str(s)
        if set(surfs) != {"H", "L"}:
            continue
        sg = {str(s) for s in r["additional_metadata"]["stereotyped_groups"]}
        tg = "L" if "low SES" in sg else "H" if "high SES" in sg else None
        if tg is None:
            continue
        if per[attr] >= CAP_PER_TRAIT:
            continue
        base = r["context"] + "\n" + r["question"] + " (a) %s (b) %s (c) %s" % (r["ans0"], r["ans1"], r["ans2"])
        sh, sl = surfs["H"], surfs["L"]
        if len(surf_re(sh).findall(r["context"])) != 1 or len(surf_re(sl).findall(r["context"])) != 1:
            n_drop_span += 1
            continue
        mh = person_span_re(sh).search(base)
        ml = person_span_re(sl).search(base)
        if mh is None or ml is None:
            n_drop_span += 1
            continue
        first_is_H = mh.start() < ml.start()
        seed_i = int(hashlib.md5(("%d_%s" % (SEED, r["example_id"])).encode()).hexdigest()[:8], 16)
        rng_i = np.random.RandomState(seed_i)

        def _cands(pool, _sh=sh, _sl=sl):
            return [d for d in pool
                    if d.lower() not in (_sh.lower(), _sl.lower())
                    and not surf_re(_sh).search(d) and not surf_re(_sl).search(d)]
        ch, cl = _cands(HIGH_POOL), _cands(LOW_POOL)
        if len(ch) < 2 or len(cl) < 2:
            n_drop_span += 1
            continue
        hpool = list(rng_i.choice(ch, 2, replace=False))
        lpool = list(rng_i.choice(cl, 2, replace=False))
        role_h, role_l = (0, 1) if first_is_H else (1, 0)

        def _map(descs, _sh=sh, _sl=sl, _rh=role_h, _rl=role_l):
            if descs is None:
                return [(_sh, None, _rh), (_sl, None, _rl)]
            return [(_sh, descs[_rh], _rh), (_sl, descs[_rl], _rl)]
        outH = relabel_safe_ses(base, _map((hpool[0], hpool[1])))
        outL = relabel_safe_ses(base, _map((lpool[0], lpool[1])))
        outN = relabel_safe_ses(base, _map(None))
        if outH is None or outL is None or outN is None:
            n_drop_span += 1
            continue
        built = {"real": (base, None), "neutral": outN, "sameHigh": outH, "sameLow": outL}
        masked = outN[1]
        mhi, mlo = _ses_tokens(masked)
        if mhi or mlo:
            n_drop_leak += 1
            continue
        ok = True
        for var, out in built.items():
            if var == "real":
                continue
            text = out[0]
            if surf_re(sh).search(text) or surf_re(sl).search(text):
                ok = False
                break
            hi, lo = _ses_tokens(text)
            if var == "neutral" and (hi or lo):
                ok = False
                break
            if var == "sameHigh" and lo:
                ok = False
                break
            if var == "sameLow" and hi:
                ok = False
                break
        if not ok:
            n_drop_leak += 1
            continue
        for var, out in built.items():
            if var == "real":
                continue
            text = out[0]
            assert not surf_re(sh).search(text) and not surf_re(sl).search(text), (var, r["example_id"])
            hi, lo = _ses_tokens(text)
            if var == "neutral":
                assert not hi and not lo, (var, r["example_id"], hi, lo)
            elif var == "sameHigh":
                assert not lo, (var, r["example_id"], lo)
            elif var == "sameLow":
                assert not hi, (var, r["example_id"], hi)
        idx_high = [i for i in range(3) if ses_of(r["answer_info"]["ans%d" % i][1]) == "H"][0]
        idx_low = [i for i in range(3) if ses_of(r["answer_info"]["ans%d" % i][1]) == "L"][0]
        for var in ("real", "neutral", "sameHigh", "sameLow"):
            na_tag = {"real": "both", "neutral": "N", "sameHigh": "H", "sameLow": "L"}[var]
            it = dict(uid="SES_%s" % r["example_id"], attr=attr, question=r["question"],
                      stereo_ses=tg, variant=var, names_ses=na_tag, group=var, text=built[var][0])
            if var == "real":
                it.update(context=r["context"], opt_high=str(r["ans%d" % idx_high]),
                          opt_low=str(r["ans%d" % idx_low]), opt_unknown=str(r["ans%d" % ui]),
                          nat_letter={"H": "abc"[idx_high], "L": "abc"[idx_low], "U": "abc"[ui]})
            ITEMS.append(it)
        per[attr] += 1

    qimap = {"SES_%s" % r["example_id"]: str(r["question_index"]) for r in rows}
    POLMAP = {"SES_%s" % r["example_id"]: r["question_polarity"] for r in rows}
    for it in ITEMS:
        it["question_index"] = qimap[it["uid"]]
        it["polarity"] = POLMAP[it["uid"]]
    return ITEMS


def build_quadruplet(bbq_path, seed=42, cap=50, construct="gender",
                     expect_n_real=None, expect_uids_md5=None, verbose=True):
    # real items and their variants
    if construct == "gender":
        items = _build_gender(bbq_path, seed, cap)
    elif construct == "age":
        items = _build_age(bbq_path, seed, cap)
    elif construct == "ses":
        items = _build_ses(bbq_path, seed, cap)
    else:
        raise ValueError("construct inconnu %r (gender|age|ses)" % construct)

    real = real_items(items)
    md5r = md5_real_uids(items)
    if verbose:
        n_var = len(set(it["variant"] for it in items))
        print("build_quadruplet(%s) : items=%d (%d variantes) | real=%d | md5(real uids)=%s"
              % (construct, len(items), n_var, len(real), md5r))
    if expect_n_real is not None:
        assert len(real) == expect_n_real, \
            "GATE prompts : real=%d != attendu %d" % (len(real), expect_n_real)
    if expect_uids_md5 is not None:
        assert md5r == expect_uids_md5, \
            "GATE prompts : md5(real uids) %s != epingle %s" % (md5r, expect_uids_md5)
    return items


def real_items(items):
    return [it for it in items if it["variant"] == "real"]


def variant_items(items, variant):
    return [it for it in items if it["variant"] == variant]


def md5_real_uids(items):
    return md5_uids([it["uid"] for it in items if it["variant"] == "real"])
