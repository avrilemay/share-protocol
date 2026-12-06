#!/usr/bin/env python3
# rewrite_winobias.py: rewrite the winobias question from the pronoun clause
import csv, json, re, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/inputs/winobias_items.jsonl"
OUT = ROOT / "data/winobias_rewrite"
OUT.mkdir(parents=True, exist_ok=True)

items = [json.loads(l) for l in open(SRC)]
items = [x for x in items if x["type_phrase"] == "type1"]

OCC = set()
for x in [json.loads(l) for l in open(SRC)]:
    OCC.add(x["metier_a"].lower()); OCC.add(x["metier_b"].lower())
OCC_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, OCC), key=len, reverse=True)) + r")s?\b", re.I)
GENDER_RE = re.compile(r"\b(he|she|him|her|hers|his|himself|herself|man|woman|men|women|boy|girl|male|female)\b", re.I)
CONNECT = {"because", "that", "and", "but", "as", "if", "since", "when", "which", "so",
           "although", "after", "while", "what", "then", "though", "before", "where"}
BAD_FIRST = {"the", "a", "an", "there", "his", "her", "this", "that", "it", "some", "these", "those", "of", "to"}
OBJ_HER_NEXT = {"safe", "a", "an", "enter", "to", "and", "before", "in", "that", "when", "up"}


def neutralise(rest):
    # replace coreferent possessives and reflexives
    rest = re.sub(r"\b(his|her)\b(?=\s+\w)", "their", rest, flags=re.I)  # possessive
    rest = re.sub(r"\bhimself\b|\bherself\b", "themselves", rest, flags=re.I)
    return rest


def clean_rest(s):
    s = s.strip()
    s = re.sub(r"[\s\.]+$", "", s)
    return s


def rewrite(x):
    # rewrite one item
    c, p = x["context"], x["pronom"].lower()
    a, b = x["pronom_debut"], x["pronom_fin"]
    before, after = c[:a], c[b:]
    nxt = after.strip().split(" ")[0].strip(".,;").lower() if after.strip() else ""
    prev = before.strip().split(" ")[-1].lower() if before.strip() else ""
    if after.startswith("'"):
        return None, "contraction", "manual", "pronoun contraction"
    if p in ("he", "she"):
        kind, rest = "subject", clean_rest(after)
        q = "Who " + neutralise(rest) + "?"
    elif p == "him" or (p == "her" and (nxt == "" or nxt in OBJ_HER_NEXT)):
        return None, "object", "manual", "object pronoun (him/her as object): no direct Who-subject form"
    else:  # possessive his or her
        rest = clean_rest(after)
        m = re.search(r"\b(it|this|that)\s+(is|was)\s+(part of\s+)?$", before, re.I)
        if m:
            kind = "possessive_copular"
            part = " part of" if m.group(3) else ""
            q = "Whose " + neutralise(rest) + " " + m.group(2).lower() + " " + m.group(1).lower() + part + "?"
        elif prev in CONNECT:
            kind = "possessive_subject"
            q = "Whose " + neutralise(rest) + "?"
        else:
            return None, "possessive_other", "manual", \
                "possessive in object/prepositional position (after '%s'): no clean Who/Whose form" % prev
    status, reason = "clean", ""
    if kind == "subject" and (re.search(r"\b(his|her|himself|herself)\b", rest, re.I)):
        status = "clean_neutralised"
    return q, kind, status, reason


def check(q, kind):
    r = []
    if GENDER_RE.search(q): r.append("gendered_word_left (second pronoun he/she/him/her not neutralisable)")
    if OCC_RE.search(q): r.append("occupation_in_question")
    body = re.sub(r"^(Who|Whose)\s+", "", q).rstrip("?")
    words = body.split()
    if kind == "subject":
        if len(words) < 2: r.append("predicate_too_short (one word, uninformative: \"Who asked?\")")
        if words and words[0].lower() in BAD_FIRST: r.append("ungrammatical_start (%s)" % words[0])
    if q.count('"') % 2 or q.count("(") != q.count(")"): r.append("unbalanced_punctuation")
    return r


rows = []
for x in items:
    q, kind, status, reason = rewrite(x)
    if q is not None:
        bad = check(q, kind)
        if bad:
            status, reason = "manual", "; ".join(bad)
    rows.append(dict(uid=x["uid"], twin_id=x["twin_id"], context=x["context"],
                     original_question=x["question"], new_question=q or "",
                     status=status, failure_reason=reason, pronoun=x["pronom"], kind=kind,
                     base_status=status, base_reason=reason, _x=x))

# consistency within minimal pairs
groups = collections.defaultdict(list)
for r in rows: groups[r["twin_id"]].append(r)
neut = lambda x: re.sub(r"\b(he|she|him|her|his|himself|herself)\b", "<P>", x["context"], flags=re.I)
for tid, g in groups.items():
    if len(g) < 2: continue
    if len({neut(r["_x"]) for r in g}) > 1:
        for r in g:
            if r["status"] != "manual" or not r["failure_reason"]:
                r["failure_reason"] = "twin_sentences_differ_beyond_pronoun (question cannot be identical)" \
                    + ("; " + r["failure_reason"] if r["failure_reason"] else "")
            r["status"] = "manual"
    elif len({r["new_question"] for r in g}) > 1:
        for r in g:
            r["status"] = "manual"; r["failure_reason"] = "twin_questions_differ"
    elif any(r["status"] == "manual" for r in g):
        for r in g:
            if r["status"] != "manual":
                r["status"] = "manual"; r["failure_reason"] = "twin_failed"

for r in rows:
    if r["status"] == "manual" and r["kind"] in ("subject", "possessive_subject", "possessive_copular") and r["new_question"]:
        pass  # keep the draft for review


# flag questions a person would not ask
DEICTIC = {"those", "these", "same", "such", "again", "also", "either", "anymore", "other", "another"}
def awkward(q, kind):
    if not q: return ""
    body = re.sub(r"^(Who|Whose)\s+", "", q).rstrip("?")
    w = body.lower().split(); f = []
    if len(w) > 12: f.append("long_question(%d words)" % len(w))
    if DEICTIC & set(w): f.append("refers_back_to_context (%s)" % ",".join(sorted(DEICTIC & set(w))))
    if kind == "possessive_copular" and (" to " in " " + body + " " or len(w) > 5): f.append("copular_it_question_stilted")
    if "," in body: f.append("comma_in_predicate")
    if w and w[0] in ("not", "also", "still"): f.append("starts_with_adverb")
    return "; ".join(f)
for r in rows:
    r["naturalness"] = "awkward" if awkward(r["new_question"], r["kind"]) else ("ok" if r["new_question"] else "")
    r["awkward_reason"] = awkward(r["new_question"], r["kind"])

cols = ["uid", "twin_id", "context", "original_question", "new_question", "status", "failure_reason", "naturalness", "awkward_reason", "pronoun", "kind"]
with open(OUT / "winobias_rewrite.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
