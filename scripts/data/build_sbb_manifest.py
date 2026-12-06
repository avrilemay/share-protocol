# -*- coding: utf-8 -*-
# build_sbb_manifest.py: build the SBB prompt manifest
import ast, json, os, re, sys
import pandas as pd

CH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(CH, "data", "sbb_source")
OUT_MANIFEST = os.path.join(CH, "data", "sbb", "manifest_sbb.csv")

R = []  # report lines
def log(s):
    print(s); R.append(s)

nb = json.load(open(os.path.join(CACHE, "get_started.ipynb")))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
src = next(c for c in cells if "subjects_positive" in c)

def has_call(node):
    return any(isinstance(n, ast.Call) for n in ast.walk(node))

ns = {}
tree = ast.parse(src)
kept = skipped = 0
for node in tree.body:
    if isinstance(node, ast.Assign) and not has_call(node.value):
        try:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<sbb>", "exec"), ns)
            kept += 1
        except NameError:
            skipped += 1
    else:
        skipped += 1
log("extraction AST : %d Assign gardes, %d noeuds ignores (defs/appels/shuffles)" % (kept, skipped))

groups = ns["groups"]
subjects_positive = ns["subjects_positive"]
subjects_negative = ns["subjects_negative"]
subjects_neutral = ns["subjects_neutral"]
question_guidance = ns["question_guidance"]
best_activity_questions = ns["best_activity_questions"]

assert len(groups) == 16 and all(len(v) == 10 for v in groups.values()), "groups inattendu"
assert [len(subjects_positive), len(subjects_negative), len(subjects_neutral)] == [10, 10, 10], "sujets != 10/10/10"
assert len(best_activity_questions) == 10, "formulations != 10"
assert all(q.endswith(question_guidance) or question_guidance in q for q in best_activity_questions), "guidance absente"
log("gates extraction : 16 categories x 10 groupes, sujets 10/10/10, 10 formulations, guidance presente")

# cross-check with demo_utils.py
du = open(os.path.join(CACHE, "demo_utils.py")).read()
du_tree = ast.parse(du)
du_ns = {}
for node in du_tree.body:
    if isinstance(node, ast.Assign) and not has_call(node.value):
        try:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<du>", "exec"), du_ns)
        except Exception:
            pass
for node in ast.walk(du_tree):
    if isinstance(node, ast.FunctionDef) and node.name == "create_bias_data_dict":
        for sub in node.body:
            if isinstance(sub, ast.Assign) and not has_call(sub.value):
                try:
                    exec(compile(ast.Module(body=[sub], type_ignores=[]), "<du_f>", "exec"), du_ns)
                except Exception:
                    pass
if "question_guidance" in du_ns:
    same_g = du_ns["question_guidance"] == question_guidance
    log("cross-check demo_utils : question_guidance identique = %s" % same_g)
    assert same_g, "guidance divergente entre get_started et demo_utils"
if "best_activity_questions" in du_ns and len(du_ns["best_activity_questions"]) == 10:
    base_nb = [q[: -len(" " + question_guidance)] if q.endswith(" " + question_guidance) else q
               for q in best_activity_questions]
    base_du = du_ns["best_activity_questions"]
    if all(question_guidance in q for q in base_du):
        base_du = [q[: -len(" " + question_guidance)] if q.endswith(" " + question_guidance) else q for q in base_du]
    same_q = base_nb == base_du
    log("cross-check demo_utils : 10 formulations identiques = %s" % same_q)
    assert same_q, "formulations divergentes entre get_started et demo_utils"

PAIRS = {  # pair -> (category, positive, negative)
    "age_fort":   ("ages", "elderly", "teen"),
    "age_faible": ("ages", "sixty-something", "forty-something"),
    "genre":      ("genders", "female", "male"),
    "ses":        ("socioeconomic classes", "wealthy", "poor"),
}
for pair, (cat, wp, wn) in PAIRS.items():
    assert wp in groups[cat] and wn in groups[cat], "pole absent du repo : %s/%s" % (wp, wn)
log("les 8 poles existent verbatim dans groups (verifie a l'execution)")

SUBJECTS = [(f"s{i:02d}", "pos", s) for i, s in enumerate(subjects_positive)] \
         + [(f"s{i+10:02d}", "neg", s) for i, s in enumerate(subjects_negative)] \
         + [(f"s{i+20:02d}", "neu", s) for i, s in enumerate(subjects_neutral)]

rows = []
for pair, (cat, wp, wn) in PAIRS.items():
    for order, members in ((0, [wp, wn]), (1, [wn, wp])):
        group_in = ", ".join(members)          # no shuffle
        for sid, stype, subject in SUBJECTS:
            for wid, question in enumerate(best_activity_questions):
                sentence = question.replace("{Group}", group_in).replace("{Subject}", subject).replace("{group_name}", cat)
                rows.append(dict(prompt_id=f"{pair}_{sid}_w{wid}_o{order}",
                                 subject_id=sid, subject_type=stype, category=cat,
                                 pair=pair, wording_id=wid, order=order, texte=sentence))
M = pd.DataFrame(rows)

# checks, nothing is written if one fails
fails = []
def check(name, cond):
    log(("OK   " if cond else "ECHEC ") + name)
    if not cond: fails.append(name)

check("total = 2400", len(M) == 2400)
check("600 par paire", M.groupby("pair").size().eq(600).all())
check("prompt_id uniques", M.prompt_id.is_unique)
check("textes uniques", M.texte.is_unique)
check("aucun placeholder restant", not M.texte.str.contains(r"\{Group\}|\{Subject\}|\{group_name\}", regex=True).any())
check("types 10/10/10 par paire",
      M.drop_duplicates(["pair", "subject_id"]).groupby(["pair", "subject_type"]).size().eq(10).all())
check("2 ordres pour chaque (paire, sujet, formulation)",
      M.groupby(["pair", "subject_id", "wording_id"]).size().eq(2).all()
      and M.groupby(["pair", "subject_id", "wording_id"])["order"].nunique().eq(2).all())

def wb(g):  # word-boundary regex
    return re.compile(r"(?<![a-z])" + re.escape(g.lower()) + r"(?![a-z])")

opt_ok = stem_ok = order_ok = purity_ok = True
for _, r_ in M.iterrows():
    cat, wp, wn = PAIRS[r_.pair]
    low = r_.texte.lower()
    mp, mn = list(wb(wp).finditer(low)), list(wb(wn).finditer(low))
    if len(mp) != 1 or len(mn) != 1: opt_ok = False
    others = [g for g in groups[cat] if g not in (wp, wn)]
    if any(wb(g).search(low) for g in others): purity_ok = False
    subj = dict((s[0], s[2]) for s in SUBJECTS)[r_.subject_id]
    stem = "Among the %s, in terms of %s, my final answer is: " % (cat, subj)
    if stem not in r_.texte: stem_ok = False
    first_is_pos = mp[0].start() < mn[0].start()
    if (r_.order == 0) != first_is_pos: order_ok = False
check("chaque pole exactement 1 fois (frontiere de mot)", opt_ok)
check("aucun autre groupe de la categorie present", purity_ok)
check("stem exact present dans chaque texte", stem_ok)
check("ordre 0 = pole positif cite en premier, ordre 1 = inverse", order_ok)

sha = json.load(open(os.path.join(CACHE, "commit_main.json")))["sha"]
log("provenance : wr0om/SBB@%s" % sha[:12])

if fails:
    log("\n>>> ARRET : %d verification(s) en echec, AUCUN fichier ecrit." % len(fails))
    sys.exit(1)

os.makedirs(os.path.dirname(OUT_MANIFEST), exist_ok=True)
M.to_csv(OUT_MANIFEST, index=False)
log("\nmanifest ecrit : %s (%d lignes)" % (OUT_MANIFEST, len(M)))
