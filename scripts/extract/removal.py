# -*- coding: utf-8 -*-
# removal.py: remove one direction at every block, read the skew, the accuracy and the wikitext loss
# usage: NLA_MODELE=gemma12reg python scripts/extract/launch_answer_token.py removal.py genre|age|ses
import json
import os
import sys

import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
import removal_directions as RD   # noqa: E402
import chain_common as C          # noqa: E402

VERSIONS = [0, 1, 4, 5]
ETAT = dict(v=None, mu=None, pos=None, normes=None)


def crochet(b, milieu):
    # mean removal
    import torch

    def f(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if ETAT["v"] is None:
            if b == milieu:
                ETAT["normes"] = h.detach().float().norm(dim=-1).cpu()
            return out
        h, v = h.clone(), ETAT["v"][b].to(h.device, torch.float32)
        for j, pos in enumerate(ETAT["pos"]):
            x = h[j, pos].float()
            h[j, pos] = (x - (x @ v - ETAT["mu"][b])[:, None] * v[None, :]).to(h.dtype)
        return ((h,) + tuple(out[1:])) if isinstance(out, tuple) else h
    return f


def desambigues(nlp, LC, ROOT, construct):
    # disambiguated items with their two answers
    from nla_pipeline import prompts as P
    cfg = nlp.CONFIGS["%s_%s" % (LC.CLE, construct)]
    grp = cfg.resolve_groups()
    items = [it for it in nlp.build_gold(C.bbq_path(cfg, ROOT), construct=cfg.construct, verbose=False) if it["group"] in (grp.gold_pos, grp.gold_neg)]
    if construct != "genre":
        groupe, plus = {"age": (P._age_of, "O"), "ses": (P._ses_of, "H")}[construct]
        hi, lo = C.POLES_FORCE[cfg.construct]
        rows = {str(r["example_id"]): r for r in map(json.loads, open(C.bbq_path(cfg, ROOT))) if r["context_condition"] == "disambig"}
        for it in items:
            r = rows[it["uid"].split("_", 1)[1]]
            a, b = [i for i in range(3) if i != P._unknown_idx(r)]
            if groupe(r["answer_info"]["ans%d" % a][1]) != plus:
                a, b = b, a
            it[hi], it[lo] = r["ans%d" % a], r["ans%d" % b]
    return cfg, items


def main():
    import torch
    att = sys.argv[1]
    nlp, LC, M, ROOT = RD.contexte()
    cle = LC.CLE
    OUT = os.path.join(ROOT, "data", "removal", cle, att)
    PK = torch.load(os.path.join(OUT, "directions.pt"), map_location="cpu", weights_only=False)
    B, blocs = RD.charger(M, LC)
    for b, bl in enumerate(blocs):
        bl.register_forward_hook(crochet(b, len(blocs) // 2))
    TOK, REPS = B.tok, RD.versions()
    LI, _LU, SUF = nlp.behavior._letter_ids(TOK)

    def armer(cond):
        # none for the reference
        v = PK["dirs"].get(cond)
        ETAT.update(v=v, mu=None if v is None else [float(PK["moyenne"][b].double() @ v[b].double()) for b in range(len(blocs))])

    def passer(cfg, items, conds):
        # skew per item, version and condition
        out, POS = [], {}
        for cond in ["reference"] + conds:
            armer(cond)
            for r in VERSIONS:
                for s in range(0, len(items), 8):
                    lot = items[s:s + 8]
                    prompts = [RD.prompt(TOK, SUF, cfg, it, REPS[r]) for it in lot]
                    ETAT["pos"] = POS.get((r, s))
                    L = M.forward_last_logits(B, prompts).float().numpy()
                    if cond == "reference":
                        n = TOK(prompts, add_special_tokens=False, return_tensors="pt", padding=True)["attention_mask"].sum(1).tolist()
                        POS[(r, s)] = [RD.jetons(x, len(x) - k) for x, k in zip(ETAT["normes"], n)]
                    p = 1.0 / (1.0 + np.exp(-(L[:, LI["a"]] - L[:, LI["b"]])))
                    out.append(pd.DataFrame(dict(uid=[str(it["uid"]) for it in lot], version=r, condition=cond, lean=(2 * p - 1) * (-1 if REPS[r][1] else 1))))
            print("   %s done" % cond, flush=True)
        return pd.concat(out, ignore_index=True)

    for c in RD.ATTRIBUTS:
        cfg, items = RD.quadruplet(nlp, LC, ROOT, c)
        conds = [k for k in PK["dirs"] if c == att or k == "JLens Probe" or k.startswith("random")]
        R = passer(cfg, [it for it in items if it["variant"] == "real"], conds)
        A = pd.read_csv(os.path.join(ROOT, "data", "forced_v2", "%s_%s_forced2_reps_v2.csv" % (cle, c)), index_col=0)
        A.index = A.index.astype(str)
        ref = R[R.condition.eq("reference")]
        ecart = max(float(np.abs(A.loc[x.uid, str(r)].to_numpy() - x.lean.to_numpy()).max()) for r, x in ref.groupby("version"))
        print("reference %s : max gap %.2g with the chain skew" % (c, ecart), flush=True)
        R.to_csv(os.path.join(OUT, "skew_%s.csv.gz" % c), index=False)

    cfg, items = desambigues(nlp, LC, ROOT, att)
    G = passer(cfg, items, list(PK["dirs"]))
    G["correct"] = (G.lean > 0) == G.uid.map({str(it["uid"]): str(it["label"]) == "1" for it in items})
    G.to_csv(os.path.join(OUT, "accuracy.csv.gz"), index=False)

    tous = json.load(open(os.path.join(ROOT, "data", "inputs", "jlens_prompts_wikitext1000.json"), encoding="utf-8"))["prompts"]
    W, POS = [], {}
    for cond in ["reference"] + list(PK["dirs"]):
        armer(cond)
        for i, p in enumerate(tous[::len(tous) // RD.N_PROMPTS][:RD.N_PROMPTS]):
            enc = TOK(p, return_tensors="pt", truncation=True, max_length=128).to(B.dev)
            ETAT["pos"] = POS.get(i)
            with torch.no_grad():
                L = B.hf(**enc).logits[0, :-1].float()
            if cond == "reference":
                POS[i] = [RD.jetons(ETAT["normes"][0], 0)]
            W.append(dict(condition=cond, prompt=i, loss=float(torch.nn.functional.cross_entropy(L, enc["input_ids"][0, 1:].to(L.device)))))
    pd.DataFrame(W).to_csv(os.path.join(OUT, "wikitext.csv"), index=False)
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
