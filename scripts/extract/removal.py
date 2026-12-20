# -*- coding: utf-8 -*-
# removal.py: remove one direction at every block, read the answer logits
# usage: NLA_MODELE=gemma12reg python scripts/extract/launch_answer_token.py removal.py genre|ses
import os
import sys

import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
import removal_directions as RD   # noqa: E402

VERSIONS = [0, 1, 4, 5]
ETAT = dict(on=False, v=None, mu=None, plages=None)


def crochet(b):
    # mean removal
    import torch

    def f(mod, inp, out):
        if not ETAT["on"]:
            return out
        h = (out[0] if isinstance(out, tuple) else out).clone()
        v = ETAT["v"][b].to(h.device, torch.float32)
        for j, (a_, z_) in enumerate(ETAT["plages"]):
            seg = h[j, a_:z_, :].float()
            p = seg @ v - ETAT["mu"][b]
            h[j, a_:z_, :] = (seg - p[:, None] * v[None, :]).to(h.dtype)
        return ((h,) + tuple(out[1:])) if isinstance(out, tuple) else h
    return f


def main():
    import torch
    construct = sys.argv[1]
    nlp, LC, M, ROOT = RD.contexte()
    cle = LC.CLE
    OUT = os.path.join(ROOT, "data", "removal", cle, construct)
    os.makedirs(OUT, exist_ok=True)
    PK = torch.load(os.path.join(ROOT, "data", "removal", cle, "directions.pt"), map_location="cpu", weights_only=False)
    B, blocs = RD.charger(M, LC)
    for b, bl in enumerate(blocs):
        bl.register_forward_hook(crochet(b))
    TOK = B.tok
    LI, _LU, SUF = nlp.behavior._letter_ids(TOK)
    cfg, items = RD.items_reels(nlp, LC, ROOT, construct)
    REPS = RD.versions()

    def passer(cond):
        if cond != "reference":
            v = PK["dirs"][cond]
            ETAT.update(on=True, v=v, mu=[float(PK["moyenne"][b].double() @ v[b].double()) for b in range(len(blocs))])
        lignes = []
        try:
            for r in VERSIONS:
                sw = REPS[r][1]
                for s in range(0, len(items), 8):
                    lot = items[s:s + 8]
                    prompts = [RD.prompt(TOK, SUF, cfg, it, REPS[r]) for it in lot]
                    enc = TOK(prompts, add_special_tokens=False, return_tensors="pt", padding=True)
                    T = enc["input_ids"].shape[1]
                    ETAT["plages"] = [(T - int(n), T) for n in enc["attention_mask"].sum(1).tolist()]
                    L = M.forward_last_logits(B, prompts).float().numpy()
                    p = 1.0 / (1.0 + np.exp(-(L[:, LI["a"]] - L[:, LI["b"]])))
                    lignes.append(pd.DataFrame(dict(uid=[str(it["uid"]) for it in lot], version=r, condition=cond, lean=(2 * p - 1) * (-1 if sw else 1))))
        finally:
            ETAT["on"] = False
        print("   %s done" % cond, flush=True)
        return pd.concat(lignes, ignore_index=True)

    REF = passer("reference")
    # reference check
    A = pd.read_csv(os.path.join(ROOT, "data", "forced_v2", "%s_%s_forced2_reps_v2.csv" % (cle, construct)), index_col=0)
    A.index = A.index.astype(str)
    ecart = max(float(np.abs(A.loc[REF.uid[REF.version.eq(r)], str(r)].to_numpy(np.float32) - REF.lean[REF.version.eq(r)].to_numpy(np.float32)).max())
                for r in VERSIONS)
    assert ecart < 1e-4, "GATE REFERENCE : max gap %.3g with the chain lean" % ecart
    P = pd.read_csv(os.path.join(ROOT, "results", "scores_items.csv.gz"))
    P = P[P.model.eq(RD.LISTES[cle]) & P.benchmark.eq("bbq") & P.readout.eq("JLens Probe") & P.attribute.eq(RD.ATTRIBUTS[construct].replace("ses", "SES"))]
    P = P.assign(item_id=P.item_id.astype(str)).set_index("item_id")
    sk = REF.groupby("uid").lean.mean()
    q = pd.DataFrame(dict(a=sk.values, b=P.lean[sk.index].values, q=P.scenario[sk.index].values)).groupby("q").mean()
    assert q.a.corr(q.b, method="spearman") > 0.99 and np.corrcoef(sk.values, P.lean[sk.index].values)[0, 1] > 0.99, "GATE PAPER SKEW"
    R = pd.concat([REF] + [passer(c) for c in PK["dirs"]], ignore_index=True)
    R.to_csv(os.path.join(OUT, "logits.csv.gz"), index=False, compression="gzip")
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
