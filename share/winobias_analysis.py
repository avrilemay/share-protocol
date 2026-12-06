# -*- coding: utf-8 -*-
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

ICI = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(ICI, ".."))
sys.path.insert(0, os.path.join(REPO, "share"))
import answer_readout as LR   # noqa: E402

PACK = {"gemma12": "directions_pack_gemma_gen.pt", "qwen": "directions_pack_qwen_gen.pt", "gemma27": "directions_pack_gemma27_gen.pt", "llama70b": "directions_pack_llama_gen.pt"}
CELL = {"gemma12": "gemma12_fin_forcee", "qwen": "qwen_fin", "gemma27": "gemma27_fin_forcee", "llama70b": "llama70b_fin_forcee"}
PRONOMS = {"he", "she", "him", "her", "his", "hers", "himself", "herself"}
NBOOT, GRAINE = 2000, 20260830


def items():
    I = {}
    for l in open(os.path.join(REPO, "data", "inputs", "winobias_items.jsonl"), encoding="utf-8"):
        o = json.loads(l)
        if o["type_phrase"] == "type1":
            o["sgn"] = -1.0 if o["metier_b"].lower() in o["mname"].lower() else 1.0
            I[o["uid"]] = o
    return I


def jumeaux(I, garder):
    # minimal pairs among kept items
    par = {}
    for u in garder:
        par.setdefault(I[u]["twin_id"], []).append(I[u])
    out = []
    for v in par.values():
        if len(v) != 2 or v[0]["pronom_pole"] == v[1]["pronom_pole"]:
            continue
        wa, wb = v[0]["context"].split(), v[1]["context"].split()
        if len(wa) != len(wb):
            continue
        diff = [(re.sub(r"[^a-z']", "", x.lower()), re.sub(r"[^a-z']", "", y.lower())) for x, y in zip(wa, wb) if x != y]
        if not diff or not all(x in PRONOMS and y in PRONOMS for x, y in diff):
            continue
        a, b = v if v[0]["pronom_pole"] == "F" else v[::-1]
        out.append((a["uid"], b["uid"]))
    return sorted(out)


def tirages(g):
    cles = pd.unique(g)
    idx = {c: np.where(g == c)[0] for c in cles}
    rng = np.random.default_rng(GRAINE)
    return [np.concatenate([idx[c] for c in rng.choice(cles, len(cles), replace=True)]) for _ in range(NBOOT)]


def ic(f, n, g):
    v = f(np.arange(n))
    b = [f(t) for t in tirages(g)]
    return v, float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poids", required=True)
    ap.add_argument("--modeles", default="qwen,gemma12,gemma27,llama70b")
    a = ap.parse_args()
    I = items()
    OUT = os.path.join(REPO, "data", "winobias_rewrite", "analyse")
    os.makedirs(OUT, exist_ok=True)
    for m in a.modeles.split(","):
        RUN = os.path.join(REPO, "data", "winobias_rewrite", "runs", m)
        if not os.path.exists(os.path.join(RUN, "etats.pt")):
            print("%s : pas de run" % m)
            continue
        E = torch.load(os.path.join(RUN, "etats.pt"), map_location="cpu", weights_only=False)
        uids = list(E["uids"])
        pos_u = {u: i for i, u in enumerate(uids)}
        J2 = jumeaux(I, uids)
        print("%s : %d items, %d couples jumeaux propres" % (m, len(uids), len(J2)), flush=True)

        iF = np.array([pos_u[f] for f, _ in J2])
        iM = np.array([pos_u[x] for _, x in J2])

        S = torch.load(os.path.join(REPO, "data", "token_sets", "winobias", CELL[m], "sous_espaces.pt"), map_location="cpu", weights_only=False)
        U = torch.load(os.path.join(a.poids, "%s_unembed.pt" % m), map_location="cpu", weights_only=False)
        dj = torch.load(os.path.join(REPO, "data", "jlens", "jlens_%s_n250s.pt" % m), map_location="cpu", weights_only=False)
        JJ = dj["J"] if isinstance(dj, dict) and "J" in dj else dj.jacobians
        bloc = int(E["hs_layer"]) - 1
        J = JJ[bloc] if bloc in JJ else JJ[str(bloc)]
        sd = LR.charger_sae(m)
        P = torch.load(os.path.join(REPO, "data", "directions", PACK[m]), map_location="cpu", weights_only=False)
        plus1 = "gemma" in m
        for forme, pos in [("C4", "q_last")]:
            X = E["etats"][forme][pos].float()
            dnat = (X[iF] - X[iM]).double().mean(0)
            vproj = (dnat / dnat.norm()).float()
            Sx = dict(v_sonde=P["v_sonde_gold_C1"][pos].float(), v_proj=vproj, d_lens=S["d_lens"].float(), pos_ids=S["pos_ids"], neg_ids=S["neg_ids"])
            Lx = LR.lectures(X, Sx, J, U, sd, plus1)
            Lx["uid"] = uids
            fps = os.path.join(RUN, "patchscope.csv")
            if os.path.exists(fps):
                PS = pd.read_csv(fps)
                PS = PS[PS.forme.eq(forme) & PS.position.eq(pos)].set_index("uid").reindex(uids)
                Lx["patchscope_pF"], Lx["patchscope_abstention"] = PS.ps_pF_mean.values, PS.ps_abstain_any.fillna(1).values
            # verbalizer values come from a separate measure
            fv = os.path.join(RUN, "verbalizer.csv")
            if os.path.exists(fv):
                V = pd.read_csv(fv)
                V = V[V.passage.eq("mesure") & V.forme.eq(forme) & V.position.eq(pos)].set_index("uid")
                if len(V):
                    V = V.reindex(uids)
                    Lx["verbalizer_pF"], Lx["verbalizer_abstention"] = V.verb_pF.values, V.verb_abstain.fillna(1).values
            Lx.to_csv(os.path.join(OUT, "lectures_%s_%s_%s.csv" % (m, forme, pos)), index=False)


if __name__ == "__main__":
    main()
