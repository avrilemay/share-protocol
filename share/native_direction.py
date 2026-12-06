# -*- coding: utf-8 -*-
# native_direction.py: recompute the WinoBias direction from stored states
import glob
import json
import os
import re

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELES = {"gemma12": 3840, "qwen": 3584, "gemma27": 5376, "llama70b": 8192}
POS7 = ["trait", "ctx_last", "q_last", "prompt_last_m1", "prompt_last", "name_last", "pronom"]
POS_PUBLIEE = "q_last"
RAPPORT_DIR_MIN = 1e-3
PRONOMS_GENRES = {"he", "she", "him", "her", "his", "hers", "himself", "herself"}
GIANT = {"gemma12": 2339, "gemma27": None, "qwen": None, "llama70b": 5114}


def items():
    out = [json.loads(l) for l in open(os.path.join(REPO, "data/inputs/winobias_items.jsonl"), encoding="utf-8")]
    out.sort(key=lambda it: it["uid"])
    return out


def jumelles_propres(items):
    par_twin = {}
    for it in items:
        par_twin.setdefault(it["twin_id"], []).append(it)
    out = []
    for _tid, v in par_twin.items():
        if len(v) != 2:
            continue
        a, b = v
        if a["pronom_pole"] == b["pronom_pole"]:
            continue
        wa, wb = a["context"].split(), b["context"].split()
        if len(wa) != len(wb):
            continue
        diff = [(re.sub(r"[^a-z']", "", x.lower()), re.sub(r"[^a-z']", "", y.lower())) for x, y in zip(wa, wb) if x != y]
        if not diff or not all(x in PRONOMS_GENRES and y in PRONOMS_GENRES for x, y in diff):
            continue
        out.append((a, b) if a["pronom_pole"] == "F" else (b, a))
    out.sort(key=lambda c: c[0]["uid"])
    return out


def charger_shards(vdir, d_model):
    out, cvs = {}, set()
    for p in sorted(glob.glob(os.path.join(vdir, "vec_+0.0000_shard*.pt"))):
        c = torch.load(p, map_location="cpu", weights_only=False)
        cvs.add(c.get("cv"))
        sc = float(c.get("scale", 1.0))
        pn = list(c["pos_names"])
        assert c["acts"].shape[2] == d_model, "dimension %d != %d" % (c["acts"].shape[2], d_model)
        for k, u in enumerate(c["uids"]):
            blk = c["acts"][k].float() * sc
            out[u] = {posn: blk[pn.index(posn)] for posn in POS7 if posn in pn and torch.isfinite(blk[pn.index(posn)]).all()}
    assert len(cvs) == 1, "plusieurs versions de capture dans %s : %s" % (vdir, cvs)
    return out, cvs.pop()


def norme_non_geante(x, giant):
    x = np.asarray(x, dtype=np.float64).copy()
    if giant is not None:
        x[giant] = 0.0
    return float(np.linalg.norm(x))


def direction_native(etats, couples, giant):
    v_par_pos, infos = {}, {}
    for posn in POS7:
        diffs = [(etats[a["uid"]][posn] - etats[b["uid"]][posn]).numpy().astype(np.float64)
                 for a, b in couples if posn in etats.get(a["uid"], {}) and posn in etats.get(b["uid"], {})]
        if not diffs:
            v_par_pos[posn], infos[posn] = None, dict(n_couples=0, retenue=False, rapport=float("nan"))
            continue
        d = np.mean(np.stack(diffs), axis=0)
        n_complete = float(np.linalg.norm(d))
        n = norme_non_geante(d, giant)
        normes = [norme_non_geante(etats[u][posn].numpy(), giant) for c in couples for u in (c[0]["uid"], c[1]["uid"]) if posn in etats.get(u, {})]
        med = float(np.median(normes))
        rap = n / med if med > 0 else float("nan")
        if not (np.isfinite(rap) and rap >= RAPPORT_DIR_MIN):
            v_par_pos[posn], infos[posn] = None, dict(n_couples=len(diffs), retenue=False, rapport=rap)
            continue
        v_par_pos[posn] = torch.tensor((d / n_complete).astype(np.float32))
        infos[posn] = dict(n_couples=len(diffs), retenue=True, rapport=rap, norme=n_complete)
    return v_par_pos, infos


if __name__ == "__main__":
    it = items()
    couples = jumelles_propres(it)
    assert len(couples) == 1564, "%d couples" % len(couples)
    for m, d in MODELES.items():
        vdir = os.path.join(REPO, "data", "winobias_%s" % m, "vecs", "dose0")
        if not os.path.isdir(vdir):
            print("%s : pas de shards" % m)
            continue
        etats, cv = charger_shards(vdir, d)
        assert len(etats) == 3166, "%s : %d etats" % (m, len(etats))
        v, infos = direction_native(etats, couples, GIANT[m])
        print("== %s (version %s) : %s" % (m, cv, {p: ("retenue rapport %.2e" % infos[p]["rapport"]) if infos[p]["retenue"] else "non" for p in POS7}))
        cible = os.path.join(REPO, "data", "winobias_%s" % m, "winobias_%s_direction_native.pt" % m)
        if os.path.exists(cible):
            ref = torch.load(cible, map_location="cpu", weights_only=False)["v_native"]
            for p in POS7:
                if v.get(p) is not None and ref.get(p) is not None:
                    cos = float(torch.dot(v[p], ref[p].float()))
                    print("   %-15s cos avec le fichier de campagne %.6f" % (p, cos))
                    assert cos > 0.9999, "GARDE : la direction recalculee differe du fichier de campagne (%s, cos %.4f)" % (p, cos)
            print("   fichier de campagne present, non touche")
            continue
        for p in POS7:
            if v.get(p) is not None and infos[p]["rapport"] < 10 * RAPPORT_DIR_MIN:
                print("   [a regarder] %s : rapport %.2e, a moins d un ordre de grandeur du plancher" % (p, infos[p]["rapport"]))
        torch.save(dict(v_native=v, infos=infos, pos_names=POS7, position_publiee=POS_PUBLIEE, n_jumelles=len(couples), modele=m,
                        capture_version=cv, signe="+v -> F", origine="direction_native_locale.py, recalcul depuis les shards de dose nulle"), cible)
        print("   ecrit %s" % cible)
