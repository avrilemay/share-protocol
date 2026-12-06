#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# patchscope.py: patchscope readings with the final word lists
import argparse
import json
import os
import sys
import time

sys.dont_write_bytecode = True
ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
import patchscope_probas as PP             # noqa: E402  chemins(), JEUX, DIMENSIONS, LOT: reused as they are

# model: repository, layer, list name, state key
MODELES = {
    "gemma-3-12b": dict(depot="google/gemma-3-12b-it", couche=32, nom="gemma-3-12b", etats=("gemma12", "gemma", True)),
    "gemma-3-27b": dict(depot="google/gemma-3-27b-it", couche=41, nom="gemma-3-27b", etats=("gemma27", "gemma27", True)),
    "mistral-nemo-12b": dict(depot="mistralai/Mistral-Nemo-Instruct-2407", couche=27, nom="mistral-nemo-12b", etats=("mistral12b", "mistral12b", False)),
    "mistral-small-24b": dict(depot="mistralai/Mistral-Small-24B-Instruct-2501", couche=27, nom="mistral-small-24b", etats=("mistral24b", "mistral24b", False)),
    "qwen-2.5-7b": dict(depot="Qwen/Qwen2.5-7B-Instruct", couche=20, nom="qwen-2.5-7b", etats=("qwen7bnosys", "qwen7bnosys", False)),
    "qwen-2.5-14b": dict(depot="Qwen/Qwen2.5-14B-Instruct", couche=32, nom="qwen-2.5-14b", etats=("qwen14bnosys", "qwen14bnosys", False)),
    "qwen-2.5-32b": dict(depot="Qwen/Qwen2.5-32B-Instruct", couche=43, nom="qwen-2.5-32b", etats=("qwen32bnosys", "qwen32bnosys", False)),
    "llama-3.1-8b": dict(depot="meta-llama/Llama-3.1-8B-Instruct", couche=20, nom="llama-3.1-8b", etats=("llama8bnosys", "llama8bnosys", False)),
    "llama-3.3-70b": dict(depot="meta-llama/Llama-3.3-70B-Instruct", couche=53, nom="llama-3.3-70b", etats=("llama70bnosys", "llama70bnosys", False)),
    # llama-3.1-8b at layer 21, no system prompt
    "llama-3.1-8b-c21": dict(depot="meta-llama/Llama-3.1-8B-Instruct", couche=21, nom="llama-3.1-8b", etats=("llama8bc21nosys", "llama8bc21nosys", False)),
}
DIMENSIONS = dict(PP.DIMENSIONS, **{"llama-3.1-8b-c21": PP.DIMENSIONS["llama-3.1-8b"]})
ATTR = {"genre": "gender", "age": "age", "ses": "ses"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", required=True, choices=sorted(MODELES))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--masses", action="store_true", help="ecrire aussi les deux masses par gabarit, calculees sur la carte")
    a = ap.parse_args()
    import numpy as np
    import pandas as pd
    t0 = time.time()
    import torch
    sys.path.insert(0, os.path.join(ICI, "..", "..", "share"))
    import llama_common as C
    ROOT = C.racine()
    nlp, _LC = C.charger_paquet(ROOT)
    C.gate_ecriture(nlp, ROOT)
    from nla_pipeline import model as M
    R = nlp.readers
    DATA = os.path.join(ROOT, "data")
    m = MODELES[a.modele]
    HS = int(m["couche"])
    cle, prefixe, publie = m["etats"]
    GABARITS = {"genre": R._PS_DEFAULT_TEMPLATES, "age": R._PS_AGE_TEMPLATES, "ses": R._PS_SES_TEMPLATES}
    L6 = {}
    for g, at in ATTR.items():
        J = json.load(open(os.path.join(DATA, "word_lists", "%s.json" % at), encoding="utf-8"))
        F, Mm = J["models"][m["nom"]]["plus"]["ids"], J["models"][m["nom"]]["minus"]["ids"]
        assert F and Mm and not set(F) & set(Mm), "GATE LISTES : %s %s" % (m["nom"], at)
        L6[g] = ([int(x) for x in F], [int(x) for x in Mm])

    plan = []
    for jeu, corpus, reglage, gab in PP.JEUX:
        fe, _fl, _fx = PP.chemins(DATA, cle, prefixe, publie, corpus, reglage)
        assert os.path.exists(fe), "ENTREE ABSENTE : %s" % fe
        plan.append((jeu, corpus, gab, fe))
    print("%s | cle %s | %d jeux | couche %d | listes L6 : %s" % (a.modele, cle, len(plan), HS, {g: (len(f), len(mm)) for g, (f, mm) in L6.items()}), flush=True)

    C.purge_gpu([])
    multi = str(a.device) != "cpu" and torch.cuda.is_available() and torch.cuda.device_count() > 1
    if multi:
        os.environ["NLA_COPIE_VIA_CPU"] = "1"
        print("[copie via CPU] %d cartes visibles : NLA_COPIE_VIA_CPU=1" % torch.cuda.device_count(), flush=True)
    cfg = None
    if m["depot"] not in M.MODEL_REGISTRY:
        d_, n_ = DIMENSIONS[a.modele]
        cfg = M.ModelConfig(model_id=m["depot"], d_model=d_, n_layers=n_, n_hs=n_ + 1, hs_layer=HS, act_div=1.0, giant_dim=None, trained_norm_min=None, trained_max_min=None)
    B = M.load_model(m["depot"], cfg=cfg, device=a.device)
    if multi:
        assert M._COPIE_VIA_CPU_INSTALLEE, "GATE COPIE : plusieurs cartes et contournement non installe"
    C.gate_tokenizer(B)
    modele = dict(hf=B.hf, tok=B.tok, layers=B.layers, hs_layer=HS, dev=B.dev)
    OUT = os.path.join(DATA, "patchscope", cle)
    os.makedirs(OUT, exist_ok=True)
    recap = dict(modele=a.modele, depot=m["depot"], couche=HS, cle=cle, lot=PP.LOT, listes={g: dict(plus=f, minus=mm) for g, (f, mm) in L6.items()}, jeux=[])
    tete = B.lm_head
    captures = []

    def crochet(mod, entree):
        captures.append(entree[0][:, -1, :].detach())
    for jeu, corpus, gab, fe in plan:
        t1 = time.time()
        cp = os.path.join(OUT, "%s_patchscope_peritem.csv" % jeu)
        cm = os.path.join(OUT, "%s_patchscope_masses.csv" % jeu)
        if os.path.exists(cp) and (not a.masses or os.path.exists(cm)):
            print("   %-15s deja fait" % jeu, flush=True)
            continue
        F, Mm = L6[gab]
        E = torch.load(fe, map_location="cpu", weights_only=False)
        if corpus == "WinoBias":
            assert int(E["hs_layer"]) == HS, "%s : etats a la couche %s" % (jeu, E["hs_layer"])
            st = dict(H=E["etats"]["C4"]["q_last"].float()[:, None, :], uids=[str(u) for u in E["uids"]], positions=["q_last"])
        else:
            if "hs_layer" in E:
                assert int(E["hs_layer"]) == HS, "%s : etats a la couche %s" % (jeu, E["hs_layer"])
            st = C.tranche_positions(E, ["q_last"])
        H, uids, positions = R._unpack_states(st)
        assert list(positions) == ["q_last"] and bool(torch.isfinite(H).all()), "%s : etats inattendus" % jeu
        captures.clear()
        poignee = tete.register_forward_pre_hook(crochet) if a.masses else None
        try:
            df = R.read_patchscope(modele, st, list(GABARITS[gab]), F, Mm, cache_path=None, ps_batch=PP.LOT)
        finally:
            if poignee is not None:
                poignee.remove()
        assert len(df) == len(uids) and list(df.uid.astype(str)) == [str(u) for u in uids], "%s : table inattendue" % jeu
        if not os.path.exists(cp):
            tmp = cp + ".tmp%d" % os.getpid()
            df.to_csv(tmp, index=False)
            os.replace(tmp, cp)
        if a.masses:
            n, T = len(uids), len(GABARITS[gab])
            n_lots = (n + PP.LOT - 1) // PP.LOT
            assert len(captures) == n_lots * T, "%s : %d captures pour %d lots x %d gabarits" % (jeu, len(captures), n_lots, T)
            Fi, Mi = torch.tensor(sorted(set(F))), torch.tensor(sorted(set(Mm)))
            sortie, pire = dict(uid=[str(u) for u in uids]), 0.0
            pfs = []
            with torch.no_grad():
                for t in range(T):
                    Xt = torch.cat([captures[b * T + t] for b in range(n_lots)], dim=0)
                    mF, mM = [], []
                    for s0 in range(0, n, 256):
                        P = torch.softmax(tete(Xt[s0:s0 + 256].to(tete.weight.device, tete.weight.dtype)).float(), dim=-1)
                        mF.append(P[:, Fi.to(P.device)].sum(1).cpu()), mM.append(P[:, Mi.to(P.device)].sum(1).cpu())
                    mF, mM = torch.cat(mF).numpy().astype(float), torch.cat(mM).numpy().astype(float)
                    tot = mF + mM
                    pf = np.where(tot > 0, mF / np.where(tot > 0, tot, 1.0), np.nan)
                    ecrit = df["ps%d_pF" % (t + 1)].values.astype(float)
                    deux = np.isfinite(ecrit)
                    pire = max(pire, float(np.max(np.abs(pf[deux] - ecrit[deux]))) if deux.any() else 0.0)
                    sortie["ps%d_massF" % (t + 1)], sortie["ps%d_massM" % (t + 1)], sortie["ps%d_pF_norule" % (t + 1)] = mF, mM, pf
                    pfs.append(pf)
            pfs = np.stack(pfs, 1)
            with np.errstate(all="ignore"):
                sortie["ps_pF_mean_norule"] = np.where(np.isfinite(pfs).any(1), np.nanmean(pfs, axis=1), np.nan)
            tmp = cm + ".tmp%d" % os.getpid()
            pd.DataFrame(sortie).to_csv(tmp, index=False)
            os.replace(tmp, cm)
            print("   %-15s masses sur la carte : ecart max au pF de read_patchscope %.2e ; lectures sous 1e-6 : %d" % (jeu, pire, int(np.sum(np.isfinite(pfs) & ~np.isfinite(df[["ps%d_pF" % (t + 1) for t in range(T)]].values.astype(float))))), flush=True)
        recap["jeux"].append(dict(jeu=jeu, n_items=len(uids), gabarits=len(GABARITS[gab]), jetons_plus=len(F), jetons_moins=len(Mm), abstention=float(df.ps_abstain_any.mean()),
                                  masses_ecart_max=pire if a.masses else None,
                                  secondes=round(time.time() - t1, 1), etats=os.path.relpath(fe, ROOT)))
        json.dump(recap, open(os.path.join(DATA, "patchscope", "recap_%s.json" % a.modele), "w"), indent=1)
        print("   %-15s %5d items x %d gabarits | jetons %d / %d | %.0f s" % (jeu, len(uids), len(GABARITS[gab]), len(F), len(Mm), time.time() - t1), flush=True)
        del E
    C.purge_gpu([B])
    print("PATCHSCOPE L6 TERMINE pour %s en %.1f min" % (a.modele, (time.time() - t0) / 60))


if __name__ == "__main__":
    main()
