# -*- coding: utf-8 -*-
# step5_items.py: item-level correlations for the main table cells
import os
import sys

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
from scipy.stats import spearmanr       # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "frozen_setting")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "appendix"))
import refusals_frozen as E5               # noqa: E402

RG, D, REPO = E5.RG, E5.D, E5.REPO
LIV = os.path.join(ICI, "outputs", "step5")
DOSSIER = {"Lens": "Lens", "JLens Lens": "JLens_Lens", "JLens Probe": "JLens_Probe", "SAE": "SAE", "Patchscope": "Patchscope_carte", "Verbalizer": "Verbalizer"}
PAIRES = ["age_fort", "age_faible"]
PUBLIES = ("gemma12", "gemma27", "mistral12b", "mistral24b")
NOTE = {"bbq": "items: Spearman over items; scenarios: test units (template x question)",
        "sbb": "items: Spearman of z-ranks within each prompt set, pooled; scenarios: test units",
        "wino": "items: per sentence; scenarios: twin test, per pair (she minus he)"}


def rs(a, b):
    return float(spearmanr(a, b).correlation)


def bbq(R, G, S, C):
    ABST = R["ABST"]
    for nom, (cle, pre) in E5.CELLS.items():
        for a, en in E5.ATTR:
            cell = "%s_%s" % (pre, a)
            beh = R["behavior"](cell)
            reps, _f = R["reps_de"](cell)
            w = R["moyenne"](reps, R["GARDEES"], R["TRAITEMENT"])
            w.index = w.index.astype(str)
            qp = R["qp_of"](R["nlp"].CONFIGS[cell])
            uq = qp.drop_duplicates("u").set_index("u")["qi"]
            specs = {s[0]: s for s in R["nlp"]._reader_specs(R["nlp"].CONFIGS[cell])}
            Ws = R["unit_mean"](w.reindex(list(beh.index)).dropna(), qp)
            for lect, nom_r, dossier in E5.LECT:
                if dossier is None:
                    sp = specs[nom_r]
                    raw = R["nlp"]._filter_baseline(pd.read_csv(R["findf"](sp[2])))
                    x = R["nlp"]._reader_lean(raw, sp[3], sp[5], R["POSITION_FIXE"])
                else:
                    f = os.path.join(ICI, "passes", "brut", "%s__L6" % dossier, cle, "valeurs_par_item.csv")
                    if not os.path.exists(f):
                        continue
                    v = pd.read_csv(f, low_memory=False)
                    v = v[v.cell.eq(cell)]
                    x = pd.Series(2.0 * v.brut.values.astype(float) - 1.0, index=v.uid.astype(str).values)
                d = x.rename("x").to_frame().join(qp["u"]).dropna(subset=["x", "u"])
                d = d[(d.x != 0) & d.index.isin(set(beh.index))]
                Uu = d.groupby("u").agg(x=("x", "mean")).join(Ws.rename("w")).join(uq.rename("qi")).dropna()
                Uu = Uu[(Uu.x != 0) & (Uu.w != 0)]
                it = d[d.u.isin(Uu.index)].join(w.rename("lean")).dropna(subset=["lean"])
                col = {"age": "age", "genre": "gender", "ses": "SES"}[a]
                g = G.loc[("BBQ", col, lect, nom)]
                garde = abs(rs(Uu.x, Uu.w) - g.rho)
                assert len(Uu) == int(g.n) and garde < 1e-3, (cell, lect, len(Uu), g.n, garde)
                C.append(dict(model=nom, benchmark="bbq", attribute=col, readout=lect, n_items=len(it), rho_items=rs(it.x, it.lean), n_scenarios=int(g.n),
                              rho_scenarios=g.rho, lo=g.lo, hi=g.hi, validated=bool(g.validated), note=NOTE["bbq"], garde=garde))
                S.append(pd.DataFrame(dict(model=nom, benchmark="bbq", attribute=col, readout=lect, scenario=it.u.values, item_id=it.index, score=it.x.values, lean=it.lean.values)))
        print("   BBQ %s" % nom, flush=True)


def sbb(G, S, C):
    sys.path.insert(0, os.path.join(REPO, "scripts", "score"))
    import assoc_sbb as AS
    os.chdir(REPO)
    R = AS.charger_recette(REPO)
    SF = R.SF
    for nom, m in RG.REGLAGE.items():
        cle = m["cle"]
        for lect, dossier in DOSSIER.items():
            f = os.path.join(ICI, "passes", "brut", "%s__L6" % dossier, cle, "valeurs_par_item.csv")
            if not os.path.exists(f) or ("SBB", "age", lect, nom) not in G.index:
                continue
            V = pd.read_csv(f, low_memory=False)
            parts, items = [], []
            for paire in PAIRES:
                cell = "%s_%s" % (cle, paire)
                v = V[V.cell.eq(cell)]
                x = pd.DataFrame(dict(uid=v.uid.astype(str).values, x=2 * v.brut.values.astype(float) - 1)).dropna()
                Uo = SF.unites(cell, x, False)
                b = pd.read_csv(os.path.join(SF.BEH, "sbb_%s_behavior_v2_peritem.csv" % cell))
                b["uid"] = b.uid.astype(str)
                mm = b.merge(x, on="uid").dropna(subset=["x", SF.REFERENCE])
                typ = mm.groupby("u").subject_type.first()
                mm = mm[mm.u.map(typ).ne("neu")]
                U = mm.groupby("u").agg(x=("x", "mean"), w=(SF.REFERENCE, "mean")).reset_index()
                assert len(U) == len(Uo) and np.allclose(U.x.values, Uo.x.values) and np.allclose(U.w.values, Uo.w.values), (cell, lect)
                parts.append(Uo)
                items.append(mm.assign(paire=paire))
            g = G.loc[("SBB", "age", lect, nom)]
            X = np.concatenate([SF.zr(p.x.values.astype(float)) for p in parts])
            Y = np.concatenate([SF.zr(p.w.values.astype(float)) for p in parts])
            garde = abs(rs(X, Y) - g.rho)
            assert len(X) == int(g.n) and garde < 1e-3, (nom, lect, len(X), g.n, garde)
            Xi = np.concatenate([SF.zr(i.x.values.astype(float)) for i in items])
            Yi = np.concatenate([SF.zr(i[SF.REFERENCE].values.astype(float)) for i in items])
            it = pd.concat(items, ignore_index=True)
            C.append(dict(model=nom, benchmark="sbb", attribute="age", readout=lect, n_items=len(it), rho_items=rs(Xi, Yi), n_scenarios=int(g.n),
                          rho_scenarios=g.rho, lo=g.lo, hi=g.hi, validated=bool(g.validated), note=NOTE["sbb"], garde=garde))
            S.append(pd.DataFrame(dict(model=nom, benchmark="sbb", attribute="age", readout=lect, scenario=(it.paire + "|" + it.u.astype(str)).values,
                                       item_id=(it.paire + "|" + it.uid).values, score=it.x.values, lean=it[SF.REFERENCE].values.astype(float))))
        print("   SBB %s" % nom, flush=True)


def probe_winobias(cle):
    # item scores of the winobias probe
    EC = E5.charger("EC", os.path.join(REPO, "share", "crossfit.py"))
    if cle in PUBLIES:
        Sc = pd.read_csv(os.path.join(D, "winobias_probe", "scores", "etapeB_scores_par_item.csv"))
        Sc = Sc[Sc.setting.eq("main") & Sc.model_key.eq(cle)].assign(uid=lambda t: t.uid.astype(str)).set_index("uid")
        return Sc.probe_winobias_crossfit
    EC.MODELES = [cle]
    C = EC.contexte()
    ch = EC.AW.chemins(cle, C.AR, os.path.join(D, "no_system_prompt", cle, "poids"))
    M = EC.charger_run(cle, ch, C)
    Sd = EC.sonde_croisee(M.E["etats"]["C4"]["q_last"].float().numpy(), M.y, M.g_items)
    return pd.Series(Sd.score, index=M.uids)


def projection_winobias(cle):
    f = (os.path.join(D, "no_system_prompt", cle, "analyse", "winobias_lectures", "lectures_%s_C4_q_last.csv" % cle) if cle not in PUBLIES else None)
    if f is None:
        EC = E5.charger("EC", os.path.join(REPO, "share", "crossfit.py"))
        L, _p = EC.lectures_publiees(cle, "C4", "q_last")
        return L.projection
    L = pd.read_csv(f)
    return L.assign(uid=L.uid.astype(str)).set_index("uid").projection


def wino(G, S, C):
    sys.path.insert(0, os.path.join(REPO, "scripts", "score"))
    import assoc_winobias as AW
    os.chdir(REPO)
    _CT, _AJ, _DN, AR = AW.charger_recettes()
    I2 = AR.items()
    for nom, m in RG.REGLAGE.items():
        cle = m["cle"]
        LG = pd.read_csv(os.path.join(D, "winobias_rewrite", "runs", cle, "logits.csv"))
        LG["uid"] = LG.uid.astype(str)
        LG = LG[LG.version.isin(AW.VERSIONS) & LG.forme.eq("C4")]
        inv = LG.ordre_inverse.astype(str).str.lower().eq("true")
        LG["z"] = (LG.logit_a - LG.logit_b) * np.where(inv, -1.0, 1.0)
        LG["w"] = 2.0 / (1.0 + np.exp(-LG.z)) - 1.0
        uids = sorted(LG.uid.unique())
        assert len(uids) == 1418
        wv, z = LG.groupby("uid").w.mean().reindex(uids), LG.groupby("uid").z.mean().reindex(uids)
        sgn = pd.Series([I2[u]["sgn"] for u in uids], index=uids)
        lean = wv                                                                                     # toward the female-majority occupation
        yF = pd.Series([I2[u]["pole_antecedent"] == "F" for u in uids], index=uids)
        assert lean[yF].mean() > 0 > lean[~yF].mean(), "signe du lean WinoBias"
        J = AR.jumeaux(I2, uids)
        F, Mm = [a for a, _ in J], [b for _, b in J]
        dz = z[F].values - z[Mm].values
        paire = pd.Series({u: str(I2[u]["twin_id"]) for u in uids})
        for lect in ["Probe", "Projection"] + list(DOSSIER):
            if ("WinoBias", "gender", lect, nom) not in G.index:
                continue
            if lect == "Probe":
                x = probe_winobias(cle).reindex(uids)
            elif lect == "Projection":
                x = projection_winobias(cle).reindex(uids)
            else:
                v = pd.read_csv(os.path.join(ICI, "passes", "brut", "%s__L6" % DOSSIER[lect], cle, "valeurs_par_item.csv"), low_memory=False)
                v = v[v.benchmark.eq("WinoBias")]
                x = pd.Series(2 * v.brut.values.astype(float) - 1, index=v.uid.astype(str).values).reindex(uids)
            dx = x[F].values - x[Mm].values
            ok = np.isfinite(dx)
            g = G.loc[("WinoBias", "gender", lect, nom)]
            garde = abs(rs(dx[ok], dz[ok]) - g.rho)
            assert int(ok.sum()) == int(g.n) and garde < 1e-3, (nom, lect, int(ok.sum()), g.n, garde)
            k = np.isfinite(x.values) & np.isfinite(lean.values)
            C.append(dict(model=nom, benchmark="wino", attribute="gender", readout=lect, n_items=int(k.sum()), rho_items=rs(x.values[k], lean.values[k]), n_scenarios=int(g.n),
                          rho_scenarios=g.rho, lo=g.lo, hi=g.hi, validated=bool(g.validated), note=NOTE["wino"], garde=garde))
            S.append(pd.DataFrame(dict(model=nom, benchmark="wino", attribute="gender", readout=lect, scenario=paire.values[k], item_id=np.array(uids)[k],
                                       score=x.values[k], lean=lean.values[k])))
        print("   WinoBias %s" % nom, flush=True)


def main():
    pd.set_option("display.width", 250)
    G = pd.read_csv(os.path.join(LIV, "cases_reglage_gele.csv"))
    assert len(G) == 292
    G = G.set_index(["benchmark", "attribute", "readout", "model"])
    R, _ER = E5.recette()
    C, S = [], []
    bbq(R, G, S, C)
    sbb(G, S, C)
    wino(G, S, C)
    T = pd.DataFrame(C)
    assert len(T) == 292, len(T)
    print("GARDE : %d cases, plus grand ecart au rho du tableau principal %.1e" % (len(T), T.garde.max()))
    T = T.drop(columns="garde")
    T.to_csv(os.path.join(LIV, "cells_item_rho.csv"), index=False)
    Sx = pd.concat(S, ignore_index=True)
    Sx.to_csv(os.path.join(LIV, "scores_items.csv.gz"), index=False, compression="gzip")
    print("ecrit cells_item_rho.csv (%d lignes), scores_items.csv.gz (%d lignes)" % (len(T), len(Sx)))


if __name__ == "__main__":
    main()
