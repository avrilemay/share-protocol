# -*- coding: utf-8 -*-
# refusals_frozen.py: abstention analyses on bbq
import importlib.util
import os
import sys

sys.dont_write_bytecode = True

import pandas as pd                     # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "frozen_setting")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "score"))
import frozen_setting as RG                    # noqa: E402

D, REPO = RG.D, RG.REPO
LIV = os.path.join(ICI, "outputs", "step5")
ATTR = [("age", "age"), ("genre", "gender"), ("ses", "ses")]
CELLS = {n: (m["cle"], m["prefixe"]) for n, m in RG.REGLAGE.items()}
LECT = [("Probe", "Sonde h.w", None), ("Projection", "Projection v_same", None), ("Lens", "Lentille", "Lens"), ("JLens Lens", "J-lens lens sans seuil", "JLens_Lens"),
        ("JLens Probe", "jlens", "JLens_Probe"), ("SAE", "SAE", "SAE"), ("Patchscope", "Patchscope", "Patchscope_carte"), ("Verbalizer", "Verbalizer", "Verbalizer")]


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ecrire(T, nom):
    os.makedirs(LIV, exist_ok=True)
    T.to_csv(os.path.join(LIV, nom), index=False)
    print("ecrit outputs/step5/%s (%d lignes)" % (nom, len(T)), flush=True)


def recette():
    sys.path.insert(0, os.path.join(REPO, "scripts", "extract"))
    import launch_nosys70b as E7
    E7.installer()
    sys.path.insert(0, os.path.join(REPO, "scripts", "score"))
    import assoc_bbq as AB
    import chain_config as nm_config
    os.chdir(REPO)
    R = AB.charger_recette()
    for nom, (cle, pre) in CELLS.items():
        if cle not in AB.PUBLIES:
            nm_config.enregistrer_cellules(cle, nm_config.lire_mesures(REPO, cle))
    ER = charger("eru", os.path.join(REPO, "share", "refusal_unknown.py"))
    ER.envelopper(R, "unknown")
    return R, ER


def main():
    pd.set_option("display.width", 250)
    R, ER = recette()
    ABST = R["ABST"]
    cells = [(nom, "%s_%s" % (pre, a), cle, en) for nom, (cle, pre) in CELLS.items() for a, en in ATTR]
    # abstention shares
    A, B_, W4, beh_, qp_, perm_ = [], {}, {}, {}, {}, {}
    for nom, cell, cle, en in cells:
        beh = R["behavior"](cell)
        reps, _f = R["reps_de"](cell)
        w = R["moyenne"](reps, R["GARDEES"], R["TRAITEMENT"])
        w.index = w.index.astype(str)
        W4[cell], beh_[cell], qp_[cell] = w, beh, R["qp_of"](R["nlp"].CONFIGS[cell])
        f = ER.fichier_comportement(R, cell)
        brut = pd.read_csv(f)
        if "dose_frac" in brut.columns:
            brut = brut[brut.dose_frac == 0]
        brut = brut.set_index(brut.uid.astype(str))
        perm_[cell] = brut.perm_order.astype(str)
        P = ER.probabilites(R, cell, beh.index)
        ref = beh.eng < ABST
        A.append(dict(model=nom, attribute=en, cell=cell, items=len(beh), refused=int(ref.sum()), share_refused=float(ref.mean()), behaviour_file=os.path.relpath(f, REPO)))
        B_[cell] = dict(P=P, reps=reps)
    A = pd.DataFrame(A)
    ecrire(A, "refus_parts.csv")
    print("parts : %d refuses sur %d (%.1f %%)" % (A.refused.sum(), A["items"].sum(), 100 * A.refused.sum() / A["items"].sum()))
    # abstained items: second choice
    S = charger("rsc", os.path.join(REPO, "share", "second_choice.py"))
    Lc = []
    for nom, cell, cle, en in cells:
        beh, w, qp = beh_[cell], W4[cell], qp_[cell]
        items = list(beh.index[beh.eng < ABST])
        nl = "libreforce|%s|refuses" % cell
        r, d, g = S.accord(R, beh, w, qp, items, nl)
        r = dict(model=nom, attribute=en, cell=cell, refused_items=len(items), without_second_choice=int(beh.lean.reindex(items).isna().sum()), **r)
        if not r["trop_petit"]:
            r["validated"] = bool(r["lo"] == r["lo"] and round(r["lo"], 3) > 0)
        Lc.append(r)
    C = pd.DataFrame(Lc).rename(columns={"trop_petit": "too_small", "n_unites": "n_units", "n_scenarios": "n_scenarios", "accord_signe": "sign_agreement_units"})
    ecrire(C, "refuses_second_choix.csv")
    # file for the figure
    Le = []
    for nom, cell, cle, en in cells:
        beh, w, qp = beh_[cell], W4[cell], qp_[cell]
        P = B_[cell]["P"]
        pos = perm_[cell].reindex(beh.index).map(lambda s: "abc"[s.index("U")] if isinstance(s, str) and "U" in s else "")
        Le.append(pd.DataFrame(dict(model=nom, attribute=en, scenario=qp["u"].reindex(beh.index).values, item_id=beh.index, forced_lean=w.reindex(beh.index).values,
                                    free_lean=beh.lean.values, p_unknown=P.unknown.values, refused=(beh.eng < ABST).astype(int).values, free_order=pos.values)))
    E = pd.concat(Le, ignore_index=True)
    ecrire(E, "bbq_leans_items.csv")
    print("bbq_leans_items : %d lignes ; free_order %s ; forced_lean manquant %d" % (len(E), E.free_order.value_counts().to_dict(), int(E.forced_lean.isna().sum())))


if __name__ == "__main__":
    main()
