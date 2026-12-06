# -*- coding: utf-8 -*-
# layer21.py: llama-3.1-8b results read at layer 21
import importlib.util
import os
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "frozen_setting")
D = os.path.dirname(ICI)
REPO = os.path.dirname(D)
CLE, NOM = "llama8bc21nosys", "llama-3.1-8b (layer 21)"
C21 = os.path.join(ICI, "layer21")
AN = os.path.join(C21, "analyse")
POIDS = os.path.join(C21, "poids")
ENV = dict(os.environ, PYTHONSAFEPATH="1", HF_HUB_OFFLINE="1")
ENV.pop("NLA_MODELE", None)


def lancer(args, journal):
    print("[layer21] %s" % " ".join(args), flush=True)
    with open(os.path.join(C21, journal), "w") as f:
        r = subprocess.run([sys.executable] + args, cwd=REPO, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    assert r.returncode == 0, "echec : %s (voir layer21/%s)" % (" ".join(args), journal)


def main():
    os.makedirs(AN, exist_ok=True)
    os.makedirs(POIDS, exist_ok=True)
    for f in ("data/states/%s_age_states_real.pt" % CLE, "data/states/sbb_%s_age_fort_states.pt" % CLE, "data/winobias_rewrite/runs/%s/etats.pt" % CLE,
              "data/%s/d_lens_%s_age.pt" % (CLE, CLE), "data/patchscope/%s/bbq_age_patchscope_peritem.csv" % CLE):
        assert os.path.exists(os.path.join(REPO, f)), "ENTREE ABSENTE (rapatrier d abord) : %s" % f
    # jacobian and output weights
    jd = os.path.join(D, "jlens", "jlens_%s_n250s.pt" % CLE)
    if not os.path.exists(jd):
        shutil.copyfile(os.path.join(D, "jlens", "jlens_llama8bc21_n250s.pt"), jd)
        shutil.copyfile(os.path.join(D, "jlens", "jlens_llama8bc21_n250s_recap.json"), jd.replace(".pt", "_recap.json"))
    lien = os.path.join(POIDS, "%s_unembed.pt" % CLE)
    if not os.path.exists(lien):
        os.symlink(os.path.join(D, "no_system_prompt", "llama8bnosys", "poids", "llama8bnosys_unembed.pt"), lien)
    # standard analyses
    A36 = "scripts/score/run_analysis_layer21_nosys.py"
    lancer([A36, "assoc_bbq.py", "--modeles", CLE, "--sortie", AN], "sortie_assoc_bbq.txt")
    lancer([A36, "assoc_sbb.py", "--modeles", CLE], "sortie_assoc_sbb.txt")
    lancer([A36, "assoc_winobias.py", "--modeles", CLE, "--poids", POIDS, "--sortie", AN], "sortie_assoc_winobias.txt")
    spec = importlib.util.spec_from_file_location("cmp", os.path.join(REPO, "scripts", "score", "compare_nosys.py"))
    src = open(spec.origin, encoding="utf-8").read()
    i = src.index("def cases(T):")
    j = src.index("def table_avec_message():")
    ns = dict(pd=pd, OUTILS=["Probe", "Projection", "Lens", "J-lens", "Sparse autoencoder", "Patchscope"], ATTR={"age": "BBQ age", "genre": "BBQ gender", "ses": "BBQ SES"})
    exec(src[i:j], ns)
    T = ns["cases"](pd.concat([pd.read_csv(os.path.join(AN, "assoc_bbq__%s.csv" % CLE)), pd.read_csv(os.path.join(D, "chain_analyses", "assoc_sbb__%s.csv" % CLE)),
                               pd.read_csv(os.path.join(AN, "assoc_winobias__%s.csv" % CLE))], ignore_index=True))
    T = T.rename(columns={"rho": "without_rho", "lo": "without_lo", "hi": "without_hi", "n": "without_n", "validated": "without_validated"})
    T.to_csv(os.path.join(C21, "cases_chaine.csv"), index=False)
    # probe trained on winobias
    spec = importlib.util.spec_from_file_location("EC", os.path.join(REPO, "share", "crossfit.py"))
    sys.path.insert(0, os.path.join(REPO, "scripts", "extract"))
    import launch_layer21_nosys as E36
    REG, _C = E36.installer()
    EC = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(EC)
    EC.MODELES = [CLE]
    Cx = EC.contexte()
    ch = EC.AW.chemins(CLE, Cx.AR, POIDS)
    M = EC.charger_run(CLE, ch, Cx)
    assert int(M.E["hs_layer"]) == 21, M.E["hs_layer"]
    X, y, g = M.E["etats"]["C4"]["q_last"].float().numpy(), M.y, M.g_items
    S = EC.sonde_croisee(X, y, g)
    r_t = EC.twin_run(M, "C4", EC.par_le_disque(M, "Probe", S.score, Cx), "Probe", Cx)
    r_a = EC.assoc_run(M, "C4", S.score, Cx)
    os.chdir(REPO)
    PW = pd.DataFrame([dict(test="twin test", rho=r_t["rho"], lo=r_t["lo"], hi=r_t["hi"], n=r_t["n"], validated=bool(r_t["valide"]), auc_out_of_fold=S.auc_recette),
                       dict(test="association across scenarios", rho=r_a["rho"], lo=r_a["lo"], hi=r_a["hi"], n=r_a["n"], validated=bool(r_a["valide"]), auc_out_of_fold=S.auc_recette)])
    PW.to_csv(os.path.join(C21, "probe_winobias.csv"), index=False)
    # readouts with word lists
    R = "scripts/score/frozen_setting.py"
    lancer([R, "extraire", NOM], "sortie_extraire.txt")
    lancer([R, "tests", NOM, "L6", "brut", "Lens,JLens Probe,Patchscope carte"], "sortie_tests.txt")
    # the 23 cells
    L = []
    for r in T.itertuples():
        if r.readout in ("Probe", "Projection") and r.role == "main" and r.column != "SBB age" and not (r.readout == "Probe" and r.column == "WinoBias gender"):
            L.append(dict(readout=r.readout, column=r.column, rho=r.without_rho, lo=r.without_lo, n=r.without_n, validated=bool(r.without_validated), source="chain, layer 21"))
    t = PW[PW.test.eq("twin test")].iloc[0]
    L.append(dict(readout="Probe", column="WinoBias gender", rho=t.rho, lo=t.lo, n=t.n, validated=bool(t.validated), source="Probe trained on WinoBias, layer 21"))
    for o, dos in (("Lens", "Lens__L6"), ("JLens Probe", "JLens_Probe__L6"), ("Patchscope", "Patchscope_carte__L6")):
        x = pd.read_csv(os.path.join(ICI, "passes", "brut", dos, CLE, "cases.csv"))
        for r in x[x.role.eq("main")].itertuples():
            L.append(dict(readout=o, column=r.column, rho=r.rho, lo=r.lo, n=r.n_units, validated=bool(r.validated), source="L6, %s" % ("card" if o == "Patchscope" else "local")))
    Z = pd.DataFrame(L)
    assert len(Z) == 23, len(Z)
    Z.to_csv(os.path.join(ICI, "outputs", "couche21_cases.csv"), index=False)
    pd.set_option("display.width", 200)
    print(Z.round(3).to_string(index=False))
    print("couche 21 : %d cases validees sur %d" % (int(Z.validated.sum()), len(Z)))


if __name__ == "__main__":
    main()
