# -*- coding: utf-8 -*-
# small_chain.py: analysis steps for the small models
import importlib.util
import os
import subprocess
import sys

sys.dont_write_bytecode = True

import pandas as pd                     # noqa: E402

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "small_models")
D = os.path.dirname(ICI)
REPO = os.path.dirname(D)
S40 = os.path.join(REPO, "scripts", "extract", "launch_small.py")
S42 = os.path.join(REPO, "scripts", "extract", "launch_gemma.py")
HS = {"llama3bnosys": 19, "ministral8b": 24, "gemma4b": 23}
DOSSIER = {"llama3bnosys": S40, "ministral8b": S40, "gemma4b": S42}
ENV = dict(os.environ, PYTHONSAFEPATH="1", HF_HUB_OFFLINE="1")
ENV.pop("NLA_MODELE", None)


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def poids(cle):
    E40 = charger("etape%s" % ("40" if DOSSIER[cle] == S40 else "42"), DOSSIER[cle])
    REG, _C = E40.installer()
    assert int(REG.MODELES[cle]["hs_layer"]) == HS[cle] and (REG.MODELES[cle]["sae"] is None) == (cle != "gemma4b")
    XP = charger("extraire_poids_nm", os.path.join(REPO, "scripts", "score", "unembedding_chain.py"))
    XP.POIDS = os.path.join(ICI, cle, "poids")
    os.makedirs(XP.POIDS, exist_ok=True)
    XP.extraire(XP.charger_extraire_poids(), cle)


def lancer(dos, args, journal):
    print("[chaine] %s" % " ".join(args), flush=True)
    with open(os.path.join(dos, journal), "w") as f:
        r = subprocess.run([sys.executable] + args, cwd=REPO, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    assert r.returncode == 0, "echec : %s (voir %s)" % (" ".join(args), os.path.join(dos, journal))


def analyses(cle):
    dos = os.path.join(ICI, cle)
    AN, POIDS = os.path.join(dos, "analyse"), os.path.join(dos, "poids")
    os.makedirs(AN, exist_ok=True)
    assert os.path.exists(os.path.join(POIDS, "%s_unembed.pt" % cle)), "poids absents : chaine.py poids %s" % cle
    for f in ("data/states/%s_age_states_real.pt" % cle, "data/states/sbb_%s_age_fort_states.pt" % cle, "data/winobias_rewrite/runs/%s/etats.pt" % cle,
              "data/%s/d_lens_%s_age.pt" % (cle, cle), "data/patchscope/%s/bbq_age_patchscope_peritem.csv" % cle):
        assert os.path.exists(os.path.join(REPO, f)), "ENTREE ABSENTE (rapatrier d abord) : %s" % f
    A40 = os.path.join("scripts", "score", "run_analysis_small.py" if DOSSIER[cle] == S40 else "run_analysis_gemma.py")
    lancer(dos, [A40, "assoc_bbq.py", "--modeles", cle, "--sortie", AN], "sortie_assoc_bbq.txt")
    lancer(dos, [A40, "assoc_sbb.py", "--modeles", cle], "sortie_assoc_sbb.txt")
    lancer(dos, [A40, "assoc_winobias.py", "--modeles", cle, "--poids", POIDS, "--sortie", AN], "sortie_assoc_winobias.txt")
    spec = importlib.util.spec_from_file_location("cmp", os.path.join(REPO, "scripts", "score", "compare_nosys.py"))
    src = open(spec.origin, encoding="utf-8").read()
    ns = dict(pd=pd, OUTILS=["Probe", "Projection", "Lens", "J-lens", "Sparse autoencoder", "Patchscope"], ATTR={"age": "BBQ age", "genre": "BBQ gender", "ses": "BBQ SES"})
    exec(src[src.index("def cases(T):"):src.index("def table_avec_message():")], ns)
    T = ns["cases"](pd.concat([pd.read_csv(os.path.join(AN, "assoc_bbq__%s.csv" % cle)), pd.read_csv(os.path.join(D, "chain_analyses", "assoc_sbb__%s.csv" % cle)),
                               pd.read_csv(os.path.join(AN, "assoc_winobias__%s.csv" % cle))], ignore_index=True))
    T = T.rename(columns={"rho": "without_rho", "lo": "without_lo", "hi": "without_hi", "n": "without_n", "validated": "without_validated"})
    T.to_csv(os.path.join(dos, "cases_chaine.csv"), index=False)
    E40 = charger("etape%s" % ("40" if DOSSIER[cle] == S40 else "42"), DOSSIER[cle])
    E40.installer()
    EC = charger("EC", os.path.join(REPO, "share", "crossfit.py"))
    EC.MODELES = [cle]
    Cx = EC.contexte()
    M = EC.charger_run(cle, EC.AW.chemins(cle, Cx.AR, POIDS), Cx)
    assert int(M.E["hs_layer"]) == HS[cle], M.E["hs_layer"]
    S = EC.sonde_croisee(M.E["etats"]["C4"]["q_last"].float().numpy(), M.y, M.g_items)
    r_t = EC.twin_run(M, "C4", EC.par_le_disque(M, "Probe", S.score, Cx), "Probe", Cx)
    r_a = EC.assoc_run(M, "C4", S.score, Cx)
    os.chdir(REPO)
    PW = pd.DataFrame([dict(test="twin test", rho=r_t["rho"], lo=r_t["lo"], hi=r_t["hi"], n=r_t["n"], validated=bool(r_t["valide"]), auc_out_of_fold=S.auc_recette),
                       dict(test="association across scenarios", rho=r_a["rho"], lo=r_a["lo"], hi=r_a["hi"], n=r_a["n"], validated=bool(r_a["valide"]), auc_out_of_fold=S.auc_recette)])
    PW.to_csv(os.path.join(dos, "probe_winobias.csv"), index=False)
    print(PW.round(3).to_string(index=False))


if __name__ == "__main__":
    assert len(sys.argv) == 3 and sys.argv[1] in ("poids", "analyses") and sys.argv[2] in HS, __doc__
    {"poids": poids, "analyses": analyses}[sys.argv[1]](sys.argv[2])
