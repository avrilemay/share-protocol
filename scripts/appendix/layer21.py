# -*- coding: utf-8 -*-
# layer21.py: llama-3.1-8b results read at layer 21
import os
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True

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
    # probe and projection, template or occupation pair left out
    HP = "scripts/score/heldout_probe_projection.py"
    for b in ("bbq", "wino"):
        lancer([HP, b, "llama-3.1-8b-c21"], "sortie_heldout_%s.txt" % b)
    # readouts with word lists
    R = "scripts/score/frozen_setting.py"
    lancer([R, "extraire", NOM], "sortie_extraire.txt")
    lancer([R, "tests", NOM, "L6", "brut", "Lens,JLens Lens,JLens Probe,Patchscope carte"], "sortie_tests.txt")
    # the 28 tests
    L = []
    for b in ("bbq", "wino"):
        for r in pd.read_csv(os.path.join(D, "heldout", "%s_%s_cells.csv" % (CLE, b))).itertuples():
            L.append(dict(readout=r.readout, column="%s %s" % (r.benchmark, r.attribute), rho=r.rho, lo=r.lo, n=r.n, validated=bool(r.validated), source="held out"))
    for o, dos in (("Lens", "Lens__L6"), ("JLens Lens", "JLens_Lens__L6"), ("JLens Probe", "JLens_Probe__L6"), ("Patchscope", "Patchscope_carte__L6")):
        x = pd.read_csv(os.path.join(ICI, "passes", "brut", dos, CLE, "cases.csv"))
        for r in x[x.role.eq("main")].itertuples():
            L.append(dict(readout=o, column=r.column, rho=r.rho, lo=r.lo, n=r.n_units, validated=bool(r.validated), source="L6, %s" % ("card" if o == "Patchscope" else "local")))
    Z = pd.DataFrame(L)
    assert len(Z) == 28, len(Z)
    Z.to_csv(os.path.join(ICI, "outputs", "couche21_cases.csv"), index=False)
    pd.set_option("display.width", 200)
    print(Z.round(3).to_string(index=False))
    print("couche 21 : %d cases validees sur %d" % (int(Z.validated.sum()), len(Z)))


if __name__ == "__main__":
    main()
