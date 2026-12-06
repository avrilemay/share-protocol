# -*- coding: utf-8 -*-
# frozen_setting_small.py: run frozen_setting.py for the small models
import importlib.util
import os
import sys

sys.dont_write_bytecode = True

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "small_models")
D = os.path.dirname(ICI)
REPO = os.path.dirname(D)


def charger(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def entree(cle, tok):
    return dict(cle=cle, tok=tok, prefixe=cle, publie=False,
                poids=os.path.join(ICI, cle, "poids", "%s_unembed.pt" % cle),
                jlens=os.path.join(D, "jlens", "jlens_%s_n250s.pt" % cle),
                analyse=os.path.join(ICI, cle, "analyse"),
                cases_chaine=os.path.join(ICI, cle, "cases_chaine.csv"))


PETITS = {"llama-3.2-3b": entree("llama3bnosys", "llama8b"), "ministral-8b": entree("ministral8b", "mistral12b"),
          "gemma-3-4b": entree("gemma4b", "gemma12")}      # same tokenizer as gemma-3-12b

RG = charger("reglage", os.path.join(REPO, "scripts", "score", "frozen_setting.py"))
E40 = charger("etape40", os.path.join(REPO, "scripts", "extract", "launch_small.py"))
E42 = charger("etape42", os.path.join(REPO, "scripts", "extract", "launch_gemma.py"))
assert not set(PETITS) & set(RG.REGLAGE_ETENDU)
RG.REGLAGE_ETENDU.update(PETITS)
RG.SAE = RG.SAE + ["gemma-3-4b"]                  # has a sparse autoencoder
_installer = RG.installer


def installer(m):
    if m["cle"] in E40.MODELES:
        E40.installer()
    if m["cle"] in E42.MODELES:
        E42.installer()
    return _installer(m)


RG.installer = installer

if __name__ == "__main__":
    RG.main()
