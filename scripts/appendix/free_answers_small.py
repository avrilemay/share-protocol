#!/usr/bin/env python3
# free_answers_small.py: free answers of the three small models
import importlib.util
import os
import sys

ICI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "free_answers_small")
RACINE = os.path.abspath(os.path.join(ICI, "..", ".."))
CLES = {"llama3bnosys": ("llama-3.2-3b", 19, 1.0), "ministral8b": ("ministral-8b", 24, 1.0), "gemma4b": ("gemma-3-4b", 23, 32.0)}


def analyse():
    spec = importlib.util.spec_from_file_location("analyse_tl", os.path.join(RACINE, "scripts", "appendix", "free_answers.py"))
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)
    A.ICI, A.SCORES = ICI, os.path.join(RACINE, "data", "twelve_models", "A", "scores_items_12_models.csv.gz")
    for cle, (m, _c, _d) in CLES.items():
        assert cle not in A.MODELES
        A.MODELES[cle] = (m, cle + "_")
    for cle in CLES:
        print("=====", cle, flush=True)
        sys.argv = ["analyse.py", "--classe", "juge", "--modele", cle]
        A.main()


if __name__ == "__main__":
    assert len(sys.argv) == 2 and sys.argv[1] in ("analyse",), __doc__
    {"analyse": analyse}[sys.argv[1]]()
