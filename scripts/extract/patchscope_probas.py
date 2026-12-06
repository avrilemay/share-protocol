#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# patchscope_probas.py: rerun patchscope and keep the full vocabulary output
import os
import sys

sys.dont_write_bytecode = True
DIMENSIONS = {"gemma-3-27b": (5376, 62), "qwen-2.5-14b": (5120, 48), "qwen-2.5-32b": (5120, 64), "llama-3.1-8b": (4096, 32), "llama-3.3-70b": (8192, 80),
              "mistral-small-24b": (5120, 40), "mistral-nemo-12b": (5120, 40)}      # width, number of blocks
JEUX = [("bbq_age", "BBQ", "age", "age"), ("bbq_genre", "BBQ", "genre", "genre"), ("bbq_ses", "BBQ", "ses", "ses"),
        ("sbb_age_fort", "SBB", "age_fort", "age"), ("sbb_age_faible", "SBB", "age_faible", "age"), ("winobias", "WinoBias", "C4", "genre")]
LOT = 16                                 # default batch size


def chemins(data, cle, prefixe, publie, corpus, reglage):
    # input paths of one set
    eo = os.path.join(data, "token_sets")
    if corpus == "BBQ":
        cell = "%s_%s" % (prefixe, reglage)
        etats = os.path.join(data, "states", "%s_states_real.pt" % cell)
        listes = os.path.join(eo, "bbq", "%s_fin%s" % (cell, "" if cell == "qwen_genre" else "_forcee"), "sous_espaces.pt") if publie else os.path.join(data, cle, "d_lens_%s.pt" % cell)
        existant = os.path.join(data, "readers", "%s_patchscope_peritem.csv" % cell)
    elif corpus == "SBB":
        etats = os.path.join(data, "states", "sbb_%s_%s_states.pt" % (cle, reglage))
        listes = os.path.join(eo, "sbb", "%s_%s_fin_forcee" % (cle, reglage), "sous_espaces.pt") if publie else os.path.join(data, cle, "d_lens_sbb_%s.pt" % reglage)
        existant = os.path.join(data, "readers", "sbb_%s_%s_patchscope_peritem.csv" % (cle, reglage))
    else:
        etats = os.path.join(data, "winobias_rewrite", "runs", cle, "etats.pt")
        listes = os.path.join(eo, "winobias", "%s_fin%s" % (cle, "" if cle == "qwen" else "_forcee"), "sous_espaces.pt") if publie else os.path.join(data, cle, "d_lens_winobias.pt")
        existant = os.path.join(data, "winobias_rewrite", "runs", cle, "patchscope.csv")
    return etats, listes, existant
