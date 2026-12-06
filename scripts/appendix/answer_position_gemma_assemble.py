# -*- coding: utf-8 -*-
# answer_position_gemma_assemble.py: join both reading positions per cell
import os
import pandas as pd
D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "twelve_models", "A", "cells_12_models.csv")
O = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "answer_position_gemma", "")
q = pd.read_csv(D)
f = pd.read_csv(O + "E_forced_end_cells.csv")
qq = q.rename(columns={"readout": "method", "lo": "lower", "hi": "upper", "n": "n_scenarios", "validated": "follows"})
qq = qq[qq.model.isin(f.model.unique()) & qq.method.isin(f.method.unique()) & qq.benchmark.isin(f.benchmark.unique())]
qq = qq[["model", "method", "benchmark", "attribute", "rho", "lower", "upper", "n_scenarios", "follows"]].assign(group="all items", position="q_last (end of the question)")
ff = f[f.group.eq("all items")][["model", "method", "benchmark", "attribute", "rho", "lower", "upper", "n_scenarios", "follows", "group", "position"]]
cols = ["model", "method", "benchmark", "attribute", "group", "rho", "lower", "upper", "n_scenarios", "follows", "position"]
both = pd.concat([qq[cols], ff[cols]], ignore_index=True)
both.to_csv(O + "E_long_both_positions.csv", index=False)
