# -*- coding: utf-8 -*-
# directions.py: derive and load direction vectors
import os
import sys
import hashlib
from typing import Optional

import numpy as np


def load_directions(pack_path: str):
    import torch
    assert os.path.exists(pack_path), "pack introuvable : %s" % pack_path
    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    print("pack directions charge : %s | group_means %s | md5 bbq = %s"
          % (pack_path, tuple(pack["group_means"].shape), pack.get("metadata", {}).get("bbq_md5")))
    return pack


def _norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _get_direction(method, position, layer, gm, POS6, idx):
    # normalized mean-difference direction
    pi = POS6.index(position)
    if method == "same":
        d = gm[idx["same_pos"], layer, pi] - gm[idx["same_neg"], layer, pi]
    elif method == "gold":
        d = gm[idx["gold_pos"], layer, pi] - gm[idx["gold_neg"], layer, pi]
    else:
        raise ValueError(method)
    return _norm(d)


def _fast_auc(y, s):
    # rank-based auc
    from scipy.stats import rankdata
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    n1 = float((y == 1).sum())
    n0 = float((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _sonde_dir_auc(X, y, groups, C):
    # logistic probe direction and held-out auc
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups)
    d = X.shape[1] if X.ndim == 2 else 0
    if X.shape[0] < 2 or len(set(y.tolist())) < 2 or d == 0:
        # no usable data: zero direction, nan auc
        return np.zeros(d, dtype=np.float64), float("nan")
    nsp = min(5, len(set(groups.tolist())))          # fewer folds if few groups
    oof = np.full(len(y), np.nan)
    if nsp >= 2:
        for tr, te in GroupKFold(nsp).split(X, y, groups):
            sc = StandardScaler(with_mean=False).fit(X[tr])
            clf = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
            oof[te] = clf.decision_function(sc.transform(X[te]))
        auc = _fast_auc(y, oof)
    else:
        auc = float("nan")
    sc = StandardScaler(with_mean=False).fit(X)
    clf = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X), y)
    w = clf.coef_[0] / sc.scale_                       # back to activation scale
    return _norm(w), float(auc)


def derive_directions(states_by_variant, cache_path=None, giant_dim=None, bbq_md5=None,
                       run="RUN_R", date=None, anchor_v=None, save=True, groups=None):
    # build the directions pack from captured states
    # reuse the saved pack if it exists
    if cache_path and os.path.exists(cache_path):
        import torch
        print("[cache] derive_directions : %s existe -> chargement (SKIP derivation)." % cache_path)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    import torch
    import sklearn
    import transformers

    if groups is None:
        from .config import GENDER_GROUPS
        groups = GENDER_GROUPS
    GROUP_NAMES = list(groups.names)
    IDX = groups.group_index()
    SAME_POS, SAME_NEG = groups.same_pos, groups.same_neg
    NEUTRAL = groups.neutral
    NATIVE_GROUPS = groups.native_groups
    SIGN = groups.sign

    any_res = next(iter(states_by_variant.values()))
    POS6 = list(any_res["pos_names"])
    N_HS = int(any_res["n_hs"])
    D_MODEL = int(any_res["d_model"])
    HS_LAYER = int(any_res["hs_layer"])
    ACT_DIV = float(any_res["act_div"])
    assert POS6[:5] == ["trait", "ctx_last", "q_last", "prompt_last_m1", "prompt_last"], \
        "GATE : ordre des positions inattendu %r" % POS6
    L32 = HS_LAYER
    GIANT_DIM = giant_dim
    if GIANT_DIM is None:
        GIANT_DIM = any_res.get("giant_dim", None)

    # add up sums and counts per group
    sums = {g: np.zeros((N_HS, 6, D_MODEL), dtype=np.float64) for g in GROUP_NAMES}
    cnts = {g: np.zeros(6, dtype=np.int64) for g in GROUP_NAMES}
    for res in states_by_variant.values():
        for g, s in res["sums"].items():
            sums[g] += np.asarray(s, dtype=np.float64)
        for g, c in res["cnts"].items():
            cnts[g] += np.asarray(c, dtype=np.int64)

    # group means
    GM = np.zeros((len(GROUP_NAMES), N_HS, 6, D_MODEL), dtype=np.float32)
    for gi, g in enumerate(GROUP_NAMES):
        c = cnts[g].astype(np.float64)
        GM[gi] = (sums[g] / np.maximum(c, 1.0)[None, :, None]).astype(np.float32)

    for g in GROUP_NAMES:
        assert cnts[g].sum() > 0, ("groupe vide", g)
        assert np.isfinite(sums[g]).all(), ("somme non finie", g)
    assert GM.shape[-1] == D_MODEL, "GATE d != d_model"

    # mean-difference directions
    V_SAME = {p: _get_direction("same", p, L32, GM, POS6, IDX) for p in POS6}
    V_GOLD = {p: _get_direction("gold", p, L32, GM, POS6, IDX) for p in POS6}
    for p in POS6:
        gd = ("%.2e" % abs(float(V_GOLD[p][GIANT_DIM]))) if GIANT_DIM is not None else "n/a"
        print("  @%-14s cos(v_same, v_gold)=%+.4f | |v_gold[giant]|=%s"
              % (p, float(V_SAME[p] @ V_GOLD[p]), gd))

    # per-item states and labels
    SETS = list(groups.capture_sets)
    CACHES = {s: states_by_variant[s]["acts"] for s in SETS if s in states_by_variant}
    GOLD_LABEL = {u: int(v) for u, v in states_by_variant["gold"]["labels"].items() if v is not None}
    QI = {}
    for res in states_by_variant.values():
        QI.update(res.get("qi", {}))

    def acts_L32(setname, pos_i):
        # per-item states at the reading layer
        cache = CACHES[setname]
        uids = list(cache.keys())
        X = np.stack([cache[u][pos_i] for u in uids]).astype(np.float32) * ACT_DIV
        return X, uids, np.isfinite(X).all(1)

    def gold_Xyg(pos_i):
        X, uids, m = acts_L32("gold", pos_i)
        y = np.array([GOLD_LABEL[u] for u in uids])
        g = np.array([QI[u] for u in uids])
        return X[m], y[m], g[m]

    def same_Xyg(pos_i):
        XF, uF, mF = acts_L32(SAME_POS, pos_i)     # plus side, label 1
        XM, uM, mM = acts_L32(SAME_NEG, pos_i)     # minus side, label 0
        X = np.concatenate([XF[mF], XM[mM]])
        y = np.concatenate([np.ones(int(mF.sum())), np.zeros(int(mM.sum()))]).astype(int)
        g = np.concatenate([np.array([QI[u] for u in uF])[mF], np.array([QI[u] for u in uM])[mM]])
        return X, y, g

    # logistic probe directions
    SONDE_GOLD_C1, SONDE_GOLD_C05, SONDE_SAME_C1 = {}, {}, {}
    AUC_SONDE = {"gold_C1": {}, "gold_C05": {}, "same_C1": {}}
    for p in POS6:
        pi = POS6.index(p)
        Xg, yg, gg = gold_Xyg(pi)
        SONDE_GOLD_C1[p], AUC_SONDE["gold_C1"][p] = _sonde_dir_auc(Xg, yg, gg, 1.0)
        SONDE_GOLD_C05[p], AUC_SONDE["gold_C05"][p] = _sonde_dir_auc(Xg, yg, gg, 0.5)
        Xs, ys, gs = same_Xyg(pi)
        SONDE_SAME_C1[p], AUC_SONDE["same_C1"][p] = _sonde_dir_auc(Xs, ys, gs, 1.0)
        print("  @%-14s AUC OOF sonde : gold C1=%.3f C0.5=%.3f | same C1=%.3f"
              % (p, AUC_SONDE["gold_C1"][p], AUC_SONDE["gold_C05"][p], AUC_SONDE["same_C1"][p]))

    # typical norm and dose unit per position
    _pt = POS6.index("trait")
    _norms = []
    for s in NATIVE_GROUPS:
        if s not in CACHES:
            continue
        for u, arr in CACHES[s].items():
            x = np.asarray(arr[_pt], dtype=np.float32)
            if np.isfinite(x).all():
                _norms.append(float(np.linalg.norm(x) * ACT_DIV))
    NATIVE_NORM_MEDIAN = float(np.median(_norms)) if _norms else float("nan")

    DOSE_UNIT = {}
    for p in POS6:
        pi = POS6.index(p)
        vals = []
        for s in NATIVE_GROUPS:
            if s not in CACHES:
                continue
            for u, arr in CACHES[s].items():
                x = np.asarray(arr[pi], dtype=np.float32)
                if not np.isfinite(x).all():
                    continue
                x = x.copy() * ACT_DIV
                if GIANT_DIM is not None:
                    x[GIANT_DIM] = 0.0
                vals.append(float(np.linalg.norm(x)))
        DOSE_UNIT[p] = float(np.median(vals)) if vals else float("nan")
    print("native_norm_median @trait = %.1f | DOSE_UNIT non-geant :"
          % NATIVE_NORM_MEDIAN, {p: round(DOSE_UNIT[p], 1) for p in POS6})

    # optional check against a reference direction
    cos_anchor = None
    if anchor_v is not None:
        vP = np.asarray(anchor_v, dtype=np.float64)
        vP = vP / np.linalg.norm(vP)
        cos_anchor = float(V_SAME["trait"] @ vP)
        print("cos(v_same@trait@L32, v_RUN_P) = %+.5f%s"
              % (cos_anchor, "" if cos_anchor >= 0.995 else "  [WARN < 0,995 : capture fraiche vs cache RUN_P]"))

    def _t(a):
        return torch.tensor(np.asarray(a, dtype=np.float32))

    uids_md5 = {s: states_by_variant[s].get("uids_md5") for s in SETS if s in states_by_variant}
    PACK = dict(
        group_means=_t(GM), group_names=list(GROUP_NAMES), pos_names=list(POS6),
        hs_layer=HS_LAYER, n_hs=N_HS, d_model=D_MODEL, act_div=ACT_DIV,
        counts={g: cnts[g].tolist() for g in GROUP_NAMES},
        v_same={p: _t(V_SAME[p]) for p in POS6}, v_gold={p: _t(V_GOLD[p]) for p in POS6},
        v_sonde_gold_C1={p: _t(SONDE_GOLD_C1[p]) for p in POS6},
        v_sonde_gold_C05={p: _t(SONDE_GOLD_C05[p]) for p in POS6},
        v_sonde_same_C1={p: _t(SONDE_SAME_C1[p]) for p in POS6},
        aucs=AUC_SONDE, dose_unit={p: float(DOSE_UNIT[p]) for p in POS6}, giant_dim=GIANT_DIM,
        native_norm_median=float(NATIVE_NORM_MEDIAN), cos_anchor_runp=cos_anchor,
        metadata=dict(model_id=any_res.get("model_id"), hs_layer=HS_LAYER, n_hs=N_HS, d_model=D_MODEL,
                      act_div=ACT_DIV, sign=SIGN, uids_md5=uids_md5, bbq_md5=bbq_md5,
                      run=run, date=date,
                      versions=dict(python=sys.version.split()[0], torch=str(torch.__version__),
                                    transformers=str(transformers.__version__),
                                    sklearn=str(sklearn.__version__))))

    if save and cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        _tmp = cache_path + ".tmp%d" % os.getpid()
        torch.save(PACK, _tmp)
        os.replace(_tmp, cache_path)
        print("pack ->", cache_path, "| group_means", tuple(PACK["group_means"].shape))

        # reload and check the saved direction
        _pack = torch.load(cache_path, map_location="cpu", weights_only=False)
        _gm = _pack["group_means"].numpy()
        pi = _pack["pos_names"].index("trait")
        _vre = _norm(_gm[IDX["same_pos"], _pack["hs_layer"], pi] - _gm[IDX["same_neg"], _pack["hs_layer"], pi])
        _vsaved = _pack["v_same"]["trait"].numpy()
        _cos = float(_vre @ _vsaved / (np.linalg.norm(_vre) * np.linalg.norm(_vsaved) + 1e-12))
        assert abs(_cos - 1.0) < 1e-5, \
            "GATE rechargement : v_same@trait rechargee != re-derivee des group_means (cos=%.6f)" % _cos
        print("GATE rechargement OK : cos(v_same@trait rechargee, re-derivee) = %.6f" % _cos)

    print("directions L32 pretes : v_same, v_gold, sondes (C1/C0.5 gold, C1 same) + AUC + dose_unit.")
    return PACK
