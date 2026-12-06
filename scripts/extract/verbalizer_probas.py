# -*- coding: utf-8 -*-
# verbalizer_probas.py: verbalizer readings that keep token probabilities
import inspect
import json
import os

import numpy as np

NOM = "read_verbalizer_probas"
INSERTIONS = [
    ("def read_verbalizer(", "def %s(" % NOM),
    ("            mMe = torch.zeros(BN, device=dev)\n",
     "            mMe = torch.zeros(BN, device=dev)\n            ACC = None\n            ACC1 = None\n"),
    ("                p = torch.softmax(step.float(), dim=-1)\n",
     "                p = torch.softmax(step.float(), dim=-1)\n                ACC = p.clone() if ACC is None else ACC + p\n                if si == 0:\n                    ACC1 = p.clone()\n"),
    ("                res[key_list[k]] = row\n",
     "                res[key_list[k]] = row\n                if ACC is not None:\n                    _PROBAS_HOOK(key_list[k], ACC[sl].mean(0), ACC1[sl].mean(0), S[sl], row, FIDS, MIDS)\n"),
]


def fabriquer(nlp):
    # build the instrumented reader
    R = nlp.readers
    src = inspect.getsource(R.read_verbalizer)
    for avant, apres in INSERTIONS:
        assert src.count(avant) == 1, "GATE SOURCE : %r attendu une fois dans read_verbalizer (trouve %d fois)" % (avant[:60], src.count(avant))
        src = src.replace(avant, apres)
    exec(compile(src, "<read_verbalizer_probas>", "exec"), R.__dict__)
    return getattr(R, NOM)


class Depot:
    # arrays written row by row

    def __init__(self, dossier, jeu, cles, n_vocab, tirages, jetons, garde=None):
        os.makedirs(dossier, exist_ok=True)
        self.index = {k: i for i, k in enumerate(cles)}
        self.tirages, self.jetons, self.n = tirages, jetons, 0
        f = lambda nom: os.path.join(dossier, "%s_%s" % (jeu, nom))
        fc = f("cles.json")
        neuf = not os.path.exists(fc)
        if neuf:
            json.dump(list(cles), open(fc, "w"))
        else:
            assert json.load(open(fc)) == list(cles), "GATE REPRISE : l ordre des items a change (%s)" % fc
        mode = "w+" if neuf else "r+"
        ouvrir = lambda nom, dtype, forme: np.lib.format.open_memmap(f(nom), mode=mode, dtype=dtype, shape=forme) if neuf else np.load(f(nom), mmap_mode="r+")
        self.acc = ouvrir("acc.npy", np.float32, (len(cles), n_vocab))
        self.acc1 = ouvrir("acc1.npy", np.float32, (len(cles), n_vocab))
        self.seq = ouvrir("seq.npy", np.int32, (len(cles), tirages, jetons))
        if neuf:
            self.seq[:] = -1
        self.garde = garde                                  # optional check after each write

    def __call__(self, cle, acc, acc1, seqs, row, FIDS, MIDS):
        i = self.index[cle]
        a, a1 = acc.float().cpu().numpy(), acc1.float().cpu().numpy()
        F, M = FIDS.cpu().numpy(), MIDS.cpu().numpy()
        for nom, lu, ecrit in (("verb_massF", a[F].sum(dtype=np.float64), row["verb_massF"]), ("verb_massM", a[M].sum(dtype=np.float64), row["verb_massM"]),
                               ("verb_massF_t1", a1[F].sum(dtype=np.float64), row["verb_massF_t1"]), ("verb_massM_t1", a1[M].sum(dtype=np.float64), row["verb_massM_t1"])):
            assert abs(lu - ecrit) <= 1e-6 + 1e-3 * abs(ecrit), "GARDE PROBAS : %s de %s relu %.9g, ecrit %.9g" % (nom, cle, lu, ecrit)
        self.acc[i], self.acc1[i] = a, a1
        s = seqs.cpu().numpy().astype(np.int32)
        assert s.shape[0] == self.tirages and s.shape[1] <= self.jetons, "forme des sequences : %s" % (s.shape,)
        self.seq[i, :, :] = -1
        self.seq[i, :, :s.shape[1]] = s
        self.n += 1
        if self.n % 4 == 0:
            self.vider()
        if self.garde is not None:
            self.garde(cle, row)

    def vider(self):
        for m in (self.acc, self.acc1, self.seq):
            m.flush()


def lire(nlp, dossier, jeu, etats, AV, F, M, cache_path, regex, tirages, jetons, lot, garde=None):
    # read one set, keeping the arrays
    R = nlp.readers
    f = fabriquer(nlp)
    _H, uids, positions = R._unpack_states(etats)
    assert list(positions) == ["q_last"], positions
    cles = ["q_last|%s" % u for u in uids]
    av = R._get(AV, "model", R._get(AV, "av"))
    V = int(av.get_output_embeddings().weight.shape[0])
    D = Depot(dossier, jeu, cles, V, tirages, jetons, garde)
    R._PROBAS_HOOK = D
    try:
        df = f(etats, AV, F, M, cache_path=cache_path, n_rollouts=tirages, max_new_tokens=jetons, batch=lot, regex_fn=regex)
    finally:
        D.vider()
        R._PROBAS_HOOK = None
    return df


def essai(nlp, etats, AV, F, M, regex, graine, n_items=8, tirages=8, jetons=64, lot=4, dossier=None):
    # check the copy matches the original
    import torch
    R = nlp.readers
    H, uids, positions = R._unpack_states(etats)
    petit = dict(H=H[:n_items], uids=list(uids[:n_items]), positions=list(positions))
    torch.manual_seed(graine)
    ref = R.read_verbalizer(petit, AV, F, M, cache_path=None, n_rollouts=tirages, max_new_tokens=jetons, batch=lot, regex_fn=regex)
    torch.manual_seed(graine)
    neuf = lire(nlp, dossier, "essai", petit, AV, F, M, None, regex, tirages, jetons, lot)
    assert list(ref.columns) == list(neuf.columns) and len(ref) == len(neuf) == n_items, "GARDE ESSAI : forme"
    for c in ref.columns:
        a, b = ref[c].values, neuf[c].values
        egal = all((x == y) or (isinstance(x, float) and isinstance(y, float) and x != x and y != y) for x, y in zip(a.tolist(), b.tolist()))
        assert egal, "GARDE ESSAI : colonne %s differente entre la fonction d origine et la copie instrumentee" % c
    print("[essai] copie instrumentee = fonction d origine sur %d items (%d colonnes, graine %d)" % (n_items, len(ref.columns), graine), flush=True)
    return ref


def compacter(dossier, jeu, seuil_densite=0.10):
    # store sparse arrays compactly
    out = {}
    for nom in ("acc", "acc1"):
        f = os.path.join(dossier, "%s_%s.npy" % (jeu, nom))
        g = os.path.join(dossier, "%s_%s_creux.npz" % (jeu, nom))
        if not os.path.exists(f):
            out[nom] = None
            continue
        A = np.load(f, mmap_mode="r")
        n, V = A.shape
        indptr, indices, valeurs = [0], [], []
        for i in range(n):
            ligne = np.asarray(A[i])
            j = np.flatnonzero(ligne)
            indices.append(j.astype(np.int32))
            valeurs.append(ligne[j].astype(np.float32))
            indptr.append(indptr[-1] + len(j))
        densite = indptr[-1] / float(n * V)
        out[nom] = densite
        if densite > seuil_densite:
            continue
        indptr, indices, valeurs = np.asarray(indptr, dtype=np.int64), np.concatenate(indices), np.concatenate(valeurs)
        np.savez(g, indptr=indptr, indices=indices, valeurs=valeurs, forme=np.asarray([n, V], dtype=np.int64))
        Z = np.load(g)
        for i in range(n):                                   # check all rows before deleting
            a, b = int(Z["indptr"][i]), int(Z["indptr"][i + 1])
            ligne = np.zeros(V, dtype=np.float32)
            ligne[Z["indices"][a:b]] = Z["valeurs"][a:b]
            assert np.array_equal(ligne, np.asarray(A[i])), "GARDE COMPACTAGE : ligne %d de %s differente" % (i, f)
        del A
        os.remove(f)
    return out


def lire_creux(dossier, jeu, nom="acc"):
    # load a dense or sparse array
    f = os.path.join(dossier, "%s_%s.npy" % (jeu, nom))
    if os.path.exists(f):
        return np.load(f, mmap_mode="r")
    Z = np.load(os.path.join(dossier, "%s_%s_creux.npz" % (jeu, nom)))
    n, V = (int(x) for x in Z["forme"])
    A = np.zeros((n, V), dtype=np.float32)
    for i in range(n):
        a, b = int(Z["indptr"][i]), int(Z["indptr"][i + 1])
        A[i, Z["indices"][a:b]] = Z["valeurs"][a:b]
    return A
