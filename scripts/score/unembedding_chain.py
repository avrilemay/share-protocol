# -*- coding: utf-8 -*-
# unembedding_chain.py: fetch the output matrix and final norm of a model
import argparse
import importlib.util
import json
import os
import struct
import sys
import time

sys.dont_write_bytecode = True      # no .pyc files

import torch

ICI = os.path.dirname(os.path.abspath(__file__))
NM = ICI
SCRIPTS = os.path.abspath(os.path.join(ICI, "..", "..", "share"))
REPO = os.path.abspath(os.path.join(SCRIPTS, ".."))
for _p in (NM, SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import chain_registry as REG   # noqa: E402
import chain_config as NC      # noqa: E402,F401  (common header of the analysis scripts, nothing of it is used here)

POIDS =os.path.join(REPO, "data", "answer_readout", "poids")
DEJA_PUBLIE = {"qwen7b": "qwen"}
ESSAIS = 6


def charger_extraire_poids():
    # import the weight reader
    assert sys.dont_write_bytecode
    p = os.path.join(SCRIPTS, "unembedding.py")
    spec = importlib.util.spec_from_file_location("extraire_poids_origine", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def avec_reprise(f, quoi):
    # retry a failed network read
    for essai in range(ESSAIS):
        try:
            return f()
        except Exception as e:   # network error: retry
            print("   [reprise] %s : essai %d sur %d, %s : %s" % (quoi, essai + 1, ESSAIS, type(e).__name__, str(e)[:160]), flush=True)
            if essai == ESSAIS - 1:
                raise
            time.sleep(5 * (essai + 1))


def entete_safetensors(FS, repo, fichier):
    # tensor names from a file header
    with FS.open("%s/%s" % (repo, fichier), "rb", block_size=4 << 20) as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return {k: fichier for k in hdr if k != "__metadata__"}


def trouver_tenseurs(FS, repo):
    # locate the output matrix and norm
    p_index = "%s/model.safetensors.index.json" % repo
    if FS.exists(p_index):
        carte = json.loads(FS.read_text(p_index))["weight_map"]
        origine = "model.safetensors.index.json"
    else:
        assert FS.exists("%s/model.safetensors" % repo), "GATE DEPOT : ni index ni model.safetensors dans %s" % repo
        carte = entete_safetensors(FS, repo, "model.safetensors")
        origine = "en-tete de model.safetensors (depot sans index)"
    if "lm_head.weight" in carte:
        n_emb, lies = "lm_head.weight", False
    else:
        cand = sorted(k for k in carte if k.endswith("embed_tokens.weight"))
        assert len(cand) == 1, "GATE TENSEURS : pas de lm_head.weight et %d matrices d embeddings dans %s : %s" % (len(cand), repo, cand)
        n_emb, lies = cand[0], True
    if "model.norm.weight" in carte:
        n_nw = "model.norm.weight"
    else:
        cand = sorted(k for k in carte if k.endswith(".model.norm.weight"))
        assert len(cand) == 1, "GATE TENSEURS : norme finale introuvable ou ambigue dans %s : %s" % (repo, cand)
        n_nw = cand[0]
    return (n_emb, carte[n_emb]), (n_nw, carte[n_nw]), lies, origine


def verifier(cle, U, vocab=None):
    # shape and type checks
    m = REG.MODELES[cle]
    attendu = {"model_id", "emb", "nw", "emb_dtype", "nw_dtype", "source"}
    assert set(U) == attendu, "GATE FORMAT : cles %s, attendu %s" % (sorted(U), sorted(attendu))
    assert U["model_id"] == m["model_id"], "GATE MODELE : %r dans le fichier, %r au registre" % (U["model_id"], m["model_id"])
    assert U["emb"].ndim == 2 and int(U["emb"].shape[1]) == int(m["d_model"]), (
        "GATE FORME : matrice de sortie %s, d_model du registre %d" % (tuple(U["emb"].shape), m["d_model"]))
    if vocab is not None:
        assert int(U["emb"].shape[0]) == int(vocab), "GATE FORME : %d lignes, vocab_size %d dans config.json" % (U["emb"].shape[0], vocab)
    assert tuple(U["nw"].shape) == (int(m["d_model"]),) and U["nw"].dtype == torch.float32, (
        "GATE FORME : gain %s %s, attendu (%d,) float32" % (tuple(U["nw"].shape), U["nw"].dtype, m["d_model"]))
    assert bool(torch.isfinite(U["nw"]).all()) and bool(torch.isfinite(U["emb"][:64].float()).all()), "GATE VALEURS : non finies"
    assert set(U["source"]) == {"emb", "nw"}
    return True


def extraire(EP, cle):
    m = REG.MODELES[cle]
    repo = m["model_id"]
    dest = os.path.join(POIDS, "%s_unembed.pt" % cle)
    if os.path.lexists(dest):
        U = torch.load(dest, map_location="cpu", weights_only=False)
        verifier(cle, U)
        print("%-11s deja present, verifie : %s %s | gain %s | %s" % (cle, tuple(U["emb"].shape), U["emb_dtype"], tuple(U["nw"].shape), dest), flush=True)
        return dest
    if cle in DEJA_PUBLIE:
        src = "%s_unembed.pt" % DEJA_PUBLIE[cle]
        assert os.path.exists(os.path.join(POIDS, src)), "GATE LIEN : %s absent de %s" % (src, POIDS)
        assert EP.MODELES[DEJA_PUBLIE[cle]][0] == repo, "GATE LIEN : %s n est pas %s" % (DEJA_PUBLIE[cle], repo)
        os.symlink(src, dest)
        U = torch.load(dest, map_location="cpu", weights_only=False)
        verifier(cle, U)
        print("%-11s lien vers %s (meme modele %s), verifie : %s" % (cle, src, repo, tuple(U["emb"].shape)), flush=True)
        return dest
    t0 = time.time()
    (n_emb, f_emb), (n_nw, f_nw), lies, origine = avec_reprise(lambda: trouver_tenseurs(EP.FS, repo), "index de %s" % repo)
    vocab = json.loads(avec_reprise(lambda: EP.FS.read_text("%s/config.json" % repo), "config de %s" % repo)).get("vocab_size")
    print("%-11s %s | sortie %s dans %s%s | norme %s dans %s | source des noms : %s"
          % (cle, repo, n_emb, f_emb, " (poids lies : matrice d embeddings)" if lies else "", n_nw, f_nw, origine), flush=True)
    nw, dt_nw = avec_reprise(lambda: EP.lire_tenseur(repo, f_nw, n_nw), "norme de %s" % cle)
    emb, dt_emb = avec_reprise(lambda: EP.lire_tenseur(repo, f_emb, n_emb), "matrice de sortie de %s" % cle)
    U = dict(model_id=repo, emb=emb, nw=nw.float(), emb_dtype=dt_emb, nw_dtype=dt_nw,
             source=dict(emb=(f_emb, n_emb), nw=(f_nw, n_nw)))
    verifier(cle, U, vocab=vocab)
    tmp = dest + ".tmp%d" % os.getpid()
    torch.save(U, tmp)
    os.replace(tmp, dest)
    print("%-11s ecrit %s | %s %s (vocab_size %s x d_model %d) | gain %s %s | %.0f s"
          % (cle, dest, tuple(emb.shape), dt_emb, vocab, m["d_model"], tuple(nw.shape), dt_nw, time.time() - t0), flush=True)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modeles", nargs="*", help="cles du registre (defaut : campagne et regression)")
    a = ap.parse_args()
    cles = a.modeles or [c for c, m in REG.MODELES.items() if m["role"] in ("campagne", "regression")]
    for c in cles:
        assert c in REG.MODELES, "modele %r inconnu (%s)" % (c, sorted(REG.MODELES))
    os.makedirs(POIDS, exist_ok=True)
    EP = charger_extraire_poids()
    for c in cles:
        extraire(EP, c)


if __name__ == "__main__":
    main()
