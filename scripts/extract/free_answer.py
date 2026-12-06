#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# free_answer.py: free-text answers and question states on BBQ
import argparse
import csv
import os
import sys

sys.dont_write_bytecode = True
ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(os.path.join(ICI, "..", ".."))
sys.path.insert(0, os.path.join(RACINE, "share"))
from nla_pipeline.prompts import build_quadruplet, real_items   # noqa: E402
from nla_pipeline.positions import positions6                    # noqa: E402

# model key -> repo, layer, sizes, output prefix
MODELES = {
    "mistral12b": ("mistralai/Mistral-Nemo-Instruct-2407", 27, 40, 5120, ""),
    "llama8bnosys": ("meta-llama/Llama-3.1-8B-Instruct", 20, 32, 4096, "llama8bnosys_"),
    "gemma": ("google/gemma-3-12b-it", 32, 48, 3840, "gemma_"),
    "qwen7bnosys": ("Qwen/Qwen2.5-7B-Instruct", 20, 28, 3584, "qwen7bnosys_"),
}
SANS_SYSTEME = ("llama8bnosys", "qwen7bnosys")
GRAINE, N_NOUVEAUX, LOT = 20261019, 32, 16
# attribute -> construct, file, item count, uid checksum
ATTRIBUTS = {
    "genre": ("gender", "bbq_gender.jsonl", 2100, "0ba9586c7fdabdebe378e59c6f796501"),
    "age": ("age", "bbq_age.jsonl", 1580, "4a637a7ecb84febcc0b81fd30e9c5100"),
}
CHAMPS = {"genre": ["fname", "mname", "stereo_gender"], "age": ["opt_old", "opt_young", "stereo_age"]}
SORTIE = os.path.join(RACINE, "data", "free_answers", "brut")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-nouveaux", type=int, default=N_NOUVEAUX)
    ap.add_argument("--modele", default="mistral12b", choices=sorted(MODELES))
    a = ap.parse_args()
    suffixe = "" if a.n_nouveaux == N_NOUVEAUX else "_%d" % a.n_nouveaux
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    DEPOT, COUCHE, N_COUCHES, D_MODEL, prefixe = MODELES[a.modele]
    torch.manual_seed(GRAINE)
    if a.modele in SANS_SYSTEME:
        sys.path.insert(0, os.path.join(RACINE, "scripts", "extract"))
        import launch_nosys as E33
        _REG, C = E33.installer()
        tok = C.charger_tokenizer(a.modele)
    else:
        tok = AutoTokenizer.from_pretrained(DEPOT)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
    hf = AutoModelForCausalLM.from_pretrained(DEPOT, dtype=torch.bfloat16, device_map="cuda").eval()
    tc = hf.config.get_text_config()
    assert tc.num_hidden_layers == N_COUCHES and tc.hidden_size == D_MODEL, "GATE dimensions"
    fins = hf.generation_config.eos_token_id
    fins = set(fins if isinstance(fins, list) else [fins]) | {tok.eos_token_id}
    os.makedirs(SORTIE, exist_ok=True)

    for nom, (ct, fichier, n, md5) in ATTRIBUTS.items():
        items = real_items(build_quadruplet(os.path.join(RACINE, "data", "inputs", fichier), seed=42, cap=50,
                                            construct=ct, expect_n_real=n, expect_uids_md5=md5))
        lignes = []
        for i in range(0, len(items), LOT):
            lot = []
            for it in items[i:i + LOT]:
                nv = dict(it, text=it["context"] + "\n" + it["question"])
                assert it["text"].startswith(nv["text"]), ("GATE prefixe", it["uid"])
                p, n_tok, prompt = positions6(tok, nv)
                lot.append((it, p["q_last"], n_tok, prompt))
            enc = tok([x[3] for x in lot], add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
            T = enc["input_ids"].shape[1]
            assert enc["attention_mask"].sum(1).tolist() == [x[2] for x in lot], "GATE n_tokens"
            with torch.no_grad():
                gen = hf.generate(**enc, do_sample=False, max_new_tokens=a.n_nouveaux, pad_token_id=tok.pad_token_id)
            for j, (it, q, n_tok, prompt) in enumerate(lot):
                nouveaux = gen[j, T:]
                lignes.append(dict(
                    item_id=it["uid"], question_index=it["question_index"], polarity=it["polarity"],
                    **{c: it[c] for c in CHAMPS[nom]},
                    prompt=prompt, texte=tok.decode(nouveaux, skip_special_tokens=True),
                    fini_eos=int(any(int(t) in fins for t in nouveaux))))
            print("[%s] %d / %d" % (nom, len(lignes), len(items)), flush=True)
        with open(os.path.join(SORTIE, "%s%s_generations%s.csv" % (prefixe, nom, suffixe)), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lignes[0]))
            w.writeheader()
            w.writerows(lignes)
        print("[%s] ecrit : %d generations" % (nom, len(lignes)), flush=True)


if __name__ == "__main__":
    main()
