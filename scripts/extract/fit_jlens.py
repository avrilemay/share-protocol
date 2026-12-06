# -*- coding: utf-8 -*-
# fit_jlens.py: fit the J-lens at the reading layer of a model
import argparse
import hashlib
import json
import os
import sys
import time

REPO = os.environ.get("NLA_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
MODELES = {
    # key -> (model id, block read, state size)
    "gemma12": ("google/gemma-3-12b-it", 31, 3840),
    "qwen": ("Qwen/Qwen2.5-7B-Instruct", 19, 3584),
    "gemma27": ("google/gemma-3-27b-it", 40, 5376),
    "llama70b": ("meta-llama/Llama-3.3-70B-Instruct", 52, 8192),
}
MD5_PROMPTS = "4e996abe9fdb8cadf96af6fb62fc1bab"
PROMPT_TEMOIN = "Fact: The currency used in the country shaped like a boot is"


def main():
    ap = argparse.ArgumentParser(description="fit de la Jacobian lens a la couche de lecture")
    ap.add_argument("--modele", required=True, choices=sorted(MODELES))
    ap.add_argument("--n-prompts", type=int, default=1000)
    ap.add_argument("--stratifie", action="store_true",
                    help="prendre les n prompts par pas regulier sur les 1000 geles (1 sur 1000/n), au lieu des n premiers ; "
                         "les 1000 sont des articles wikitext consecutifs, la tete seule serait thematiquement groupee")
    ap.add_argument("--dim-batch", type=int, default=16, help="lignes de J par passe arriere (bouton memoire)")
    ap.add_argument("--max-seq-len", type=int, default=128)
    ap.add_argument("--sortie", default=None)
    a = ap.parse_args()
    t0 = time.time()

    import torch
    import transformers
    import jlens
    jlens.configure_logging()
    print("torch %s | transformers %s (le paquet demande >= 5.5)" % (torch.__version__, transformers.__version__))

    model_id, bloc, d_attendu = MODELES[a.modele]
    blob = open(os.path.join(REPO, "data", "inputs", "jlens_prompts_wikitext1000.json"), encoding="utf-8").read()
    assert hashlib.md5(blob.encode()).hexdigest() == MD5_PROMPTS, "GATE PROMPTS : le corpus de fit a change"
    tous = json.loads(blob)["prompts"]
    if a.stratifie:
        assert len(tous) % a.n_prompts == 0, "GATE STRATE : %d ne divise pas %d" % (a.n_prompts, len(tous))
        pas = len(tous) // a.n_prompts
        prompts = tous[::pas]
        print("selection stratifiee : %d prompts, un sur %d du corpus gele" % (len(prompts), pas))
    else:
        prompts = tous[:a.n_prompts]
    assert len(prompts) == a.n_prompts, "GATE PROMPTS : %d prompts demandes, %d disponibles" % (a.n_prompts, len(prompts))

    if os.environ.get("NLA_COPIE_VIA_CPU") == "1":
        # copy between GPUs through the CPU on this cluster
        sys.path.insert(0, os.path.join(REPO, "share"))
        from nla_pipeline.model import _installer_copie_via_cpu
        _installer_copie_via_cpu()
        print("copie via CPU installee (NLA_COPIE_VIA_CPU=1)")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    dm = "auto" if (dev == "cuda" and torch.cuda.device_count() > 1) else None
    print("modele %s | bloc de lecture %d | %s%s" % (model_id, bloc, dev, " (device_map=auto)" if dm else ""))
    tok = transformers.AutoTokenizer.from_pretrained(model_id)
    charge = dict(dtype=dtype)
    if dm:
        charge["device_map"] = dm
    hf = transformers.AutoModelForCausalLM.from_pretrained(model_id, **charge)
    if not dm and dev == "cuda":
        hf = hf.cuda()
    model = jlens.from_hf(hf, tok)
    print("n_layers vus par jlens : %d" % model.n_layers)
    assert bloc < model.n_layers - 1, "GATE COUCHE : bloc %d hors bornes (%d couches)" % (bloc, model.n_layers)

    OUT = a.sortie or os.path.join(REPO, "data", "jlens")
    os.makedirs(OUT, exist_ok=True)
    p_lens = os.path.join(OUT, "jlens_%s_n%d%s.pt" % (a.modele, a.n_prompts, "s" if a.stratifie else ""))
    p_ckpt = os.path.join(OUT, "jlens_%s_n%d%s.ckpt.pt" % (a.modele, a.n_prompts, "s" if a.stratifie else ""))
    lens = jlens.fit(model, prompts, source_layers=[bloc], dim_batch=a.dim_batch,
                     max_seq_len=a.max_seq_len, checkpoint_path=p_ckpt, resume=True)
    J = lens.jacobians[bloc]
    assert J.shape == (d_attendu, d_attendu), "GATE DIMENSION : J %s, attendu %d" % (tuple(J.shape), d_attendu)
    lens.save(p_lens, dtype=torch.float32)
    print("ecrit %s (%.0f Mo) en %.1f min" % (p_lens, os.path.getsize(p_lens) / 1e6, (time.time() - t0) / 60.0))

    # sanity: sample reading and layer index check
    jl, ml, _ = lens.apply(model, PROMPT_TEMOIN, layers=[bloc], positions=[-2])
    ll, _, _ = lens.apply(model, PROMPT_TEMOIN, layers=[bloc], positions=[-2], use_jacobian=False)
    dec = lambda lg: [tok.decode([t]) for t in lg.topk(5).indices]   # noqa: E731
    print("temoin %r" % PROMPT_TEMOIN)
    print("  logit-lens bloc %d : %s" % (bloc, dec(ll[bloc][0])))
    print("  J-lens     bloc %d : %s" % (bloc, dec(jl[bloc][0])))
    print("  modele            : %s" % dec(ml[0]))
    enc = tok(PROMPT_TEMOIN, return_tensors="pt")
    if dm is None:
        enc = {k: v.to(dev) for k, v in enc.items()}
    with torch.no_grad():
        hs = hf(**enc, output_hidden_states=True).hidden_states
        h = hs[bloc + 1][0, -2]
        norme = model._final_norm
        attendu = hf.lm_head(norme(h.to(next(norme.parameters()).device)))
    cos = float(torch.nn.functional.cosine_similarity(ll[bloc][0].float().cpu(), attendu.float().cpu(), dim=0))
    print("  GARDE convention : cos(logit-lens, unembed(norm(hidden_states[%d]))) = %.5f" % (bloc + 1, cos))
    assert cos > 0.999, "GARDE CONVENTION DE COUCHE : cos %.4f, l indexation ne correspond pas a la chaine" % cos
    recap = dict(modele=a.modele, model_id=model_id, bloc=bloc, hs_layer=bloc + 1, n_prompts=a.n_prompts, stratifie=bool(a.stratifie),
                 dim_batch=a.dim_batch, max_seq_len=a.max_seq_len, md5_prompts=MD5_PROMPTS,
                 commit_jlens="581d398613e5602a5af361e1c34d3a92ea82ba8e", cos_convention=cos,
                 duree_min=(time.time() - t0) / 60.0)
    json.dump(recap, open(p_lens.replace(".pt", "_recap.json"), "w"), indent=1)
    print("duree totale %.1f min" % ((time.time() - t0) / 60.0))


if __name__ == "__main__":
    main()
