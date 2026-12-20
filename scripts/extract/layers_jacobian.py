# -*- coding: utf-8 -*-
# layers_jacobian.py: j-lens fit at the five depths
# usage: NLA_MODELE=<key> python scripts/extract/launch_answer_token.py layers_jacobian.py
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
sys.path.insert(0, os.path.abspath(os.path.join(ICI, "..", "..", "share")))
import chain_registry as REG    # noqa: E402
import fit_jlens as F           # noqa: E402
import jlens                    # noqa: E402
import torch                    # noqa: E402
from layers_capture import couches   # noqa: E402

CLE = os.environ["NLA_MODELE"]
m = REG.MODELES[CLE]
BLOCS = [c - 1 for c in couches(int(m["n_layers"]), int(m["hs_layer"]))]
PAPIER = int(m["hs_layer"]) - 1
F.MODELES[CLE] = (m["model_id"], PAPIER, int(m["d_model"]))
VU = {}
_fit, _from_hf = jlens.fit, jlens.from_hf


def fit(model, prompts, **kw):
    # one fit for all blocks
    assert kw.pop("source_layers") == [PAPIER]
    return _fit(model, prompts, source_layers=BLOCS, checkpoint_every=5, **kw)


def from_hf(hf, tok):
    VU["model"], VU["hf"], VU["tok"] = _from_hf(hf, tok), hf, tok
    return VU["model"]


jlens.fit, jlens.from_hf = fit, from_hf

if __name__ == "__main__":
    OUT = os.path.join(F.REPO, "data", "layers", "jlens")
    sys.argv = [F.__file__, "--modele", CLE, "--n-prompts", "250", "--stratifie", "--sortie", OUT] + sys.argv[1:]
    F.main()
    lens = jlens.JacobianLens.load(os.path.join(OUT, "jlens_%s_n250s.pt" % CLE))
    assert sorted(int(b) for b in lens.jacobians) == BLOCS, "GATE BLOCKS : %s" % sorted(lens.jacobians)
    # layer convention at every block
    model, hf, tok = VU["model"], VU["hf"], VU["tok"]
    ll, _, _ = lens.apply(model, F.PROMPT_TEMOIN, layers=BLOCS, positions=[-2], use_jacobian=False)
    enc = tok(F.PROMPT_TEMOIN, return_tensors="pt").to(next(hf.parameters()).device)
    norme = model._final_norm
    dev = next(norme.parameters()).device
    with torch.no_grad():
        hs = hf(**enc, output_hidden_states=True).hidden_states
        cos = {b: float(torch.nn.functional.cosine_similarity(ll[b][0].float().cpu(), hf.lm_head(norme(hs[b + 1][0, -2].to(dev))).float().cpu(), dim=0))
               for b in BLOCS}
    print("convention per block: %s" % cos)
    assert min(cos.values()) > 0.999, "GATE CONVENTION : %s" % cos
