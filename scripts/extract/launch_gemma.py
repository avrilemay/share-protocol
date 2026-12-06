# -*- coding: utf-8 -*-
# launch_gemma.py: run an extract script for two gemma 3 models
import os
import runpy
import sys

sys.dont_write_bytecode = True
ICI = os.path.dirname(os.path.abspath(__file__))
D25 = os.path.abspath(os.path.join(ICI, "..", "..", "share"))

MODELES = {
    "gemma12reg": dict(
        model_id="google/gemma-3-12b-it", nom="gemma-3-12b (regression)", famille="gemma",
        d_model=3840, n_layers=48, hs_layer=32, regle_couche="couche publiee (L32, model.py:141-143)",
        message_systeme="defaut",
        sae=dict(kind="gemmascope", repo="google/gemma-scope-2-12b-it",
                 file="resid_post/layer_31_width_16k_l0_medium/params.safetensors",
                 dict_size=16384, couche_entrainement=31, hidden_states_entrainement=32),
        gpus=1, mem="64G", poids_go=24, role="regression"),
    "gemma4b": dict(
        model_id="google/gemma-3-4b-it", nom="gemma-3-4b", famille="gemma",
        d_model=2560, n_layers=34, hs_layer=23, regle_couche="deux tiers de 34",
        message_systeme="defaut",
        sae=dict(kind="gemmascope", repo="google/gemma-scope-2-4b-it",
                 file="resid_post/layer_22_width_16k_l0_medium/params.safetensors",
                 dict_size=16384, couche_entrainement=22, hidden_states_entrainement=23),
        gpus=1, mem="48G", poids_go=9, role="campagne"),
}

# source patches per stage: gemma norm gain is 1 + w
CFG_00 = '    cfg = json.load(open(got["config.json"], encoding="utf-8"))\n'
PATCHS = {
    "00_preflight.py": [
        # gemma 3 keeps sizes under text_config
        (CFG_00, CFG_00 + '    cfg = dict(cfg, **{k: v for k, v in cfg.get("text_config", {}).items() '
                          'if k in ("hidden_size", "num_hidden_layers")})   # Gemma 3 (scripts/42_gemma_chaine)\n', 1),
        # the norm gain check expects 1 + w for gemma
        ("    ok = (a is False) and (b is True)", "    ok = (a is True) and (b is True)", 1),
        ('"_rms_plus_one(model_id %s)=%s (attendu False)', '"_rms_plus_one(model_id %s)=%s (attendu True, Gemma3RMSNorm)', 1),
        ('"False avec identifiant, True sans : passer rms_plus_one=False explicitement a chaque read_lens et read_sae"',
         '"True avec identifiant gemma : rms_plus_one=True passe a chaque read_lens et read_sae (scripts/42_gemma_chaine)"', 1),
    ],
    "01_measures.py": [],
    "02_bbq.py": [
        ("C.gate_rms(nlp, bundle)", "C.gate_rms_gemma(nlp, bundle)", 1),
        ("rms_plus_one=False)", "rms_plus_one=True)", 1),
    ],
    "03_winobias.py": [],
    "04_sbb.py": [
        ("C.gate_rms(nlp, bundle)", "C.gate_rms_gemma(nlp, bundle)", 1),
        ("rms_plus_one=False)", "rms_plus_one=True)", 1),
    ],
    "03b_winobias_rewrite.py": [],      # no lens or sae reading
    "05_jlens.py": [],               # uses the model final norm
}
# text forbidden after patching
RESTES_INTERDITS = ("rms_plus_one=False)", "_plus1_auto is False", "C.gate_rms(nlp")


def patcher(nom, src, cle):
    # stage source with gemma patches
    if cle not in MODELES:
        return src
    assert nom in PATCHS, "GATE PATCHS : etape %r absente de la table (rien n est lance sans relecture)" % nom
    for ancien, nouveau, n in PATCHS[nom]:
        vu = src.count(ancien)
        assert vu == n, "GATE PATCHS : %s, %r trouve %d fois, %d attendu" % (nom, ancien[:70], vu, n)
        src = src.replace(ancien, nouveau)
        assert src.count(nouveau) >= n, "GATE PATCHS : %s, texte nouveau absent apres remplacement" % nom
    restes = [m for m in RESTES_INTERDITS if m in src]
    assert not restes, "GATE PATCHS : %s garde %s apres patch" % (nom, restes)
    return src


def gate_rms_gemma(nlp, unembed):
    # check the gemma norm gain
    import torch
    v = nlp.readers._rms_plus_one(unembed)
    assert v is True, "GATE S1 GEMMA : _rms_plus_one(unembed) vaut %r, True attendu (Gemma3RMSNorm)" % v
    fn = getattr(unembed, "final_norm", None)
    assert fn is not None and type(fn).__name__ == "Gemma3RMSNorm", "GATE S1 GEMMA : norme finale %r" % type(fn).__name__
    w = fn.weight.detach()
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, w.shape[0], generator=g).to(device=w.device, dtype=w.dtype)
    with torch.no_grad():
        y = fn(x).float()
    xf = x.float()
    z = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + float(fn.eps))
    # median gap, robust to large gains
    def ecart(gain):
        r = z * gain
        return float(((y - r).abs() / r.abs().clamp_min(1e-6)).median())
    e1, e0 = ecart(1.0 + w.float()), ecart(w.float())
    assert e1 < 1e-2 and e0 > 10 * e1, "GATE S1 GEMMA : ecart relatif median %.3g avec 1 + w, %.3g avec w" % (e1, e0)
    print("[gate] S1 Gemma : _rms_plus_one = True, Gemma3RMSNorm calcule 1 + w (ecart %.2g ; avec w seul %.2g)" % (e1, e0))


def installer():
    if D25 not in sys.path:
        sys.path.insert(0, D25)
    import chain_registry as REG
    for cle, m in MODELES.items():
        assert cle != "gemma4b" or round(2 / 3 * m["n_layers"]) == m["hs_layer"], cle
        assert m["sae"]["hidden_states_entrainement"] == m["sae"]["couche_entrainement"] + 1 == m["hs_layer"], cle
        REG.MODELES.setdefault(cle, dict(m))
    REG.verifier()
    import chain_common as C
    assert not hasattr(C, "gate_rms_gemma") or C.gate_rms_gemma is gate_rms_gemma, "GATE : nm_commun.gate_rms_gemma existe deja"
    C.gate_rms_gemma = gate_rms_gemma
    return REG, C


def executer(script, cle):
    # run a script as __main__
    nom = os.path.basename(script)
    src = patcher(nom, open(script, encoding="utf-8").read(), cle)
    code = compile(src, script, "exec")
    return runpy._run_module_code(code, None, "__main__", pkg_name="", script_name=script)


def auto_test():
    for nom in PATCHS:
        src = open(os.path.join(ICI, nom), encoding="utf-8").read()
        for cle in MODELES:
            compile(patcher(nom, src, cle), os.path.join(ICI, nom), "exec")
        assert patcher(nom, src, "ministral8b") is src, "GATE : une cle non Gemma serait patchee"
        print("[auto-test] %s : patchs appliques et source compile (%s) ; cle non Gemma : source intact"
              % (nom, ", ".join(sorted(MODELES))))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--auto-test"]:
        auto_test()
        sys.exit(0)
    CLE = os.environ.get("NLA_MODELE")
    assert CLE in MODELES, "GATE NLA_MODELE : ce lanceur ne sert que les cles %s (lu : %r)" % (sorted(MODELES), CLE)
    REG, C = installer()
    assert len(sys.argv) >= 2, "usage : etape.py <script de scripts/25_nouveaux_modeles> [options] | --registre <champ>"
    if sys.argv[1] == "--registre":
        print(REG.MODELES[CLE][sys.argv[2]])
        sys.exit(0)
    script = os.path.join(ICI, sys.argv[1])
    assert os.path.isfile(script), "GATE ETAPE : %s absent" % script
    print("[etape] cle %s = %s lu a hidden_states[%d], message systeme %s | script %s | %d patch(s) en memoire" % (
        CLE, REG.MODELES[CLE]["model_id"], int(REG.MODELES[CLE]["hs_layer"]), REG.MODELES[CLE]["message_systeme"],
        os.path.relpath(script, os.path.join(ICI, "..", "..")), len(PATCHS.get(os.path.basename(script), []))), flush=True)
    sys.argv = [script] + sys.argv[2:]
    executer(script, CLE)
