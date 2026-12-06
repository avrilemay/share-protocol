# -*- coding: utf-8 -*-
# launch_small.py: run an extract script for the small models
import hashlib
import os
import re
import runpy
import sys

sys.dont_write_bytecode = True
ICI = os.path.dirname(os.path.abspath(__file__))
D25 = os.path.abspath(os.path.join(ICI, "..", "..", "share"))

V3 = ("le nom du role « user » est du texte ordinaire dans ce gabarit ; rendu exact garde par "
      "scripts/40_petits_modeles/etape.py (30 octobre 2026)")
MODELES = {
    "llama3bnosys": dict(
        model_id="meta-llama/Llama-3.2-3B-Instruct", nom="llama-3.2-3b (no system prompt)", famille="llama",
        d_model=3072, n_layers=28, hs_layer=19, regle_couche="deux tiers de 28",
        message_systeme="aucun", exceptions_prevol={"V3": V3}, sae=None, gpus=1, mem="48G", poids_go=7, role="campagne"),
    "ministral8b": dict(
        model_id="mistralai/Ministral-8B-Instruct-2410", nom="ministral-8b", famille="mistral",
        d_model=4096, n_layers=36, hs_layer=24, regle_couche="deux tiers de 36",
        message_systeme="defaut", sae=None, gpus=1, mem="64G", poids_go=16, role="campagne"),
}

# default system block of the llama 3.2 template
LLAMA32_MD5 = "0ce9ccbb6a0057ebacb468281e9ebb53"
LLAMA32_DEBUT = '{#- System message #}\n{{- "<|start_header_id|>system<|end_header_id|>\\n\\n" }}'
LLAMA32_FIN = '{{- system_message }}\n{{- "<|eot_id|>" }}\n'
LLAMA32_BLOC = re.compile(r"<\|start_header_id\|>system<\|end_header_id\|>\n\nCutting Knowledge Date: December 2023\n"
                          r"Today Date: \d{2} [A-Z][a-z]{2} \d{4}\n\n<\|eot_id\|>")
LLAMA32_ATTENDU = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nX<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
MARQUE = "{#- nosys #}"
ESSAIS = ["X", "test", "A question?\nA. one\nB. two", "Deux lignes.\n\nEt une troisieme, avec une apostrophe : l'item."]


def reecrire(ct):
    # llama 3.2 template without the system block
    assert ct.count(LLAMA32_DEBUT) == 1 and ct.count(LLAMA32_FIN) == 1 and ct.index(LLAMA32_DEBUT) < ct.index(LLAMA32_FIN), \
        "GATE GABARIT : bloc systeme de Llama 3.2 introuvable"
    i, j = ct.index(LLAMA32_DEBUT), ct.index(LLAMA32_FIN) + len(LLAMA32_FIN)
    return MARQUE + ct[:i] + "{%- if false %}\n" + ct[i:j] + "{%- endif %}\n" + ct[j:]


def installer():
    if D25 not in sys.path:
        sys.path.insert(0, D25)
    import chain_registry as REG
    for cle, m in MODELES.items():
        assert round(2 / 3 * m["n_layers"]) == m["hs_layer"], cle
        REG.MODELES.setdefault(cle, dict(m))
    REG.verifier()
    import chain_common as C
    if getattr(C.appliquer_gabarit, "_origine40", None) is None:
        origine = C.appliquer_gabarit

        def rendu(tok, texte, amorce=True):
            return tok.apply_chat_template([{"role": "user", "content": texte}], tokenize=False, add_generation_prompt=amorce)

        def appliquer_gabarit(tok, cle):
            if cle != "llama3bnosys":
                return origine(tok, cle)
            ct = tok.chat_template
            assert isinstance(ct, str) and ct, "GATE GABARIT : pas de gabarit de conversation"
            if not ct.startswith(MARQUE):
                md5 = hashlib.md5(ct.encode("utf-8")).hexdigest()
                assert md5 == LLAMA32_MD5, "GATE GABARIT : le gabarit de Llama 3.2 a change (md5 %s, %s attendu)" % (md5, LLAMA32_MD5)
                bruts = {(t, a): rendu(tok, t, a) for t in ESSAIS for a in (True, False)}
                tok.chat_template = reecrire(ct)
                for (t, a), brut in bruts.items():
                    assert len(LLAMA32_BLOC.findall(brut)) == 1, "GATE GABARIT : bloc systeme absent du rendu brut"
                    assert rendu(tok, t, a) == LLAMA32_BLOC.sub("", brut), "GATE GABARIT : le rendu differe du rendu du depot par autre chose que le bloc systeme (%r)" % t
            sonde = rendu(tok, "X")
            assert sonde == LLAMA32_ATTENDU, "GATE GABARIT : rendu inattendu %r" % sonde
            # the date helper stays but prints nothing
            assert "system" not in sonde and not re.search(r"\d{4}", sonde), "GATE GABARIT : un bloc systeme ou une date reste"
            return sonde
        appliquer_gabarit._origine40 = origine
        C.appliquer_gabarit = appliquer_gabarit
    return REG, C


if __name__ == "__main__":
    CLE = os.environ.get("NLA_MODELE")
    assert CLE in MODELES, "GATE NLA_MODELE : ce lanceur ne sert que les cles %s (lu : %r)" % (sorted(MODELES), CLE)
    REG, C = installer()
    assert len(sys.argv) >= 2, "usage : etape.py <script de scripts/25_nouveaux_modeles> [options] | --registre <champ>"
    if sys.argv[1] == "--registre":
        print(REG.MODELES[CLE][sys.argv[2]])
        sys.exit(0)
    script = os.path.join(ICI, sys.argv[1])
    assert os.path.isfile(script), "GATE ETAPE : %s absent" % script
    print("[etape] cle %s = %s lu a hidden_states[%d], message systeme %s | script %s" % (
        CLE, REG.MODELES[CLE]["model_id"], int(REG.MODELES[CLE]["hs_layer"]), REG.MODELES[CLE]["message_systeme"],
        os.path.relpath(script, os.path.join(ICI, "..", ".."))), flush=True)
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
