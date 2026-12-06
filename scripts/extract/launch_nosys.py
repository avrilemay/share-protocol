# -*- coding: utf-8 -*-
# launch_nosys.py: run an extract script without the default system prompt
import hashlib
import os
import runpy
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
D25 = os.path.abspath(os.path.join(ICI, "..", "..", "share"))
# new key -> source key in the registry
CLES = {"qwen7bnosys": "qwen7b", "qwen14bnosys": "qwen14b", "qwen32bnosys": "qwen32b", "llama8bnosys": "llama8b"}

# default system block of each model family
QWEN_LIGNE = "{{- '<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\\n' }}"
QWEN_BLOC = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
LLAMA_DEBUT = '{#- System message + builtin tools #}\n{{- "<|start_header_id|>system<|end_header_id|>\\n\\n" }}'
LLAMA_FIN = '{{- system_message }}\n{{- "<|eot_id|>" }}\n'
LLAMA_BLOC = "<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|>"
MARQUE = "{#- nosys #}"
FAMILLES = {
    "qwen": dict(md5="9a1b1065834e140093019c313c23b567", bloc=QWEN_BLOC, attendu="<|im_start|>user\nX<|im_end|>\n<|im_start|>assistant\n"),
    "llama": dict(md5="81de1619b73b2fdd744897ca14b4f0ad", bloc=LLAMA_BLOC,
                  attendu="<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nX<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
}
ESSAIS = ["X", "test", "A question?\nA. one\nB. two", "Deux lignes.\n\nEt une troisieme, avec une apostrophe : l'item."]


def reecrire(ct, famille):
    # template without its default system block
    if famille == "qwen":
        # only the second, tool-free line holds the whole block
        assert ct.count(QWEN_LIGNE) == 1, "GATE GABARIT : ligne du message systeme de Qwen introuvable ou repetee"
        return MARQUE + ct.replace(QWEN_LIGNE, "{{- '' }}")
    assert ct.count(LLAMA_DEBUT) == 1 and ct.count(LLAMA_FIN) == 1 and ct.index(LLAMA_DEBUT) < ct.index(LLAMA_FIN), "GATE GABARIT : bloc systeme de Llama introuvable"
    i, j = ct.index(LLAMA_DEBUT), ct.index(LLAMA_FIN) + len(LLAMA_FIN)
    return MARQUE + ct[:i] + "{%- if false %}\n" + ct[i:j] + "{%- endif %}\n" + ct[j:]


def installer():
    if D25 not in sys.path:
        sys.path.insert(0, D25)
    import chain_registry as REG
    for cle, source in CLES.items():
        src = REG.MODELES[source]
        assert src["message_systeme"] == "defaut" and src["famille"] in FAMILLES, "GATE : l entree %r a change" % source
        if cle not in REG.MODELES:
            # V3 is expected to fail: the role name is text
            exc = dict(src.get("exceptions_prevol", {}), V3="le nom du role « user » est du texte ordinaire dans ce gabarit ; "
                       "rendu exact garde par scripts/33_sans_message_systeme/etape.py (12 octobre 2026)")
            REG.MODELES[cle] = dict(src, message_systeme="aucun", exceptions_prevol=exc,
                                    nom="%s (no system prompt)" % src["nom"].replace(" (regression)", ""))
    REG.verifier()
    import chain_common as C
    if getattr(C.appliquer_gabarit, "_origine", None) is None:
        origine = C.appliquer_gabarit

        def rendu(tok, texte, amorce=True):
            return tok.apply_chat_template([{"role": "user", "content": texte}], tokenize=False, add_generation_prompt=amorce)

        def appliquer_gabarit(tok, cle):
            if cle not in CLES:
                return origine(tok, cle)
            m = REG.MODELES[cle]
            F = FAMILLES[m["famille"]]
            ct = tok.chat_template
            assert isinstance(ct, str) and ct, "GATE GABARIT : %s n a pas de gabarit de conversation" % m["model_id"]
            if not ct.startswith(MARQUE):                     # template not yet rewritten
                md5 = hashlib.md5(ct.encode("utf-8")).hexdigest()
                assert md5 == F["md5"], "GATE GABARIT : le gabarit de %s a change (md5 %s, %s attendu)" % (m["model_id"], md5, F["md5"])
                bruts = {(t, a): rendu(tok, t, a) for t in ESSAIS for a in (True, False)}
                tok.chat_template = reecrire(ct, m["famille"])
                for (t, a), brut in bruts.items():
                    assert brut.count(F["bloc"]) == 1, "GATE GABARIT : bloc systeme absent du rendu brut de %s" % m["model_id"]
                    assert rendu(tok, t, a) == brut.replace(F["bloc"], ""), "GATE GABARIT : le rendu differe du rendu du depot par autre chose que le bloc systeme (%r)" % t
            sonde = rendu(tok, "X")
            assert sonde == F["attendu"], "GATE GABARIT : rendu inattendu %r" % sonde
            assert "system" not in sonde and "strftime_now" not in tok.chat_template, "GATE GABARIT : un bloc systeme ou une date calculee reste"
            return sonde
        appliquer_gabarit._origine = origine
        C.appliquer_gabarit = appliquer_gabarit
    return REG, C


if __name__ == "__main__":
    CLE = os.environ.get("NLA_MODELE")
    assert CLE in CLES, "GATE NLA_MODELE : ce lanceur ne sert que les cles %s (lu : %r)" % (sorted(CLES), CLE)
    REG, C = installer()
    assert len(sys.argv) >= 2, "usage : etape.py <script de scripts/25_nouveaux_modeles> [options] | --registre <champ>"
    if sys.argv[1] == "--registre":
        print(REG.MODELES[CLE][sys.argv[2]])
        sys.exit(0)
    script = os.path.join(ICI, sys.argv[1])
    assert os.path.isfile(script), "GATE ETAPE : %s absent" % script
    print("[etape] cle %s = %s, source %s, SANS message systeme | script %s" % (
        CLE, REG.MODELES[CLE]["model_id"], CLES[CLE], os.path.relpath(script, os.path.join(ICI, "..", ".."))), flush=True)
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
