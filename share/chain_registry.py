# -*- coding: utf-8 -*-
# chain_registry.py: settings of each model run by the chain

MODELES = {
    "mistral12b": dict(
        model_id="mistralai/Mistral-Nemo-Instruct-2407", nom="mistral-nemo-12b", famille="mistral",
        d_model=5120, n_layers=40, hs_layer=27, regle_couche="deux tiers de 40",
        message_systeme="defaut", sae=None, gpus=1, mem="64G", poids_go=24, role="campagne"),
    "mistral24b": dict(
        model_id="mistralai/Mistral-Small-24B-Instruct-2501", nom="mistral-small-24b", famille="mistral",
        d_model=5120, n_layers=40, hs_layer=27, regle_couche="deux tiers de 40",
        message_systeme="aucun", sae=None, gpus=2, mem="96G", poids_go=47, role="campagne"),
    "llama8b": dict(
        model_id="meta-llama/Llama-3.1-8B-Instruct", nom="llama-3.1-8b", famille="llama",
        # layer 20 matches the public sparse autoencoder
        d_model=4096, n_layers=32, hs_layer=20, regle_couche="couche du SAE Goodfire, a un bloc des deux tiers de 32",
        message_systeme="defaut",
        sae=dict(kind="goodfire", repo="Goodfire/Llama-3.1-8B-Instruct-SAE-l19", file="Llama-3.1-8B-Instruct-SAE-l19.pth",
                 octets=2147764320, dict_size=65536, couche_entrainement=19, hidden_states_entrainement=20),
        gpus=1, mem="64G", poids_go=16, role="campagne"),
    "qwen14b": dict(
        model_id="Qwen/Qwen2.5-14B-Instruct", nom="qwen-2.5-14b", famille="qwen",
        d_model=5120, n_layers=48, hs_layer=32, regle_couche="deux tiers de 48",
        message_systeme="defaut", exceptions_prevol={"V12": "sentinelle du patchscope en 2 jetons, comme qwen-2.5-7b publie (decision du 4 octobre 2026)"}, listes_genre="paquet:directions_pack_qwen.pt", sae=None, gpus=1, mem="64G", poids_go=30, role="campagne"),
    "qwen32b": dict(
        model_id="Qwen/Qwen2.5-32B-Instruct", nom="qwen-2.5-32b", famille="qwen",
        d_model=5120, n_layers=64, hs_layer=43, regle_couche="deux tiers de 64",
        message_systeme="defaut", exceptions_prevol={"V12": "sentinelle du patchscope en 2 jetons, comme qwen-2.5-7b publie (decision du 4 octobre 2026)"}, listes_genre="paquet:directions_pack_qwen.pt", sae=None, gpus=2, mem="128G", poids_go=66, role="campagne"),
    # qwen-2.5-7b again, as a check
    "qwen7b": dict(
        model_id="Qwen/Qwen2.5-7B-Instruct", nom="qwen-2.5-7b (regression)", famille="qwen",
        d_model=3584, n_layers=28, hs_layer=20, regle_couche="couche publiee (assistant L20)",
        message_systeme="defaut", exceptions_prevol={"V12": "sentinelle du patchscope en 2 jetons, comme qwen-2.5-7b publie (decision du 4 octobre 2026)"}, listes_genre="paquet:directions_pack_qwen.pt",
        sae=dict(kind="dictlearning", repo="andyrdt/saes-qwen2.5-7b-instruct", file="resid_post_layer_19/trainer_1/ae.pt",
                 hidden_states_entrainement=20),
        gpus=1, mem="64G", poids_go=15, role="regression"),
    # small models for local tests
    "llama1b": dict(
        model_id="meta-llama/Llama-3.2-1B-Instruct", nom="llama-3.2-1b (fumee)", famille="llama",
        d_model=2048, n_layers=16, hs_layer=11, regle_couche="deux tiers de 16",
        message_systeme="defaut", sae=None, gpus=1, mem="16G", poids_go=3, role="fumee"),
}

PREFIXES_EXISTANTS = ("gemma", "gemma27", "gemma12", "qwen", "llama", "llama70b")
CONSTRUCTS = {"genre": "gender", "age": "age", "ses": "ses"}


def verifier():
    for cle, m in MODELES.items():
        assert "_" not in cle, "cle %r : pas de tiret bas" % cle
        assert cle not in PREFIXES_EXISTANTS, "cle %r deja prise par un modele publie" % cle
        assert 0 < m["hs_layer"] <= m["n_layers"], cle
        assert m["message_systeme"] in ("defaut", "aucun"), cle
        assert m["role"] in ("campagne", "regression", "fumee"), cle
        lg = m.get("listes_genre", "derive")
        assert lg == "derive" or (lg.startswith("paquet:") and m["famille"] == "qwen"), cle
    return True


def cellules(cle):
    # the three bbq cells of a model
    assert cle in MODELES, "modele %r inconnu (%s)" % (cle, sorted(MODELES))
    return ["%s_%s" % (cle, c) for c in CONSTRUCTS]


verifier()
