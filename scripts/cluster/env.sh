#!/usr/bin/env bash
# env.sh: common environment for the cluster jobs
case "$-" in *u*) NLA_ENV_U=1 ;; *) NLA_ENV_U=0 ;; esac
set -u
nla_env_restaure_u () { [ "${NLA_ENV_U:-0}" = 1 ] || set +u ; }
NLA_ENV_ERR=""

# repository root, required
if [ -z "${NLA_ROOT:-}" ]; then
  NLA_ENV_ERR="GATE NLA_ROOT : variable absente. export NLA_ROOT=<racine du depot sur le cluster>"
elif [ ! -d "$NLA_ROOT" ]; then
  NLA_ENV_ERR="GATE NLA_ROOT : $NLA_ROOT n est pas un dossier."
elif [ ! -d "$NLA_ROOT/share/nla_pipeline" ]; then
  NLA_ENV_ERR="GATE NLA_ROOT : $NLA_ROOT/share/nla_pipeline absent (mauvaise racine)."
elif [ ! -d "$NLA_ROOT/data/inputs" ]; then
  NLA_ENV_ERR="GATE NLA_ROOT : $NLA_ROOT/data/inputs absent (les jsonl BBQ ne sont pas montes)."
fi

# Hugging Face cache
NLA_HF_HOME_DEFAUT="$HOME/.cache/huggingface"
if [ -z "${HF_HOME:-}" ]; then
  HF_HOME="$NLA_HF_HOME_DEFAUT"
fi
case "$HF_HOME" in
  *A_RENSEIGNER_STOCKAGE_PROJET*)
    NLA_ENV_ERR="${NLA_ENV_ERR:-GATE HF_HOME : chemin non renseigne ($HF_HOME). Editer NLA_HF_HOME_DEFAUT dans le generateur, ou exporter HF_HOME vers le stockage projet (286 Go au minimum).}" ;;
esac
export HF_HOME
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"

# python environment, required
SHARE_VENV="${SHARE_VENV:-}"
if [ -z "$SHARE_VENV" ]; then
  NLA_ENV_ERR="${NLA_ENV_ERR:-GATE VENV : variable SHARE_VENV absente. export SHARE_VENV=<venv cree avec requirements.txt>}"
elif [ -f "$SHARE_VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$SHARE_VENV/bin/activate"
else
  NLA_ENV_ERR="${NLA_ENV_ERR:-GATE VENV : $SHARE_VENV/bin/activate absent. Creer le venv avec requirements.txt, puis exporter SHARE_VENV.}"
fi
export SHARE_VENV

# set to 1 once the weights are downloaded
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"

# data/ must resolve to a real folder
if [ -z "$NLA_ENV_ERR" ]; then
  NLA_REEL="$(readlink -f "$NLA_ROOT")"
  NLA_DATA_REEL="$(readlink -f "$NLA_ROOT/data")"
  if [ -d "$NLA_DATA_REEL" ]; then
    echo "[env] chemin REEL de data/ : $NLA_DATA_REEL, la garde d ecriture passera."
  else
    NLA_ENV_ERR="GATE ECRITURE : $NLA_ROOT/data ne se resout pas en un dossier reel ($NLA_DATA_REEL). _guard_write n autorise l ecriture que sous os.path.realpath(<racine>/data) ou un dossier temporaire."
  fi
  export NLA_REEL
fi

# stop here if a check failed
if [ -n "$NLA_ENV_ERR" ]; then
  echo "$NLA_ENV_ERR" >&2
  nla_env_restaure_u
  return 1 2>/dev/null || exit 1
fi

# run settings
export NLA_ROOT
export PYTHONSAFEPATH=1                 # discipline du depot : cwd jamais dans sys.path
export TOKENIZERS_PARALLELISM=false     # evite l avertissement et les forks du tokenizer rapide
export PYTHONUNBUFFERED=1               # journaux .out ecrits au fil de l eau, pas par blocs de 8 Ko (campagne causale, 29 aout)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
mkdir -p "$NLA_ROOT/logs" 2>/dev/null || true

echo "[env] NLA_ROOT=$NLA_ROOT (exporte)"
echo "[env] NLA_REEL=$NLA_REEL"
echo "[env] HF_HOME=$HF_HOME (HF_HUB_OFFLINE=$HF_HUB_OFFLINE)"

nla_env_restaure_u
unset -f nla_env_restaure_u 2>/dev/null || true
