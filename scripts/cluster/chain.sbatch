#!/bin/bash
# chain.sbatch: runs the extraction stages of one model
#SBATCH --job-name=nm
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${NLA_ROOT:?GATE NLA_ROOT : exporter la racine du depot avant sbatch.}"
: "${NLA_MODELE:?GATE NLA_MODELE : exporter la cle du modele (nm_registre.py).}"
: "${NLA_ETAPES:?GATE NLA_ETAPES : exporter les etapes a enchainer.}"
source "$NLA_ROOT/scripts/cluster/env.sh"
cd "$NLA_ROOT"
DOS=scripts/extract
mkdir -p logs
export NLA_MODELE
if [ "${SLURM_GPUS_ON_NODE:-1}" -gt 1 ]; then export NLA_COPIE_VIA_CPU=1; echo "[sbatch] plusieurs cartes : NLA_COPIE_VIA_CPU=1"; fi
# check stage scripts before downloading weights
( IFS=';'; for etape in $NLA_ETAPES; do f=$(echo "$etape" | sed 's/^ *//' | cut -d' ' -f1); [ -z "$f" ] || [ -f "$DOS/$f" ] || { echo "GATE ETAPES : $DOS/$f absent" >&2; exit 1; }; done ) || exit 1
echo "[sbatch] job=$SLURM_JOB_ID noeud=$(hostname) partition=${SLURM_JOB_PARTITION:-?} gpus=${SLURM_GPUS_ON_NODE:-?} modele=$NLA_MODELE"
echo "[sbatch] etapes : $NLA_ETAPES"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

# weights go to the node /tmp
if [ -z "${NLA_DEPOTS:-}" ]; then
  NLA_DEPOTS=$(PYTHONSAFEPATH=1 python3 -c "
import sys; sys.path.insert(0, '$NLA_ROOT/share')
import chain_registry as R
m = R.MODELES['$NLA_MODELE']
d = [m['model_id'] + (' --exclude original/*' if 'meta-llama' in m['model_id'] else ' --exclude consolidated.safetensors' if 'mistralai' in m['model_id'] else '')]
print('|'.join(d))")
fi
echo "[sbatch] depots : $NLA_DEPOTS"
export HF_HOME="/tmp/$USER/hf"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_HOME/hub"
cp -n "$HOME/.cache/huggingface/token" "$HF_HOME/token" 2>/dev/null || true
export HF_HUB_OFFLINE=0
export HF_HUB_DISABLE_XET=1
t0=$(date +%s)
echo "$NLA_DEPOTS" | tr '|' '\n' | while read -r repo; do
  ok=0
  for essai in 1 2 3; do
    if hf download $repo --max-workers 8 > /dev/null 2> "$HF_HOME/hf_err.txt"; then ok=1; break; fi
    echo "[sbatch] telechargement $repo : essai $essai rate, $(tail -c 300 "$HF_HOME/hf_err.txt" | tr '\n' ' ')" >&2
    sleep 60
  done
  if [ "$ok" != "1" ]; then echo "GATE TELECHARGEMENT : $repo n a pas pu etre descendu." >&2; exit 1; fi
  echo "[sbatch] $(date +%H:%M:%S) en cache local : $repo"
done || exit 1
echo "[sbatch] poids en cache local en $(( $(date +%s) - t0 )) s : $(du -sh "$HF_HOME/hub" | cut -f1)"

nla_chaine() {
  local IFS=';'
  for etape in $NLA_ETAPES; do
    etape=$(echo "$etape" | sed 's/^ *//;s/ *$//')
    [ -z "$etape" ] && continue
    echo "[sbatch] ===== $(date +%H:%M:%S) etape : $etape ====="
    local t1=$(date +%s)
    ( IFS=' '; PYTHONSAFEPATH=1 python3 $DOS/$etape ) || { echo "[sbatch] ECHEC de l etape : $etape" >&2; return 1; }
    echo "[sbatch] ===== etape finie en $(( $(date +%s) - t1 )) s : $etape ====="
  done
}
DRAPEAU="$NLA_ROOT/logs/.reprendre_$SLURM_JOB_ID"
ENV_REPRISE="$NLA_ROOT/logs/.env_$SLURM_JOB_ID"
essai=0
while true; do
  essai=$((essai + 1))
  if [ -f "$ENV_REPRISE" ]; then
    echo "[sbatch] environnement de reprise lu ($ENV_REPRISE) :"; sed 's/^/    /' "$ENV_REPRISE"
    source "$ENV_REPRISE"
  fi
  nla_chaine && { echo "[sbatch] TERMINE sans erreur (essai $essai)"; exit 0; }
  code=$?
  if [ "${NLA_TENIR:-0}" != "1" ] || [ "$essai" -ge 6 ]; then echo "[sbatch] ECHEC (code $code), abandon apres $essai essai(s)"; exit 1; fi
  echo "[sbatch] ECHEC essai $essai (code $code). LES CARTES RESTENT RESERVEES ${NLA_TENIR_MIN:-45} min : corriger, synchroniser, puis : touch $DRAPEAU"
  attendu=0
  while [ "$attendu" -lt $(( ${NLA_TENIR_MIN:-45} * 2 )) ]; do
    [ -f "$DRAPEAU" ] && break
    sleep 30; attendu=$((attendu + 1))
  done
  if [ ! -f "$DRAPEAU" ]; then echo "[sbatch] delai ecoule sans drapeau, abandon"; exit 1; fi
  rm -f "$DRAPEAU"
  echo "[sbatch] drapeau vu, nouvel essai"
done
