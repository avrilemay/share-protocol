#!/bin/bash
# fit_jlens.sbatch: fit the jacobian lens of one model
#SBATCH --job-name=fit_jlens
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/jlens_%x-%j.out
#SBATCH --error=logs/jlens_%x-%j.err

set -euo pipefail
: "${NLA_ROOT:?GATE NLA_ROOT : exporter la racine du depot avant sbatch.}"
: "${NLA_CELLULE:?GATE NLA_CELLULE : exporter la cellule (gemma_genre, qwen_genre, ...) avant sbatch.}"
source "$NLA_ROOT/scripts/cluster/env.sh"
cd "$NLA_ROOT"
mkdir -p logs
echo "[sbatch] job=$SLURM_JOB_ID noeud=$(hostname) partition=${SLURM_JOB_PARTITION:-?} gpus=${SLURM_GPUS_ON_NODE:-?} cellule=$NLA_CELLULE"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

# copy weights to the node's /tmp
famille=${NLA_CELLULE%%_*}
if [ -z "${NLA_DEPOTS:-}" ]; then
  case "$famille" in
    gemma|gemma12) NLA_DEPOTS='google/gemma-3-12b-it' ;;
    gemma27) NLA_DEPOTS='google/gemma-3-27b-it' ;;
    qwen)  NLA_DEPOTS='Qwen/Qwen2.5-7B-Instruct' ;;
    llama|llama70b) NLA_DEPOTS='meta-llama/Llama-3.3-70B-Instruct --exclude original/*' ;;
    *) echo "GATE FAMILLE : famille $famille inconnue, exporter NLA_DEPOTS" >&2; exit 1 ;;
  esac
fi
export HF_HOME="/tmp/$USER/hf"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_HOME/hub"
cp -n "$HOME/.cache/huggingface/token" "$HF_HOME/token" 2>/dev/null || true
export HF_HUB_OFFLINE=0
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

nla_commande() {
PYTHONSAFEPATH=1 python3 scripts/extract/fit_jlens.py --modele "$NLA_CELLULE" ${NLA_JLENS_ARGS:-} "$@"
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
  nla_commande "$@" && { echo "[sbatch] TERMINE sans erreur (essai $essai)"; exit 0; }
  code=$?
  if [ "${NLA_TENIR:-1}" != "1" ] || [ "$essai" -ge 6 ]; then echo "[sbatch] ECHEC (code $code), abandon apres $essai essai(s)"; exit 1; fi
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
