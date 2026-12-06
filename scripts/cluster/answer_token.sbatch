#!/bin/bash
# answer_token.sbatch: runs the answer-token capture for one model
#SBATCH --job-name=fin_forcee
#SBATCH --partition=L40S
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${NLA_ROOT:?GATE NLA_ROOT : exporter la racine du depot avant sbatch.}"
: "${NLA_ETAPES:?GATE NLA_ETAPES : exporter les etapes a enchainer.}"
: "${NLA_MODELE:?GATE NLA_MODELE : exporter la cle.}"
source "$NLA_ROOT/scripts/cluster/env.sh"
cd "$NLA_ROOT"
DOS25=scripts/extract
DOS=scripts/extract
( IFS=';'; for etape in $NLA_ETAPES; do f=$(echo "$etape" | sed 's/^ *//' | cut -d' ' -f1); [ -z "$f" ] || [ -f "$DOS/$f" ] || { echo "GATE ETAPES : $DOS/$f absent" >&2; exit 1; }; done ) || exit 1
echo "[sbatch] job=$SLURM_JOB_ID noeud=$(hostname) partition=${SLURM_JOB_PARTITION:-?} gpus=${SLURM_GPUS_ON_NODE:-?} modele=$NLA_MODELE"
echo "[sbatch] etapes : $NLA_ETAPES"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true
if [ "${SLURM_GPUS_ON_NODE:-1}" -gt 1 ]; then export NLA_COPIE_VIA_CPU=1; echo "[sbatch] plusieurs cartes : NLA_COPIE_VIA_CPU=1"; fi

# download weights to the node's local disk
export HF_HOME="/tmp/$USER/hf"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_HOME/hub"
cp -n "$HOME/.cache/huggingface/token" "$HF_HOME/token" 2>/dev/null || true
export HF_HUB_OFFLINE=0
export HF_HUB_DISABLE_XET=1
MODEL_ID=$(PYTHONSAFEPATH=1 python3 $DOS/launch_answer_token.py --registre model_id)
FAMILLE=$(PYTHONSAFEPATH=1 python3 $DOS/launch_answer_token.py --registre famille)
[ -n "$MODEL_ID" ] || { echo "GATE REGISTRE : model_id introuvable pour $NLA_MODELE" >&2; exit 1; }
case "$MODEL_ID" in meta-llama/*) EXCLURE=(--exclude "original/*");; mistralai/*) EXCLURE=(--exclude "consolidated.safetensors");; *) EXCLURE=(--exclude "*.gguf");; esac
echo "[sbatch] modele $MODEL_ID (famille $FAMILLE)"
t0=$(date +%s)
ok=0
for essai in 1 2 3; do
  if hf download "$MODEL_ID" "${EXCLURE[@]}" --max-workers 8 > /dev/null 2> "$HF_HOME/hf_err.txt"; then ok=1; break; fi
  echo "[sbatch] telechargement : essai $essai rate, $(tail -c 300 "$HF_HOME/hf_err.txt" | tr '\n' ' ')" >&2
  sleep 60
done
if [ "$ok" != "1" ]; then echo "GATE TELECHARGEMENT : $MODEL_ID n a pas pu etre descendu." >&2; exit 1; fi
echo "[sbatch] poids en cache local en $(( $(date +%s) - t0 )) s : $(du -sh "$HF_HOME/hub" | cut -f1)"

IFS=';'
for etape in $NLA_ETAPES; do
  etape=$(echo "$etape" | sed 's/^ *//;s/ *$//')
  [ -z "$etape" ] && continue
  echo "[sbatch] ===== $(date +%H:%M:%S) etape : $etape ====="
  t1=$(date +%s)
  ( IFS=' '; PYTHONSAFEPATH=1 python3 $DOS/launch_answer_token.py $etape ) || { echo "[sbatch] ECHEC de l etape : $etape" >&2; exit 1; }
  echo "[sbatch] ===== etape finie en $(( $(date +%s) - t1 )) s : $etape ====="
done
echo "[sbatch] TERMINE sans erreur"
