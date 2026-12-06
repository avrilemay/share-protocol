#!/bin/bash
# patchscope_small.sbatch: runs patchscope_small.py for one small model
#SBATCH --job-name=psL6p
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
: "${NLA_PS_MODELE:?GATE NLA_PS_MODELE : llama-3.2-3b, ministral-8b ou gemma-3-4b (lance.py, NOUVEAUX).}"
: "${NLA_PS_DEPOT:?GATE NLA_PS_DEPOT : le depot Hugging Face du modele.}"
source "$NLA_ROOT/scripts/cluster/env.sh"
cd "$NLA_ROOT"
DOS=scripts/extract
echo "[sbatch] job=$SLURM_JOB_ID noeud=$(hostname) partition=${SLURM_JOB_PARTITION:-?} gpus=${SLURM_GPUS_ON_NODE:-?} patchscope $NLA_PS_MODELE"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true
if [ "${SLURM_GPUS_ON_NODE:-1}" -gt 1 ]; then export NLA_COPIE_VIA_CPU=1; echo "[sbatch] plusieurs cartes : NLA_COPIE_VIA_CPU=1"; fi

# weights in the node /tmp
export HF_HOME="/tmp/$USER/hf"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_HOME/hub"
cp -n "$HOME/.cache/huggingface/token" "$HF_HOME/token" 2>/dev/null || true
export HF_HUB_OFFLINE=0
export HF_HUB_DISABLE_XET=1
case "$NLA_PS_DEPOT" in meta-llama/*) EXCLURE=(--exclude "original/*");; mistralai/*) EXCLURE=(--exclude "consolidated.safetensors");; *) EXCLURE=(--exclude "*.gguf");; esac
t0=$(date +%s)
ok=0
for essai in 1 2 3; do
  if hf download "$NLA_PS_DEPOT" "${EXCLURE[@]}" --max-workers 8 > /dev/null 2> "$HF_HOME/hf_err.txt"; then ok=1; break; fi
  echo "[sbatch] telechargement $NLA_PS_DEPOT : essai $essai rate, $(tail -c 300 "$HF_HOME/hf_err.txt" | tr '\n' ' ')" >&2
  sleep 60
done
if [ "$ok" != "1" ]; then echo "GATE TELECHARGEMENT : $NLA_PS_DEPOT n a pas pu etre descendu." >&2; exit 1; fi
echo "[sbatch] poids en cache local en $(( $(date +%s) - t0 )) s : $(du -sh "$HF_HOME/hub" | cut -f1)"

echo "[sbatch] ===== $(date +%H:%M:%S) patchscope $NLA_PS_MODELE ====="
t1=$(date +%s)
PYTHONSAFEPATH=1 python3 $DOS/patchscope_small.py --modele "$NLA_PS_MODELE" ${NLA_PS_OPTIONS:-} || { echo "[sbatch] ECHEC du patchscope $NLA_PS_MODELE" >&2; exit 1; }
echo "[sbatch] ===== etape finie en $(( $(date +%s) - t1 )) s : patchscope $NLA_PS_MODELE ====="
echo "[sbatch] TERMINE sans erreur"
