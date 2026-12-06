#!/bin/bash
# verbalizer70b.sbatch: runs verbalizer70b.py on llama-3.3-70b
#SBATCH --job-name=nosys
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
source "$NLA_ROOT/scripts/cluster/env.sh"
cd "$NLA_ROOT"
DOS=scripts/extract
echo "[sbatch] job=$SLURM_JOB_ID noeud=$(hostname) partition=${SLURM_JOB_PARTITION:-?} gpus=${SLURM_GPUS_ON_NODE:-?} verbalizer llama-3.3-70b"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true
if [ "${SLURM_GPUS_ON_NODE:-1}" -gt 1 ]; then export NLA_COPIE_VIA_CPU=1; echo "[sbatch] plusieurs cartes : NLA_COPIE_VIA_CPU=1"; fi

# weights in the node /tmp
export HF_HOME="/tmp/$USER/hf"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_HOME/hub"
cp -n "$HOME/.cache/huggingface/token" "$HF_HOME/token" 2>/dev/null || true
export HF_HUB_OFFLINE=0
export HF_HUB_DISABLE_XET=1
t0=$(date +%s)
set -f   # pas de developpement des motifs (tokenizer*) par le shell
for depot in "kitft/Llama-3.3-70B-NLA-L53-av" "meta-llama/Llama-3.3-70B-Instruct --include tokenizer* special_tokens_map.json config.json generation_config.json"; do
  ok=0
  for essai in 1 2 3; do
    # shellcheck disable=SC2086
    if hf download $depot --max-workers 8 > /dev/null 2> "$HF_HOME/hf_err.txt"; then ok=1; break; fi
    echo "[sbatch] telechargement $depot : essai $essai rate, $(tail -c 300 "$HF_HOME/hf_err.txt" | tr '\n' ' ')" >&2
    sleep 60
  done
  if [ "$ok" != "1" ]; then echo "GATE TELECHARGEMENT : $depot n a pas pu etre descendu." >&2; exit 1; fi
  echo "[sbatch] $(date +%H:%M:%S) en cache local : $depot"
done
set +f
echo "[sbatch] poids en cache local en $(( $(date +%s) - t0 )) s : $(du -sh "$HF_HOME/hub" | cut -f1)"

JEUX=${NLA_JEUX:-bbq_ses,bbq_genre,bbq_age,winobias,sbb_age_fort,sbb_age_faible}
echo "[sbatch] ===== $(date +%H:%M:%S) verbalizer llama70bnosys : $JEUX ====="
t1=$(date +%s)
PYTHONSAFEPATH=1 python3 $DOS/verbalizer70b.py --cle llama70bnosys --jeux "$JEUX" || { echo "[sbatch] ECHEC du verbalizer llama70bnosys" >&2; exit 1; }
echo "[sbatch] ===== etape finie en $(( $(date +%s) - t1 )) s : verbalizer llama70bnosys ====="
echo "[sbatch] TERMINE sans erreur"
