#!/bin/bash
# submit.sh: submits the per-model jobs to the cluster
set -euo pipefail
export NLA_ROOT=${NLA_ROOT:-$PWD}
LOGS=logs
mkdir -p $LOGS
QUOI=${1:?chaine | jlens | etapes}
shift
CHAINE="00_preflight.py;01_measures.py;02_bbq.py --construct genre;02_bbq.py --construct age;02_bbq.py --construct ses;03_winobias.py;03b_winobias_rewrite.py;04_sbb.py"
JLENS="05_jlens.py --n-prompts 250 --stratifie --modele"

registre() {   # registre <cle> <champ>
  PYTHONSAFEPATH=1 python3 -c "
import sys; sys.path.insert(0, '$NLA_ROOT/share')
import chain_registry as R
print(R.MODELES['$1']['$2'])"
}

soumettre() {  # soumettre <nom> <cle> <etapes> <duree>
  local nom=$1 cle=$2 etapes=$3 duree=$4
  if [ "${FORCER:-0}" != "1" ] && grep -qs -- " $nom$" $LOGS/jobs.txt; then echo "deja soumis : $nom"; return 0; fi
  if squeue -u "$USER" -h -o "%j" | grep -qx -- "$nom"; then echo "deja en file : $nom"; return 0; fi
  local gpus mem extra=""
  gpus=$(registre $cle gpus); mem=$(registre $cle mem)
  [ "$gpus" -gt 1 ] && export NLA_COPIE_VIA_CPU=1 || unset NLA_COPIE_VIA_CPU
  [ "$gpus" -gt 1 ] && extra="--cpus-per-task=16"
  local job
  job=$(NLA_MODELE=$cle NLA_ETAPES="$etapes" sbatch --parsable --job-name=$nom --gres=gpu:$gpus --mem=$mem --time=$duree $extra scripts/cluster/chain.sbatch)
  [ -z "$job" ] && { echo "ECHEC soumission $nom"; return 1; }
  echo "$job $nom" | tee -a $LOGS/jobs.txt
}

case "$QUOI" in
  chaine) for cle in "$@"; do soumettre "ch_$cle" $cle "$CHAINE" 10:00:00; done ;;
  jlens)  for cle in "$@"; do soumettre "jl_$cle" $cle "$JLENS $cle" 12:00:00; done ;;
  etapes) cle=${1:?cle}; soumettre "et_${cle}_$(date +%H%M%S)" $cle "${2:?etapes}" ${3:-10:00:00} ;;
  *) echo "usage : soumettre.sh chaine|jlens|etapes ..." >&2; exit 2 ;;
esac
squeue -u "$USER" -o "%i %j %T %M %b %R"
