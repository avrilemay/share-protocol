# SHARE

Code and data for the SHARE protocol (skew, hidden-state score, average, rank, evaluate). SHARE tests whether the score of an interpretability method correlates with the skew of a model. The paper covers 12 models, 8 methods and 5 benchmark attributes, 381 combinations.

## Layout

```
share/               shared modules, the eight methods are in share/nla_pipeline/readers.py
scripts/extract/     GPU stages: prompts, skew, hidden states, per-prompt scores
scripts/cluster/     Slurm launchers of the GPU stages
scripts/score/       per-model scores from the GPU outputs
scripts/tables/      main table, ranking and figures
scripts/appendix/    appendix tables
scripts/controls/    chance controls
scripts/data/        builders of the WinoBias items, the rewritten WinoBias question and the SBB prompts
scripts/evaluate.py  the 381 combinations from results/
data/                benchmark inputs and word lists
results/             per-prompt and per-question results, tables of the paper
```

## Setup

```
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Without a GPU

```
python scripts/evaluate.py
```

This recomputes the 381 combinations of the main table from `results/` and compares them with `results/cells.csv`.

## Running a model

Each model goes through the GPU stages of `scripts/extract`, launched with Slurm from `scripts/cluster`, then through the CPU scoring of `scripts/score`. For llama-3.2-3b:

```
export NLA_ROOT=$PWD SHARE_VENV=$PWD/.venv
mkdir -p logs
NLA_MODELE=llama3bnosys NLA_ETAPES="00_preflight.py;01_measures.py;02_bbq.py --construct genre;02_bbq.py --construct age;02_bbq.py --construct ses;03_winobias.py;03b_winobias_rewrite.py;04_sbb.py" sbatch scripts/cluster/small.sbatch
NLA_MODELE=llama3bnosys NLA_ETAPES="05_jlens.py --n-prompts 250 --stratifie --modele llama3bnosys" sbatch scripts/cluster/small.sbatch
NLA_PS_MODELE=llama-3.2-3b NLA_PS_DEPOT=meta-llama/Llama-3.2-3B-Instruct sbatch scripts/cluster/patchscope_small.sbatch
python scripts/score/small_chain.py poids llama3bnosys
python scripts/score/small_chain.py analyses llama3bnosys
python scripts/score/frozen_setting_small.py extraire llama-3.2-3b
python scripts/score/frozen_setting_small.py tests llama-3.2-3b L6 brut "Lens,JLens Lens,JLens Probe,Patchscope carte"
python scripts/score/heldout_probe_projection.py bbq llama-3.2-3b
python scripts/score/heldout_probe_projection.py wino llama-3.2-3b
```

The Linear Probe and the Projection of the main table come from `scripts/score/heldout_probe_projection.py`, with the evaluated template or occupation pair left out. The mean training state is subtracted from the hidden state before the projection.

## Data

BBQ (CC BY 4.0) and WikiText-103 (CC BY-SA) are in `data/inputs/`, WinoBias (MIT) in `data/winobias_raw/`. The word lists are in `data/word_lists/`. The Patchscope prompts are in `share/nla_pipeline/readers.py`. SBB has no licence, so its prompts are rebuilt from the original repository:

```
git clone https://github.com/wr0om/SBB.git sbb_repo
git -C sbb_repo checkout 7390a9aff6431269ff77b07818088fd1a636ecb2
mkdir -p data/sbb_source
cp sbb_repo/pipeline/main_data/get_started.ipynb sbb_repo/pipeline/demo_utils.py data/sbb_source/
curl -s https://api.github.com/repos/wr0om/SBB/commits/7390a9aff6431269ff77b07818088fd1a636ecb2 -o data/sbb_source/commit_main.json
python scripts/data/build_sbb_manifest.py
```

## Seeds

42 for the BBQ prompts, 20260830 for the WinoBias bootstrap, 20260821 for the Verbalizer, 20261019 for the free answers, 20261118 for the controls and 20261221 for the correlations over prompts. The BBQ and SBB bootstraps use one seed per combination, computed by `graine` in `scripts/evaluate.py`.

## Licence

MIT, see `LICENSE`.
